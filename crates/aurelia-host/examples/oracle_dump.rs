// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Runs the real code and prints what it computes as JSON, for `scripts/verify_oracle_mpmath.py`
//! to check against a 169-bit `mpmath` reference evaluated over the same quantized inputs.
//!
//! Inputs are either exact in Python as well (the LCG noise: a 24-bit integer over 2^24, minus a
//! half, times a power of two) or printed with the outputs. Every `f32` is printed as the `f64` it
//! converts to exactly, so Python reads back the very same value.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use aurelia_core::{
    Compressor3, CompressorBand, EqBand, EqMode, FilterFamily, Granularity, LoudnessMeter, ParametricEqBank,
    TransformMode, TruePeakLimiter, compressor_workspace_len,
};
use aurelia_host::{
    FirWindow, TimeLessFftBackend, design_eq_linear_phase_fir, design_eq_minimum_phase_fir, resample_ir, resample_lead,
};

const SEED: u32 = 0x2545_f491;
const NOISE_AMP: f32 = 0.25;
const RATES: [f64; 4] = [44_100.0, 48_000.0, 96_000.0, 192_000.0];

/// Uniform noise in `[-0.5, 0.5)`, the same bits in Python.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / 16_777_216.0 - 0.5
    }
}

fn list(values: impl IntoIterator<Item = f64>) -> String {
    let items: Vec<String> = values.into_iter().map(|v| format!("{v:?}")).collect();
    format!("[{}]", items.join(","))
}

fn list32(values: &[f32]) -> String {
    list(values.iter().map(|&v| f64::from(v)))
}

/// Momentary loudness after `frames` frames, the meter fed in blocks of 512.
fn momentary(fs: f64, left: &[f32], right: &[f32]) -> f32 {
    let mut meter = LoudnessMeter::new(fs);
    for (l, r) in left.chunks(512).zip(right.chunks(512)) {
        meter.process(l, r);
    }
    meter.momentary_lufs()
}

/// BS.1770-5 K-weighting: stereo LCG noise for exactly four 100 ms steps at each rate, and at
/// 48 kHz tones of exact period on the left channel alone.
fn k_weighting(out: &mut String) {
    let mut cases = Vec::new();
    for fs in RATES {
        let frames = 4 * (fs * 0.1).round() as usize;
        let mut lcg = Lcg(SEED);
        let (mut left, mut right) = (vec![0.0; frames], vec![0.0; frames]);
        for (l, r) in left.iter_mut().zip(&mut right) {
            (*l, *r) = (NOISE_AMP * lcg.next(), NOISE_AMP * lcg.next());
        }
        let lufs = momentary(fs, &left, &right);
        cases.push(format!(
            r#"{{"kind":"noise","fs":{fs:?},"frames":{frames},"momentary_lufs":{:?}}}"#,
            f64::from(lufs)
        ));
    }
    let fs = 48_000.0;
    for period in [480usize, 48, 12, 4] {
        let cycle: Vec<f32> = (0..period)
            .map(|n| (0.5 * (std::f64::consts::TAU * n as f64 / period as f64).sin()) as f32)
            .collect();
        let frames = 4 * 4_800;
        let left: Vec<f32> = cycle.iter().copied().cycle().take(frames).collect();
        let lufs = momentary(fs, &left, &vec![0.0; frames]);
        cases.push(format!(
            r#"{{"kind":"tone","fs":{fs:?},"frames":{frames},"period":{},"momentary_lufs":{:?}}}"#,
            list32(&cycle),
            f64::from(lufs)
        ));
    }
    // The calibration of BS.1770-5: a 0 dBFS 997 Hz sine on one channel reads -3.01 LKFS.
    let frames = 48_000;
    let left: Vec<f32> = (0..frames)
        .map(|n| (std::f64::consts::TAU * 997.0 * n as f64 / fs).sin() as f32)
        .collect();
    let lufs = momentary(fs, &left, &vec![0.0; frames]);
    cases.push(format!(
        r#"{{"kind":"calibration","fs":{fs:?},"momentary_lufs":{:?}}}"#,
        f64::from(lufs)
    ));
    let _ = write!(out, r#""k_weighting":[{}]"#, cases.join(","));
}

fn mode_name(mode: EqMode) -> String {
    format!("{mode:?}")
}

/// Bells and shelves of `FilterFamily::Matched`: impulse response through the bank, and the
/// magnitude the bank reports for its coefficients.
fn matched(out: &mut String) {
    const IR: usize = 2_048;
    let freqs = [
        20.0, 50.0, 100.0, 200.0, 500.0, 1e3, 2e3, 5e3, 8e3, 1e4, 1.2e4, 1.5e4, 1.8e4, 2e4,
    ];
    let cases: [(f64, EqMode, f64, f64, f64); 7] = [
        (48_000.0, EqMode::Peak, 1_000.0, 1.0, 6.0),
        (48_000.0, EqMode::Peak, 10_000.0, 0.7, -9.0),
        (48_000.0, EqMode::Peak, 18_000.0, 2.0, 12.0),
        (48_000.0, EqMode::LowShelf, 200.0, 0.7, 6.0),
        (48_000.0, EqMode::HighShelf, 8_000.0, 0.7, -6.0),
        (44_100.0, EqMode::HighShelf, 12_000.0, 1.0, 9.0),
        (96_000.0, EqMode::Peak, 20_000.0, 1.0, 9.0),
    ];
    let mut items = Vec::new();
    for (fs, mode, freq_hz, q, gain_db) in cases {
        let band = EqBand {
            enabled: true,
            mode,
            family: FilterFamily::Matched,
            freq_hz,
            q,
            gain_db,
            ..EqBand::default()
        };
        let mut bank = ParametricEqBank::new();
        bank.configure_bands(fs, &[band]);
        let (mut left, mut right) = (vec![0.0f32; IR], vec![0.0f32; IR]);
        (left[0], right[0]) = (1.0, 1.0);
        bank.process_in_place(&mut left, &mut right);
        let magnitude = freqs.map(|f| bank.combined_magnitude_at(fs, f));
        items.push(format!(
            r#"{{"fs":{fs:?},"mode":"{}","freq_hz":{freq_hz:?},"q":{q:?},"gain_db":{gain_db:?},"ir":{},"freqs":{},"magnitude":{}}}"#,
            mode_name(mode),
            list32(&left),
            list(freqs),
            list(magnitude)
        ));
    }
    let _ = write!(out, r#""matched":[{}]"#, items.join(","));
}

/// The static curve of a compressor band at the points where it bends.
fn compressor(out: &mut String) {
    let bands = [
        CompressorBand::default(),
        CompressorBand {
            threshold_db: -10.0,
            ratio: 20.0,
            lift_below_db: -60.0,
            lift_ratio: 10.0,
            makeup_db: 3.0,
        },
        CompressorBand {
            threshold_db: -40.0,
            ratio: 1.0,
            lift_below_db: -30.0,
            lift_ratio: 1.0,
            makeup_db: 0.0,
        },
    ];
    let mut items = Vec::new();
    for band in bands {
        let mut levels = vec![0.0f32, -100.0, -85.0, -80.0, -75.0, -72.5, -70.0, -65.0, -50.0, -20.0];
        for edge in [band.threshold_db, band.lift_below_db] {
            levels.extend([-3.0, -1.5, -0.25, 0.0, 0.25, 1.5, 3.0].map(|d| edge + d));
        }
        let gains: Vec<f32> = levels.iter().map(|&l| band.static_gain_db(l)).collect();
        items.push(format!(
            r#"{{"threshold_db":{:?},"ratio":{:?},"lift_below_db":{:?},"lift_ratio":{:?},"levels":{},"gain_db":{}}}"#,
            f64::from(band.threshold_db),
            f64::from(band.ratio),
            f64::from(band.lift_below_db),
            f64::from(band.lift_ratio),
            list32(&levels),
            list32(&gains)
        ));
    }
    let _ = write!(out, r#""compressor":[{}]"#, items.join(","));
}

/// The two FIR designs of an EQ curve whose magnitude stays well away from zero.
fn fir(out: &mut String) {
    let fs = 48_000.0;
    let bands = [
        EqBand {
            enabled: true,
            mode: EqMode::Peak,
            freq_hz: 1_000.0,
            q: 1.0,
            gain_db: 6.0,
            ..EqBand::default()
        },
        EqBand {
            enabled: true,
            mode: EqMode::HighShelf,
            freq_hz: 6_000.0,
            q: 0.7,
            gain_db: -4.0,
            ..EqBand::default()
        },
        EqBand {
            enabled: true,
            mode: EqMode::Peak,
            freq_hz: 3_000.0,
            q: 2.0,
            gain_db: -3.0,
            ..EqBand::default()
        },
    ];
    let window = FirWindow::kaiser_from_attenuation_db(80.0);
    let band_list: Vec<String> = bands
        .iter()
        .map(|b| {
            format!(
                r#"{{"mode":"{}","freq_hz":{:?},"q":{:?},"gain_db":{:?}}}"#,
                mode_name(b.mode),
                b.freq_hz,
                b.q,
                b.gain_db
            )
        })
        .collect();
    let linear = design_eq_linear_phase_fir(fs, &bands, 511, window);
    let minimum = design_eq_minimum_phase_fir(fs, &bands, 512, window);
    let _ = write!(
        out,
        r#""fir":{{"fs":{fs:?},"window_beta":{:?},"window_gamma":{:?},"bands":[{}],"linear":{},"minimum":{}}}"#,
        window.beta,
        window.gamma,
        band_list.join(","),
        list32(&linear),
        list32(&minimum)
    );
}

/// What the 4x detector of the limiter reads on signals with peaks between the samples.
fn true_peak(out: &mut String) {
    let tone = |n: usize, cycles_per_sample: f64, phase: f64, amp: f64| -> Vec<f32> {
        (0..n)
            .map(|i| (amp * (std::f64::consts::TAU * cycles_per_sample * i as f64 + phase).sin()) as f32)
            .collect()
    };
    let mut impulse = vec![0.0f32; 32];
    impulse[8] = 1.0;
    let mut lcg = Lcg(SEED);
    let noise: Vec<f32> = (0..256).map(|_| 2.0 * lcg.next()).collect();
    let signals = [
        (
            "quarter_rate_45_degrees",
            tone(64, 0.25, std::f64::consts::FRAC_PI_4, 0.5),
        ),
        ("quarter_rate_0_degrees", tone(64, 0.25, 0.0, 1.0)),
        ("sixth_rate", tone(96, 1.0 / 6.0, 0.3, 0.9)),
        ("near_nyquist", tone(128, 0.45, 1.0, 0.7)),
        ("impulse", impulse),
        ("noise", noise),
    ];
    let items: Vec<String> = signals
        .iter()
        .map(|(name, x)| {
            let db = TruePeakLimiter::measure_true_peak_db(x);
            format!(
                r#"{{"name":"{name}","signal":{},"true_peak_db":{:?}}}"#,
                list32(x),
                f64::from(db)
            )
        })
        .collect();
    let _ = write!(out, r#""true_peak":[{}]"#, items.join(","));
}

/// `resample_ir` on an impulse and on Kaiser-windowed tones (beta 20, sidelobes far below the
/// -120 dB being measured): in the passband for 44.1 -> 48 kHz, where images can appear, and
/// between the two Nyquist frequencies for 96 -> 48 kHz, where aliases can.
fn resampler(out: &mut String) {
    const CASES: [(f64, f64, [f64; 5]); 2] = [
        (44_100.0, 48_000.0, [1_000.0, 10_000.0, 15_000.0, 20_000.0, 21_500.0]),
        (96_000.0, 48_000.0, [24_500.0, 26_000.0, 30_000.0, 36_000.0, 44_000.0]),
    ];
    const LEN: usize = 2048;
    let window = FirWindow::power_kaiser(20.0, 1.0);
    let cases: Vec<String> = CASES
        .iter()
        .map(|&(src, dst, tones)| {
            let impulse = resample_ir(&[1.0], src, dst).expect("valid rates");
            let tones: Vec<String> = tones
                .iter()
                .map(|&f| {
                    let x: Vec<f32> = (0..LEN)
                        .map(|n| {
                            let u = (2.0 * n as f64 / (LEN - 1) as f64 - 1.0).abs();
                            (0.5 * window.eval(u) * libm::sin(core::f64::consts::TAU * f / src * n as f64)) as f32
                        })
                        .collect();
                    let y = resample_ir(&x, src, dst).expect("valid rates");
                    format!(r#"{{"f":{f:?},"x":{},"y":{}}}"#, list32(&x), list32(&y))
                })
                .collect();
            format!(
                r#"{{"src":{src:?},"dst":{dst:?},"lead":{},"impulse":{},"tones":[{}]}}"#,
                resample_lead(src, dst),
                list32(&impulse),
                tones.join(",")
            )
        })
        .collect();
    let _ = write!(out, r#""resample":[{}]"#, cases.join(","));
}

/// Multiband compressor time-frequency audit:
/// - LR4 (24 dB/oct) + AP2 phase-aligned complex band responses across 44.1..192 kHz,
/// - Tight WOLA and Dual-Resolution unity reconstruction over quantized LCG noise,
/// - Fast 0.5 ms attack recurrence with `time constant = 0.0 ms` on a 12 kHz stereo burst.
fn compressor_tf(out: &mut String) {
    let freqs = [
        20.0, 40.0, 80.0, 150.0, 300.0, 600.0, 1_200.0, 2_000.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0,
    ];
    let mut lr4_cases = Vec::new();
    for fs in RATES {
        let mut ws = vec![0.0f32; compressor_workspace_len(fs)];
        let mut comp = Compressor3::prepare(fs, &mut ws).expect("compressor");
        comp.set_crossovers(150.0, 4_000.0);
        let mut resp_items = Vec::new();
        for f in freqs {
            let [lo, mi, hi] = comp.time_lr4_band_responses_at(f);
            resp_items.push(format!(
                r#"[[{:?},{:?}],[{:?},{:?}],[{:?},{:?}]]"#,
                lo.0, lo.1, mi.0, mi.1, hi.0, hi.1
            ));
        }
        lr4_cases.push(format!(
            r#"{{"fs":{fs:?},"low_hz":150.0,"high_hz":4000.0,"freqs":{},"responses":[{}]}}"#,
            list(freqs),
            resp_items.join(",")
        ));
    }

    let fs = 48_000.0;
    let fft = TimeLessFftBackend::for_sizes(Compressor3::spectral_fft_sizes(fs));
    let unity = CompressorBand {
        ratio: 1.0,
        lift_ratio: 1.0,
        makeup_db: 0.0,
        ..CompressorBand::default()
    };
    let mut recon_cases = Vec::new();
    for (name, mode, gran) in [
        ("TightWola_512", TransformMode::SpectralTightWola, Granularity::G512),
        ("TightWola_2048", TransformMode::SpectralTightWola, Granularity::G2048),
        ("DualRes_512", TransformMode::SpectralDualRes, Granularity::G512),
        ("DualRes_2048", TransformMode::SpectralDualRes, Granularity::G2048),
    ] {
        let lat = gran.base_len();
        let eval_len = 2_048usize;
        let total = lat + eval_len;
        let mut lcg = Lcg(SEED);
        let input: Vec<f32> = (0..total).map(|_| NOISE_AMP * lcg.next()).collect();
        let (mut l, mut r) = (input.clone(), input.clone());
        let mut ws = vec![0.0f32; compressor_workspace_len(fs)];
        let mut comp = Compressor3::prepare(fs, &mut ws).expect("compressor");
        for b in 0..3 {
            comp.set_band(b, unity);
        }
        comp.set_transform(mode);
        comp.set_granularity(gran);
        for (cl, cr) in l.chunks_mut(192).zip(r.chunks_mut(192)) {
            comp.process_in_place_with_fft(&fft, cl, cr);
        }
        recon_cases.push(format!(
            r#"{{"name":"{name}","latency":{lat},"eval_len":{eval_len},"output":{}}}"#,
            list32(&l[lat..lat + eval_len])
        ));
    }

    // Fast 0.5 ms attack with time_constant_ms = 0.0 on a 12 kHz stereo burst (16 steps of 8 samples).
    let mut ws = vec![0.0f32; compressor_workspace_len(fs)];
    let mut comp = Compressor3::prepare(fs, &mut ws).expect("compressor");
    comp.set_transform(TransformMode::TimeLr4);
    comp.set_crossovers(150.0, 4_000.0);
    comp.set_times(0.5, 150.0);
    comp.set_time_constant_ms(0.0);
    let band = CompressorBand {
        threshold_db: -24.0,
        ratio: 4.0,
        lift_below_db: -45.0,
        lift_ratio: 1.0,
        makeup_db: 0.0,
    };
    for b in 0..3 {
        comp.set_band(b, band);
    }
    let steps = 16usize;
    let signal: Vec<f32> = (0..steps * 8)
        .map(|n| (std::f64::consts::TAU * 12_000.0 * n as f64 / fs).sin() as f32)
        .collect();
    let mut gains = Vec::with_capacity(steps);
    for chunk in signal.chunks(8) {
        let mut l = chunk.to_vec();
        let mut r = chunk.to_vec();
        comp.process_in_place_with_fft(&fft, &mut l, &mut r);
        gains.push(comp.gain_db(2));
    }
    let _ = write!(
        out,
        r#""compressor_tf":{{"lr4":[{}],"recon":[{}],"fast_attack":{{"fs":{fs:?},"low_hz":150.0,"high_hz":4000.0,"attack_ms":0.5,"release_ms":150.0,"threshold_db":-24.0,"ratio":4.0,"lift_below_db":-45.0,"lift_ratio":1.0,"signal":{},"gain_db":{}}}}}"#,
        lr4_cases.join(","),
        recon_cases.join(","),
        list32(&signal),
        list32(&gains),
    );
}

fn main() {
    let mut out = String::from("{");
    let _ = write!(out, r#""seed":{SEED},"noise_amp":{:?},"#, f64::from(NOISE_AMP));
    k_weighting(&mut out);
    out.push(',');
    matched(&mut out);
    out.push(',');
    compressor(&mut out);
    out.push(',');
    fir(&mut out);
    out.push(',');
    true_peak(&mut out);
    out.push(',');
    resampler(&mut out);
    out.push(',');
    compressor_tf(&mut out);
    out.push('}');
    println!("{out}");
}
