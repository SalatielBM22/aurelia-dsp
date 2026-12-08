// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Scientific & real-time DSP verification suite for `aurelia-core`.

#![forbid(unsafe_code)]

use aurelia_core::{
    AnalogSaturator, AureliaCore, BiquadQ31, Bs2bCrossfeed, Bs2bPreset, BypassLiveNode,
    DitherProfile, EqBand, EqMode, FdnReverb, FilterFamily, FilterOrder, HybridNupcConvolver,
    ParametricEqBank, StereoDither, StereoWidener, TruePeakLimiter, core_workspace_len, fdn_workspace_len,
    hadamard8_in_place, householder_in_place,
};
use rtconv_simd::fft::{Backend as SimdBackend, MicroFft};

fn measure_sine_gain_db(mut process: impl FnMut(&mut [f32], &mut [f32]), fs: f64, freq: f64) -> f64 {
    let n = 8192usize;
    let mut l: Vec<f32> = (0..n)
        .map(|i| (2.0 * core::f64::consts::PI * freq * (i as f64) / fs).sin() as f32)
        .collect();
    let mut r = l.clone();
    process(&mut l, &mut r);
    let half = &l[n / 2..];
    let rms = (half.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (half.len() as f64))
        .sqrt();
    20.0 * (rms / core::f64::consts::FRAC_1_SQRT_2).max(1e-12).log10()
}

#[test]
fn true_peak_limiter_enforces_ceiling_on_intersample_peaks() {
    let fs = 48_000.0;
    let mut lim = TruePeakLimiter::new(fs);
    lim.configure(fs, -1.0, 50.0, 3.0);
    let n = 8192;
    let mut l: Vec<f32> = (0..n)
        .map(|i| {
            let phase = (i as f32) * core::f32::consts::FRAC_PI_2 + core::f32::consts::FRAC_PI_4;
            1.4 * phase.sin()
        })
        .collect();
    let mut r = l.clone();
    let in_tp = TruePeakLimiter::measure_true_peak_db(&l);
    assert!(in_tp > 2.5, "expected inter-sample peak > +2.5 dBTP, got {in_tp}");
    lim.process_in_place(&mut l, &mut r, 1.0);
    let out_tp = TruePeakLimiter::measure_true_peak_db(&l[lim.latency_samples()..]);
    assert!(
        out_tp <= -0.95,
        "true-peak limiter exceeded -1.00 dBTP ceiling: {out_tp:.2} dBTP"
    );
}

#[test]
fn aurelia_eq_butterworth_12th_order_and_rbj_allpass() {
    let fs = 48_000.0;
    let bands = [
        EqBand {
            enabled: true,
            mode: EqMode::Highpass,
            family: FilterFamily::Butterworth,
            freq_hz: 200.0,
            q: 0.707,
            gain_db: 0.0,
            order: FilterOrder::Order12,
        },
        EqBand {
            enabled: true,
            mode: EqMode::Peak,
            family: FilterFamily::Butterworth,
            freq_hz: 1000.0,
            q: 1.4,
            gain_db: 4.0,
            order: FilterOrder::Order2,
        },
        EqBand {
            enabled: true,
            mode: EqMode::Allpass,
            family: FilterFamily::Butterworth,
            freq_hz: 2000.0,
            q: 1.0,
            gain_db: 0.0,
            order: FilterOrder::Order2,
        },
        EqBand {
            enabled: true,
            mode: EqMode::Allpass1,
            family: FilterFamily::Butterworth,
            freq_hz: 500.0,
            q: 0.707,
            gain_db: 0.0,
            order: FilterOrder::Order2,
        },
    ];
    let mut eq = ParametricEqBank::new();
    let sos = eq.configure_bands(fs, &bands);
    assert_eq!(sos, 9);

    let g100 = measure_sine_gain_db(|l, r| { eq.reset(); eq.process_in_place(l, r); }, fs, 100.0);
    let g1k = measure_sine_gain_db(|l, r| { eq.reset(); eq.process_in_place(l, r); }, fs, 1000.0);
    assert!(g100 < -65.0, "12th-order HPF expected ~-72 dB at 100 Hz, got {g100:.2} dB");
    assert!((g1k - 4.0).abs() < 0.35, "1 kHz peak expected +4.0 dB, got {g1k:.2} dB");
}

#[test]
fn linkwitz_riley_lr4_and_lr8_sum_flat_at_crossover() {
    let fs = 48_000.0;
    for order in [FilterOrder::Order4, FilterOrder::Order8] {
        let mut lp = ParametricEqBank::new();
        let mut hp = ParametricEqBank::new();
        lp.configure_bands(
            fs,
            &[EqBand {
                enabled: true,
                mode: EqMode::Lowpass,
                family: FilterFamily::LinkwitzRiley,
                freq_hz: 1000.0,
                q: 0.707,
                gain_db: 0.0,
                order,
            }],
        );
        hp.configure_bands(
            fs,
            &[EqBand {
                enabled: true,
                mode: EqMode::Highpass,
                family: FilterFamily::LinkwitzRiley,
                freq_hz: 1000.0,
                q: 0.707,
                gain_db: 0.0,
                order,
            }],
        );
        let (lpr, lpi) = lp.combined_response_at(fs, 1000.0);
        let (hpr, hpi) = hp.combined_response_at(fs, 1000.0);
        let lp_db = 20.0 * lpr.hypot(lpi).log10();
        let sum_db = 20.0 * (lpr + hpr).hypot(lpi + hpi).log10();
        assert!((lp_db + 6.02).abs() < 0.05, "{order:?} LP(fc)={lp_db:.3} dB");
        assert!(sum_db.abs() < 0.02, "{order:?} |LP+HP|(fc)={sum_db:.4} dB");
    }
}

#[test]
fn bessel_order4_and_q31_biquad_are_stable() {
    let fs = 48_000.0;
    let mut eq = ParametricEqBank::new();
    eq.configure_bands(
        fs,
        &[EqBand {
            enabled: true,
            mode: EqMode::Lowpass,
            family: FilterFamily::Bessel,
            freq_hz: 2000.0,
            q: 0.707,
            gain_db: 0.0,
            order: FilterOrder::Order4,
        }],
    );
    let g_dc = eq.combined_magnitude_at(fs, 20.0);
    let g_fc = 20.0 * eq.combined_magnitude_at(fs, 2000.0).log10();
    assert!((g_dc - 1.0).abs() < 0.01);
    assert!((g_fc + 3.0).abs() < 0.5, "Bessel4 at fc={g_fc:.2} dB");

    let mut q31 = BiquadQ31::from_f64_coeffs(0.5, 0.25, 0.0, -0.25, 0.0);
    for _ in 0..256 {
        let _ = q31.process_sample(i32::MAX / 2);
    }
}

#[test]
fn fdn_orthogonal_matrices_preserve_energy() {
    let orig = [0.5f32, -0.3, 0.7, -0.1, 0.2, 0.9, -0.4, 0.6];
    let e0: f32 = orig.iter().map(|x| x * x).sum();

    let mut h = orig;
    hadamard8_in_place(&mut h);
    let eh: f32 = h.iter().map(|x| x * x).sum();
    assert!((eh - e0).abs() < 1e-4, "Hadamard energy mismatch: {eh} vs {e0}");

    let mut hh = orig;
    householder_in_place(&mut hh);
    let ehh: f32 = hh.iter().map(|x| x * x).sum();
    assert!((ehh - e0).abs() < 1e-4, "Householder energy mismatch: {ehh} vs {e0}");

    let fs = 48_000.0;
    let mut ws = vec![0.0f32; fdn_workspace_len(fs)];
    let mut rv = FdnReverb::prepare(fs, &mut ws).unwrap();
    let mut l = vec![0.0f32; 512];
    let mut r = vec![0.0f32; 512];
    l[0] = 1.0;
    rv.process_in_place(&mut l, &mut r);
    assert!(l.iter().all(|v| v.is_finite()));
    assert!(r.iter().all(|v| v.is_finite()));
}

#[test]
fn crossfeed_analog_widener_and_dither_stay_finite() {
    let fs = 48_000.0;
    let mut cf = Bs2bCrossfeed::new(fs, Bs2bPreset::JMeier);
    let mut sat = AnalogSaturator::new(fs);
    sat.set_params(6.0, 0.4);
    let mut wid = StereoWidener::new(fs);
    wid.configure(fs, 1.3, 120.0);
    let mut dither = StereoDither::new(24, DitherProfile::Gesemann48);

    let mut l = vec![0.4f32; 512];
    let mut r = vec![-0.4f32; 512];
    sat.process_in_place(&mut l, &mut r);
    cf.process_in_place(&mut l, &mut r);
    wid.process_in_place(&mut l, &mut r);
    dither.process_in_place(&mut l, &mut r);

    assert!(l.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    assert!(r.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
}

// ---------------------------------------------------------------------------
// Regression tests against references independent of the code under test.
// ---------------------------------------------------------------------------

use core::f64::consts::PI;

fn sine(n: usize, fs: f64, freq: f64, amp: f64, phase: f64) -> Vec<f32> {
    (0..n)
        .map(|i| (amp * (2.0 * PI * freq * (i as f64) / fs + phase).sin()) as f32)
        .collect()
}

/// Raised-cosine edges, so the band-limited reconstruction has no truncation overshoot.
fn fade(v: &mut [f32]) {
    let n = v.len();
    for i in 0..512 {
        let g = 0.5 - 0.5 * (core::f32::consts::PI * i as f32 / 512.0).cos();
        v[i] *= g;
        v[n - 1 - i] *= g;
    }
}

/// Reference true peak: 16x Blackman-windowed-sinc interpolation, 128 taps per phase.
fn reference_true_peak_db(x: &[f32]) -> f64 {
    const HALF: isize = 64;
    const OVER: usize = 16;
    let mut peak = x.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
    for p in 1..OVER {
        let frac = p as f64 / OVER as f64;
        let taps: Vec<f64> = (-HALF + 1..=HALF)
            .map(|k| {
                let t = frac - k as f64;
                let u = PI * t / HALF as f64;
                (PI * t).sin() / (PI * t) * (0.42 + 0.5 * u.cos() + 0.08 * (2.0 * u).cos())
            })
            .collect();
        for n in -HALF..x.len() as isize + HALF {
            let mut acc = 0.0;
            for (j, h) in taps.iter().enumerate() {
                let i = n + j as isize - HALF + 1;
                if i >= 0 && (i as usize) < x.len() {
                    acc += h * f64::from(x[i as usize]);
                }
            }
            peak = peak.max(acc.abs());
        }
    }
    20.0 * peak.log10()
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 8_388_608.0) - 1.0
        })
        .collect()
}

/// White noise band-limited to 0.4 fs, +12 dB hot.
fn hot_noise(n: usize) -> Vec<f32> {
    let w = noise(n + 127, 0x1234_5678);
    let h: Vec<f32> = (0..127)
        .map(|k| {
            let t = f64::from(k) - 63.0;
            let s = if t == 0.0 {
                0.8
            } else {
                (0.8 * PI * t).sin() / (PI * t)
            };
            (s * (0.54 + 0.46 * (PI * t / 64.0).cos())) as f32
        })
        .collect();
    (0..n)
        .map(|i| 2.5 * h.iter().zip(&w[i..]).map(|(a, b)| a * b).sum::<f32>())
        .collect()
}

#[test]
fn true_peak_meter_agrees_with_independent_oversampling() {
    for freq in [997.0, 3000.0, 7000.0, 12_000.0, 15_000.0, 18_000.0] {
        let mut x = sine(4096, 48_000.0, freq, 1.0, 0.4);
        fade(&mut x);
        let err = f64::from(TruePeakLimiter::measure_true_peak_db(&x)) - reference_true_peak_db(&x);
        assert!(
            err.abs() < 0.2,
            "BS.1770 meter error at {freq} Hz: {err:+.2} dB"
        );
    }
}

#[test]
fn limiter_holds_ceiling_on_hot_transients_for_all_lookaheads() {
    let fs = 48_000.0;
    let mut x = hot_noise(8192);
    fade(&mut x);
    for (lookahead_ms, post_gain) in [(0.5, 1.0f32), (0.5, 8.0), (2.5, 4.0), (5.0, 1.0)] {
        let mut lim = TruePeakLimiter::new(fs);
        lim.configure(fs, -1.0, 50.0, lookahead_ms);
        let mut l = x.clone();
        l.resize(x.len() + 512, 0.0);
        let mut r = l.clone();
        lim.process_in_place(&mut l, &mut r, post_gain);
        let metered = TruePeakLimiter::measure_true_peak_db(&l);
        assert!(
            metered <= -1.0,
            "{lookahead_ms} ms x{post_gain}: BS.1770 {metered:.3} dBTP"
        );
        // BS.1770 4x metering itself may under-read broadband transients by a few tenths of a dB.
        let truth = reference_true_peak_db(&l);
        assert!(
            truth <= -0.65,
            "{lookahead_ms} ms x{post_gain}: reference {truth:.3} dBTP"
        );
    }
}

#[test]
fn widener_unity_width_keeps_mono_flat_through_bass_crossover() {
    let fs = 48_000.0;
    for freq in [40.0, 120.0, 240.0, 1000.0] {
        let mut w = StereoWidener::new(fs);
        let x = sine(48_000, fs, freq, 0.5, 0.0);
        let (mut l, mut r) = (x.clone(), x.clone());
        w.process_in_place(&mut l, &mut r);
        let p = |v: &[f32]| {
            v[24_000..]
                .iter()
                .map(|&s| f64::from(s).powi(2))
                .sum::<f64>()
        };
        let db = 10.0 * (p(&l) / p(&x)).log10();
        assert!(db.abs() < 0.05, "widener at {freq} Hz: {db:+.2} dB");
    }
}

#[test]
fn bessel_keeps_minus_3db_at_cutoff_near_nyquist() {
    let fs = 48_000.0;
    for mode in [EqMode::Lowpass, EqMode::Highpass] {
        for order in [
            FilterOrder::Order2,
            FilterOrder::Order4,
            FilterOrder::Order6,
        ] {
            for freq_hz in [100.0, 8000.0, 15_000.0] {
                let mut eq = ParametricEqBank::new();
                eq.configure_bands(
                    fs,
                    &[EqBand {
                        enabled: true,
                        mode,
                        family: FilterFamily::Bessel,
                        freq_hz,
                        order,
                        ..EqBand::default()
                    }],
                );
                let db = 20.0 * eq.combined_magnitude_at(fs, freq_hz).log10();
                assert!(
                    (db + 3.01).abs() < 0.05,
                    "{mode:?} {order:?} {freq_hz} Hz: {db:.2} dB"
                );
            }
        }
    }
}

#[test]
fn eq_low_frequency_bell_is_accurate_and_quiet_at_192k() {
    let (fs, freq) = (192_000.0, 20.0);
    let mut eq = ParametricEqBank::new();
    eq.set_band(0, fs, EqMode::Peak, freq, 4.0, 12.0);
    let x = sine(768_000, fs, freq, 0.1, 0.0);
    let (mut l, mut r) = (x.clone(), x);
    eq.process_in_place(&mut l, &mut r);
    // Least-squares sine fit over whole cycles of the settled half; the residual is filter noise.
    let tail = &l[384_000..];
    let w = |i: usize| 2.0 * PI * freq * ((i + 384_000) as f64) / fs;
    let (mut a, mut b) = (0.0, 0.0);
    for (i, &v) in tail.iter().enumerate() {
        a += f64::from(v) * w(i).sin();
        b += f64::from(v) * w(i).cos();
    }
    let k = 2.0 / tail.len() as f64;
    let (a, b) = (a * k, b * k);
    let residual: f64 = tail
        .iter()
        .enumerate()
        .map(|(i, &v)| (f64::from(v) - a * w(i).sin() - b * w(i).cos()).powi(2))
        .sum::<f64>()
        / tail.len() as f64;
    let amp = a.hypot(b);
    let gain_db = 20.0 * (amp / 0.1).log10();
    let noise_db = 10.0 * (residual / (amp * amp / 2.0)).log10();
    assert!(
        (gain_db - 12.0).abs() < 0.02,
        "20 Hz bell gain {gain_db:.3} dB"
    );
    assert!(noise_db < -110.0, "20 Hz bell THD+N {noise_db:.1} dB");
}

#[test]
fn q31_biquad_survives_full_scale_and_coefficients_above_two() {
    let mut gain3 = BiquadQ31::from_f64_coeffs(3.0, 0.0, 0.0, 0.0, 0.0);
    assert_eq!(gain3.process_sample(1 << 20), 3 << 20);

    // Resonant RBJ high-pass driven by random full-scale samples.
    let w = 2.0 * PI * 1000.0 / 48_000.0;
    let alpha = w.sin() / 16.0;
    let a0 = 1.0 + alpha;
    let c = [
        (1.0 + w.cos()) / 2.0 / a0,
        -(1.0 + w.cos()) / a0,
        (1.0 + w.cos()) / 2.0 / a0,
        -2.0 * w.cos() / a0,
        (1.0 - alpha) / a0,
    ];
    let mut q = BiquadQ31::from_f64_coeffs(c[0], c[1], c[2], c[3], c[4]);
    let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0, 0.0, 0.0);
    for v in noise(500_000, 7) {
        let x = if v < 0.0 { i32::MIN } else { i32::MAX };
        let y = q.process_sample(x);
        let xf = f64::from(x);
        let yf = (c[0] * xf + c[1] * x1 + c[2] * x2 - c[3] * y1 - c[4] * y2)
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX));
        assert!(
            (f64::from(y) - yf).abs() < 16.0,
            "Q31 diverged: {y} vs {yf}"
        );
        (x2, x1, y2, y1) = (x1, xf, y1, f64::from(y));
    }
}

#[test]
fn dither_24bit_is_unbiased_and_stays_inside_integer_range() {
    let mut d = StereoDither::new(24, DitherProfile::FlatTpdf);
    let x = vec![0.7f32; 200_000];
    let (mut l, mut r) = (x.clone(), x.clone());
    d.process_in_place(&mut l, &mut r);
    let mean = l
        .iter()
        .map(|&y| (f64::from(y) - f64::from(0.7f32)) * 8_388_608.0)
        .sum::<f64>()
        / l.len() as f64;
    assert!(mean.abs() < 0.02, "24-bit TPDF error mean {mean:+.4} LSB");

    let mut d = StereoDither::new(16, DitherProfile::FlatTpdf);
    let (mut l, mut r) = (vec![1.5f32; 64], vec![-1.5f32; 64]);
    d.process_in_place(&mut l, &mut r);
    assert!(
        l.iter().all(|&v| v * 32768.0 == 32767.0),
        "positive full scale overflows i16"
    );
    assert!(r.iter().all(|&v| v * 32768.0 == -32768.0));
}

#[test]
fn gesemann_shapers_lower_noise_where_hearing_is_most_sensitive() {
    for (profile, fs) in [
        (DitherProfile::Gesemann441, 44_100.0),
        (DitherProfile::Gesemann48, 48_000.0),
        (DitherProfile::Lipshitz441, 44_100.0),
        (DitherProfile::FWeighted441, 44_100.0),
    ] {
        let band_power = |p: DitherProfile| {
            let mut d = StereoDither::new(16, p);
            let (mut l, mut r) = (vec![0.0f32; 65_536], vec![0.0f32; 65_536]);
            d.process_in_place(&mut l, &mut r);
            let mut total = 0.0;
            for block in l.as_chunks::<1024>().0 {
                for f in [3000.0, 3500.0, 4000.0] {
                    let (mut re, mut im) = (0.0, 0.0);
                    for (i, &v) in block.iter().enumerate() {
                        let w = 2.0 * PI * f * i as f64 / fs;
                        // Hann: a rectangular window leaks the +20 dB treble into this band
                        let v = f64::from(v) * (0.5 - 0.5 * (2.0 * PI * i as f64 / 1024.0).cos());
                        re += v * w.cos();
                        im += v * w.sin();
                    }
                    total += re * re + im * im;
                }
            }
            total
        };
        let db = 10.0 * (band_power(profile) / band_power(DitherProfile::FlatTpdf)).log10();
        assert!(
            db < -15.0,
            "{profile:?}: 3-4 kHz noise vs flat TPDF {db:+.1} dB"
        );
    }
}

#[test]
fn stateful_stages_recover_after_a_non_finite_sample() {
    let mut cf = Bs2bCrossfeed::new(48_000.0, Bs2bPreset::Default);
    let mut d = StereoDither::new(16, DitherProfile::Gesemann48);
    let (mut l, mut r) = (vec![f32::NAN, f32::INFINITY], vec![0.1f32; 2]);
    cf.process_in_place(&mut l, &mut r);
    let (mut l2, mut r2) = (vec![f32::NAN; 1], vec![0.1f32; 1]);
    d.process_in_place(&mut l2, &mut r2);
    let (mut l, mut r) = (vec![0.1f32; 512], vec![0.1f32; 512]);
    cf.process_in_place(&mut l, &mut r);
    assert!(
        l.iter().chain(&r).all(|v| v.is_finite()),
        "crossfeed stayed poisoned"
    );
    d.process_in_place(&mut l, &mut r);
    assert!(
        l.iter().chain(&r).all(|v| v.is_finite()),
        "dither stayed poisoned"
    );
}

#[test]
fn core_processes_whole_block_when_scratch_is_shorter() {
    let fs = 48_000.0;
    let mut ws = vec![0.0; core_workspace_len(fs)];
    let mut core = AureliaCore::prepare(fs, &mut ws).unwrap();
    core.params.limiter_enabled = false;
    core.params.post_gain_lin = 0.5;
    core.params.stages.set(aurelia_core::Stage::Convolver, true);

    let ir = [2.0f32];
    let req = HybridNupcConvolver::memory_requirements(1, 64, 64, &MicroFft).unwrap();
    let (mut wa, mut wb) = (vec![0.0; req.total_f32], vec![0.0; req.total_f32]);
    let backend = SimdBackend::detect_or_baseline();
    let mut ca = HybridNupcConvolver::prepare(&ir, 64, 64, &mut wa, backend, MicroFft).unwrap();
    let mut cb = HybridNupcConvolver::prepare(&ir, 64, 64, &mut wb, backend, MicroFft).unwrap();

    let late = core.latency_samples();
    let (mut l, mut r) = (vec![1 << 28; late + 300], vec![1 << 28; late + 300]);
    let (mut sl, mut sr) = (vec![0.0; 128], vec![0.0; 128]);
    let (mut tl, mut tr) = (vec![0.0; 50], vec![0.0; 50]);
    core.process_q31_planar::<MicroFft, BypassLiveNode>(
        &mut l,
        &mut r,
        &mut sl,
        &mut sr,
        Some((&mut ca, &mut cb, &mut tl, &mut tr)),
        None,
    );
    // convolver (x2) then post gain (x0.5) = unity, on every sample
    assert!(l[late..].iter().chain(&r[late..]).all(|&v| v == 1 << 28));
    core.params.stages.set(aurelia_core::Stage::Convolver, false);
    (l, r) = (vec![1 << 28; late + 300], vec![1 << 28; late + 300]);
    // A switch fades while audio runs; after a reset it applies from the first sample.
    core.reset();
    core.process_q31_planar::<MicroFft, BypassLiveNode>(
        &mut l, &mut r, &mut sl, &mut sr, None, None,
    );
    assert!(
        l[late..].iter().chain(&r[late..]).all(|&v| v == 1 << 27),
        "tail of the block bypassed the chain"
    );
}

#[test]
fn core_uses_flat_tpdf_when_no_shaper_matches_the_sample_rate() {
    let fs = 96_000.0;
    let mut ws = vec![0.0; core_workspace_len(fs)];
    let mut core = AureliaCore::prepare(fs, &mut ws).unwrap();
    core.params.limiter_enabled = false;
    core.params.dither_enabled = true;
    let (mut l, mut r) = (vec![0.0f32; 32_768], vec![0.0f32; 32_768]);
    core.process_f32_planar::<MicroFft, BypassLiveNode>(&mut l, &mut r, None, None);
    let rms = (l
        .iter()
        .map(|&v| (f64::from(v) * 8_388_608.0).powi(2))
        .sum::<f64>()
        / 32_768.0)
        .sqrt();
    assert!((rms - 0.5).abs() < 0.03, "96 kHz dither rms {rms:.3} LSB");
}

#[test]
fn svf_first_order_allpass_matches_the_rbj_biquad() {
    for freq in [50.0, 1000.0, 15_000.0] {
        let mut biquad = aurelia_core::eq::RbjBiquadStereo::default();
        let mut svf = aurelia_core::TptSvfStereo::default();
        biquad.set_params(48_000.0, EqMode::Allpass1, freq, 0.707, 0.0);
        svf.set_params(48_000.0, EqMode::Allpass1, freq, 0.707, 0.0);
        for i in 0..4096 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (a, b) = (biquad.process_sample(x, -x), svf.process_sample(x, -x));
            assert!(
                (a.0 - b.0).abs() < 1e-5 && (a.1 - b.1).abs() < 1e-5,
                "{freq} Hz sample {i}: biquad {a:?} svf {b:?}"
            );
        }
    }
}
