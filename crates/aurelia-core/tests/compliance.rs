// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Normative battery for `aurelia-core`: EBU Tech 3341 (v4.0, 2023) true-peak cases 15-23 on the
//! ITU-R BS.1770-5 Annex 2 detector, AES17-2020 metrology and numerical stress gates.
//!
//! dBFS follows AES17 (0 dBFS = RMS of a full-scale sine); dBTP is relative to 1.0.
//! fs = 48 kHz unless stated. Rust formats exact ties to even, as ABNT NBR 5891 requires.
//!
//! BS.1770 loudness and gating tests are in `loudness.rs`.

#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_1_SQRT_2, PI};

use aurelia_core::{
    AnalogSaturator, AureliaCore, BiquadQ31, Bs2bCrossfeed, Bs2bPreset, BypassLiveNode, Compressor3, DitherProfile,
    EqBand, EqMode, FdnReverb, FilterFamily, FilterOrder, HybridNupcConvolver, Leveler, ParametricEqBank,
    RbjBiquadStereo, Stage, StageSet, StereoDither, StereoWidener, TptSvfStereo, TruePeakLimiter,
    compressor_workspace_len, core_workspace_len, fdn_workspace_len,
};
use rtconv_simd::fft::{Backend as SimdBackend, MicroFft};

const FS: f64 = 48_000.0;
const CHUNKS: [usize; 6] = [1, 32, 64, 128, 512, 4096];

// ---------------------------------------------------------------- signals and references

/// `freq` in cycles per sample.
fn tone(n: usize, freq: f64, amp: f64, phase: f64) -> Vec<f32> {
    (0..n)
        .map(|i| (amp * (2.0 * PI * freq * i as f64 + phase).sin()) as f32)
        .collect()
}

fn noise(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            amp * (((s >> 40) as f32 / 8_388_608.0) - 1.0)
        })
        .collect()
}

fn log_sweep(n: usize, f0: f64, f1: f64, amp: f64) -> Vec<f32> {
    let k = (f1 / f0).ln();
    let t = n as f64 / FS;
    (0..n)
        .map(|i| {
            let x = i as f64 / n as f64;
            (amp * (2.0 * PI * f0 * t / k * ((x * k).exp() - 1.0)).sin()) as f32
        })
        .collect()
}

fn fade(v: &mut [f32], len: usize) {
    let n = v.len();
    for i in 0..len {
        let g = (0.5 - 0.5 * (PI * i as f64 / len as f64).cos()) as f32;
        v[i] *= g;
        v[n - 1 - i] *= g;
    }
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..40 {
        term *= (x / (2.0 * k as f64)).powi(2);
        sum += term;
    }
    sum
}

/// Kaiser-windowed sinc, `cutoff` in cycles per sample, taps at offsets `t` in `[-half, half]`.
fn sinc(t: f64, cutoff: f64, half: f64, beta: f64) -> f64 {
    let w = bessel_i0(beta * (1.0 - (t / half).powi(2)).max(0.0).sqrt()) / bessel_i0(beta);
    if t == 0.0 {
        2.0 * cutoff * w
    } else {
        (2.0 * PI * cutoff * t).sin() / (PI * t) * w
    }
}

/// Independent true-peak reference: 32x band-limited interpolation, 128 taps per phase.
fn reference_true_peak_db(x: &[f32]) -> f64 {
    const HALF: isize = 64;
    const OVER: usize = 32;
    let mut peak = x.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
    for p in 1..OVER {
        let frac = p as f64 / OVER as f64;
        let taps: Vec<f64> = (-HALF + 1..=HALF)
            .map(|k| sinc(frac - k as f64, 0.5, HALF as f64, 8.0))
            .collect();
        for n in -HALF..x.len() as isize + HALF {
            let first = n - HALF + 1;
            let mut acc = 0.0;
            for (j, h) in taps.iter().enumerate() {
                let i = first + j as isize;
                if i >= 0 && (i as usize) < x.len() {
                    acc += h * f64::from(x[i as usize]);
                }
            }
            peak = peak.max(acc.abs());
        }
    }
    20.0 * peak.log10()
}

/// Tech 3341 signals 20-23: fs/6 tone at 0.5 holding one phase-continuous period of fs/4 at 1.0,
/// synthesized at 4 fs, anti-alias filtered and decimated with `offset` samples.
fn ebu_burst(offset: usize) -> Vec<f32> {
    const N: usize = 19_200;
    const START: usize = 24 * 400;
    let mut hi: Vec<f64> = (0..N)
        .map(|i| {
            if i < START {
                0.5 * (2.0 * PI * i as f64 / 24.0).sin()
            } else if i < START + 16 {
                (2.0 * PI * (i - START) as f64 / 16.0).sin()
            } else {
                0.5 * (2.0 * PI * (i - START - 16) as f64 / 24.0).sin()
            }
        })
        .collect();
    for i in 0..1920 {
        let g = 0.5 - 0.5 * (PI * i as f64 / 1920.0).cos();
        hi[i] *= g;
        hi[N - 1 - i] *= g;
    }
    const HALF: usize = 511;
    let h: Vec<f64> = (0..=2 * HALF)
        .map(|k| sinc(k as f64 - HALF as f64, 0.125, HALF as f64, 10.0))
        .collect();
    (0..N / 4)
        .map(|m| {
            let c = 4 * m + offset;
            h.iter()
                .enumerate()
                .filter_map(|(k, &b)| (c + HALF).checked_sub(k).and_then(|i| hi.get(i)).map(|v| b * v))
                .sum::<f64>() as f32
        })
        .collect()
}

/// RMS of `x` after removing DC and the least-squares sine at `freq` (cycles per sample),
/// and the amplitude of that sine.
fn residual_after_sine(x: &[f32], freq: f64) -> (f64, f64) {
    let mut m = [[0.0f64; 4]; 3];
    let basis = |i: usize| {
        let w = 2.0 * PI * freq * i as f64;
        [w.sin(), w.cos(), 1.0]
    };
    for (i, &v) in x.iter().enumerate() {
        let b = basis(i);
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] += b[r] * b[c];
            }
            m[r][3] += b[r] * f64::from(v);
        }
    }
    for col in 0..3 {
        for row in 0..3 {
            if row != col {
                let f = m[row][col] / m[col][col];
                for c in col..4 {
                    m[row][c] -= f * m[col][c];
                }
            }
        }
    }
    let k = [m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]];
    let power: f64 = x
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let b = basis(i);
            (f64::from(v) - k[0] * b[0] - k[1] * b[1] - k[2] * b[2]).powi(2)
        })
        .sum();
    ((power / x.len() as f64).sqrt(), k[0].hypot(k[1]))
}

fn dbfs(rms: f64) -> f64 {
    20.0 * (rms / FRAC_1_SQRT_2).max(1e-30).log10()
}

fn chunked(l: &mut [f32], r: &mut [f32], chunk: usize, mut f: impl FnMut(&mut [f32], &mut [f32])) {
    for (a, b) in l.chunks_mut(chunk).zip(r.chunks_mut(chunk)) {
        f(a, b);
    }
}

// ---------------------------------------------------------------- processors under test

fn demo_bands() -> [EqBand; 4] {
    let band = |mode, family, freq_hz, q, gain_db, order| EqBand {
        enabled: true,
        mode,
        family,
        freq_hz,
        q,
        gain_db,
        order,
    };
    use FilterFamily::{Bessel, Butterworth, LinkwitzRiley};
    [
        band(
            EqMode::Highpass,
            LinkwitzRiley,
            30.0,
            FRAC_1_SQRT_2,
            0.0,
            FilterOrder::Order4,
        ),
        band(EqMode::Peak, Butterworth, 100.0, 4.0, 6.0, FilterOrder::Order2),
        band(
            EqMode::HighShelf,
            Butterworth,
            8000.0,
            FRAC_1_SQRT_2,
            -4.0,
            FilterOrder::Order2,
        ),
        band(
            EqMode::Lowpass,
            Bessel,
            18_000.0,
            FRAC_1_SQRT_2,
            0.0,
            FilterOrder::Order4,
        ),
    ]
}

fn demo_ir(len: usize) -> Vec<f32> {
    noise(len, 0xC0FF_EE11, 0.05)
        .iter()
        .enumerate()
        .map(|(i, v)| v * (-(i as f32) / (len as f32 / 4.0)).exp() + if i == 0 { 0.7 } else { 0.0 })
        .collect()
}

const STAGES: [&str; 15] = [
    "saturator",
    "eq-bank",
    "svf-peak",
    "svf-allpass1",
    "crossfeed",
    "widener",
    "reverb",
    "compressor",
    "leveler",
    "limiter",
    "dither16",
    "convolver",
    "core-f32",
    "core-q31",
    "core-bypass",
];

/// Runs a fresh instance of `stage` over the buffers in blocks of `chunk` samples.
fn run_stage(stage: &str, l: &mut [f32], r: &mut [f32], chunk: usize) {
    match stage {
        "saturator" => {
            let mut s = AnalogSaturator::new(FS);
            s.set_params(6.0, 0.5);
            chunked(l, r, chunk, |a, b| s.process_in_place(a, b));
        }
        "eq-bank" => {
            let mut eq = ParametricEqBank::new();
            eq.configure_bands(FS, &demo_bands());
            chunked(l, r, chunk, |a, b| eq.process_in_place(a, b));
        }
        "svf-peak" | "svf-allpass1" => {
            let mode = if stage == "svf-peak" {
                EqMode::Peak
            } else {
                EqMode::Allpass1
            };
            let mut f = TptSvfStereo::default();
            f.set_params(FS, mode, 200.0, 2.0, 9.0);
            chunked(l, r, chunk, |a, b| f.process_in_place(a, b));
        }
        "crossfeed" => {
            let mut c = Bs2bCrossfeed::new(FS, Bs2bPreset::Default);
            chunked(l, r, chunk, |a, b| c.process_in_place(a, b));
        }
        "widener" => {
            let mut w = StereoWidener::new(FS);
            w.configure(FS, 1.5, 120.0);
            chunked(l, r, chunk, |a, b| w.process_in_place(a, b));
        }
        "reverb" => {
            let mut ws = vec![0.0; fdn_workspace_len(FS)];
            let mut rv = FdnReverb::prepare(FS, &mut ws).unwrap();
            chunked(l, r, chunk, |a, b| rv.process_in_place(a, b));
        }
        "leveler" => {
            let mut lv = Leveler::new(FS);
            chunked(l, r, chunk, |a, b| lv.process_in_place(a, b, true));
        }
        "compressor" => {
            let mut ws = vec![0.0; compressor_workspace_len(FS)];
            let mut c = Compressor3::prepare(FS, &mut ws).unwrap();
            chunked(l, r, chunk, |a, b| c.process_in_place(a, b));
        }
        "limiter" => {
            let mut lim = TruePeakLimiter::new(FS);
            chunked(l, r, chunk, |a, b| lim.process_in_place(a, b, 4.0));
        }
        "dither16" => {
            let mut d = StereoDither::new(16, DitherProfile::Gesemann48);
            chunked(l, r, chunk, |a, b| d.process_in_place(a, b));
        }
        "convolver" => {
            let ir = demo_ir(3000);
            let req = HybridNupcConvolver::memory_requirements(ir.len(), 64, 4096, &MicroFft).unwrap();
            let backend = SimdBackend::detect_or_baseline();
            for buf in [l, r] {
                let mut ws = vec![0.0; req.total_f32];
                let mut c = HybridNupcConvolver::prepare(&ir, 64, 4096, &mut ws, backend, MicroFft).unwrap();
                let mut out = vec![0.0; chunk];
                for a in buf.chunks_mut(chunk) {
                    let m = a.len();
                    c.process_block(a, &mut out[..m]).unwrap();
                    a.copy_from_slice(&out[..m]);
                }
            }
        }
        "core-f32" | "core-q31" | "core-bypass" => {
            let mut ws = vec![0.0; core_workspace_len(FS)];
            let mut core = AureliaCore::prepare(FS, &mut ws).unwrap();
            if stage == "core-bypass" {
                core.params.limiter_enabled = false;
                core.process_f32_planar::<MicroFft, BypassLiveNode>(l, r, None, None);
                return;
            }
            core.eq.configure_bands(FS, &demo_bands());
            let p = &mut core.params;
            p.stages = StageSet::of(&Stage::ALL);
            p.stages.set(Stage::Live, false);
            p.leveler_enabled = true;
            p.dither_enabled = true;
            p.post_gain_lin = 2.0;
            let ir = demo_ir(3000);
            let req = HybridNupcConvolver::memory_requirements(ir.len(), 64, 4096, &MicroFft).unwrap();
            let backend = SimdBackend::detect_or_baseline();
            let (mut wa, mut wb) = (vec![0.0; req.total_f32], vec![0.0; req.total_f32]);
            let mut ca = HybridNupcConvolver::prepare(&ir, 64, 4096, &mut wa, backend, MicroFft).unwrap();
            let mut cb = HybridNupcConvolver::prepare(&ir, 64, 4096, &mut wb, backend, MicroFft).unwrap();
            let (mut tl, mut tr) = (vec![0.0; 4096], vec![0.0; 4096]);
            if stage == "core-f32" {
                chunked(l, r, chunk, |a, b| {
                    core.process_f32_planar::<MicroFft, BypassLiveNode>(
                        a,
                        b,
                        Some((&mut ca, &mut cb, &mut tl, &mut tr)),
                        None,
                    )
                });
            } else {
                let q = |v: &[f32]| v.iter().map(|&x| aurelia_core::f32_to_q31(x)).collect::<Vec<i32>>();
                let (mut ql, mut qr) = (q(l), q(r));
                let (mut sl, mut sr) = (vec![0.0; 128], vec![0.0; 128]);
                for (a, b) in ql.chunks_mut(chunk).zip(qr.chunks_mut(chunk)) {
                    core.process_q31_planar::<MicroFft, BypassLiveNode>(
                        a,
                        b,
                        &mut sl,
                        &mut sr,
                        Some((&mut ca, &mut cb, &mut tl, &mut tr)),
                        None,
                    );
                }
                for (x, &v) in l.iter_mut().zip(&ql) {
                    *x = aurelia_core::q31_to_f32(v);
                }
                for (x, &v) in r.iter_mut().zip(&qr) {
                    *x = aurelia_core::q31_to_f32(v);
                }
            }
        }
        other => panic!("unknown stage {other}"),
    }
}

fn program(n: usize) -> (Vec<f32>, Vec<f32>) {
    let mix = |seed, f: f64| -> Vec<f32> {
        noise(n, seed, 0.4)
            .iter()
            .zip(tone(n, f / FS, 0.5, 0.0))
            .map(|(a, b)| a + b)
            .collect()
    };
    (mix(11, 997.0), mix(23, 3301.0))
}

// ---------------------------------------------------------------- ITU-R BS.1770 / EBU Tech 3341

#[test]
fn ebu_tech3341_true_peak_cases_15_to_23() {
    let steady = |freq: f64, amp: f64, deg: f64| {
        let mut x = tone(4800, freq, amp, deg.to_radians());
        fade(&mut x, 480);
        x
    };
    let cases = [
        (15, steady(0.25, 0.5, 0.0), -6.0),
        (16, steady(0.25, 0.5, 45.0), -6.0),
        (17, steady(1.0 / 6.0, 0.5, 60.0), -6.0),
        (18, steady(0.125, 0.5, 67.5), -6.0),
        (19, steady(0.25, 1.41, 45.0), 3.0),
        (20, ebu_burst(0), 0.0),
        (21, ebu_burst(1), 0.0),
        (22, ebu_burst(2), 0.0),
        (23, ebu_burst(3), 0.0),
    ];
    let mut failed = Vec::new();
    for (id, x, expected) in cases {
        let meter = f64::from(TruePeakLimiter::measure_true_peak_db(&x));
        let reference = reference_true_peak_db(&x);
        let err = meter - expected;
        println!("3341 #{id}: expected {expected:+.1}, meter {meter:+.2}, 32x reference {reference:+.2} dBTP");
        if !(-0.4..=0.2).contains(&err) {
            failed.push(format!("#{id}: {err:+.2} dB"));
        }
    }
    assert!(failed.is_empty(), "outside +0.2/-0.4 dB: {failed:?}");
}

#[test]
fn limiter_holds_the_ceiling_under_plus_6_dbfs_overloads() {
    let n = 9600;
    let mut ebu19 = tone(n, 0.25, 2.82, PI / 4.0);
    fade(&mut ebu19, 480);
    let burst: Vec<f32> = ebu_burst(0).iter().map(|v| 2.0 * v).collect();
    let mut sweep = log_sweep(n, 20.0, 20_000.0, 2.0);
    fade(&mut sweep, 480);
    let square: Vec<f32> = tone(n, 997.0 / FS, 1.0, 0.1).iter().map(|v| 2.0 * v.signum()).collect();
    let step: Vec<f32> = (0..n).map(|i| if i < 1000 { 0.0 } else { 2.0 }).collect();
    let impulse: Vec<f32> = (0..n).map(|i| if i == 1000 { 2.0 } else { 0.0 }).collect();
    let nyquist: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 2.0 } else { -2.0 }).collect();
    // (name, signal, band-limited enough for the 32x reference to be meaningful)
    let stimuli = [
        ("3341 #19 +6 dB", ebu19, true),
        ("3341 #20 +6 dB", burst, true),
        ("log sweep +6 dB", sweep, true),
        ("997 Hz square +6 dB", square, false),
        ("step +6 dB", step, false),
        ("impulse +6 dB", impulse, false),
        ("fs/2 alternation +6 dB", nyquist, false),
        ("white noise +-2", noise(n, 77, 2.0), false),
    ];
    let mut failed = Vec::new();
    for fs in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        for (name, x, band_limited) in &stimuli {
            let mut worst_meter = f64::MIN;
            let mut worst_ref = f64::MIN;
            for lookahead in [0.5, 2.5, 5.0] {
                let mut lim = TruePeakLimiter::new(fs);
                lim.configure(fs, -1.0, 50.0, lookahead);
                let mut l = x.clone();
                l.resize(x.len() + 512, 0.0);
                let mut r = l.clone();
                lim.process_in_place(&mut l, &mut r, 1.0);
                let metered = f64::from(TruePeakLimiter::measure_true_peak_db(&l));
                worst_meter = worst_meter.max(metered);
                if metered > -1.0 {
                    failed.push(format!("{name} @ {fs} Hz, {lookahead} ms: {metered:+.3} dBTP"));
                }
                if fs == 48_000.0 {
                    worst_ref = worst_ref.max(reference_true_peak_db(&l));
                }
            }
            if fs == 48_000.0 {
                println!("limiter -1 dBTP, {name}: BS.1770 {worst_meter:+.2}, 32x reference {worst_ref:+.2} dBTP");
                if *band_limited && worst_ref > -0.65 {
                    failed.push(format!("{name}: reference {worst_ref:+.3} dBTP"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

// ---------------------------------------------------------------- determinism and stress

#[test]
fn every_stage_is_independent_of_the_block_size() {
    let (l0, r0) = program(16_384);
    for stage in STAGES {
        let (mut rl, mut rr) = (l0.clone(), r0.clone());
        run_stage(stage, &mut rl, &mut rr, 4096 * 4);
        let mut worst = 0.0f32;
        for chunk in CHUNKS {
            let (mut l, mut r) = (l0.clone(), r0.clone());
            run_stage(stage, &mut l, &mut r, chunk);
            for (a, b) in l.iter().chain(&r).zip(rl.iter().chain(&rr)) {
                worst = worst.max((a - b).abs());
            }
        }
        println!("block-size determinism, {stage}: max difference {worst:.1e}");
        assert!(worst < 1e-5, "{stage} depends on the block size: {worst:.1e}");
    }
}

#[test]
fn ten_seconds_of_silence_leave_no_subnormals_or_residue() {
    const N: usize = 480_000;
    for stage in STAGES {
        // Dither keeps emitting its noise on silence by design.
        if stage == "dither16" || stage.starts_with("core-") {
            continue;
        }
        let mut l = noise(N, 5, 0.5);
        l[1000..].fill(0.0);
        let mut r = l.clone();
        run_stage(stage, &mut l, &mut r, 512);
        let subnormal = l.iter().chain(&r).filter(|v| v.is_subnormal()).count();
        let tail = l[N - 48_000..]
            .iter()
            .chain(&r[N - 48_000..])
            .fold(0.0f32, |m, v| m.max(v.abs()));
        println!("silence tail, {stage}: last second peak {tail:.1e}, subnormal outputs {subnormal}");
        assert_eq!(subnormal, 0, "{stage} emits subnormals");
        assert!(tail < 1e-10, "{stage} does not decay: {tail:.1e}");
    }
}

#[test]
fn q31_biquad_comes_to_rest_after_the_input_stops() {
    let mut worst = Vec::new();
    for (freq, q) in [(20.0, 0.707), (20.0, 10.0), (100.0, 4.0), (1000.0, 0.707)] {
        for mode in [Rbj::Lowpass, Rbj::Peak(12.0)] {
            let [b0, b1, b2, a1, a2] = rbj(mode, freq, q);
            let mut f = BiquadQ31::from_f64_coeffs(b0, b1, b2, a1, a2);
            for &v in &noise(1000, 9, 0.1) {
                f.process_sample(aurelia_core::f32_to_q31(v));
            }
            let mut peak = 0i64;
            for i in 0..480_000 {
                let y = f.process_sample(0);
                if i >= 432_000 {
                    peak = peak.max(i64::from(y).abs());
                }
            }
            println!(
                "Q31 {mode:?} {freq} Hz Q {q}: zero-input residue {peak} LSB ({:.0} dBFS peak)",
                20.0 * (peak.max(1) as f64 / 2_147_483_648.0).log10()
            );
            if peak > 1 {
                worst.push(format!("{mode:?} {freq} Hz Q {q}: {peak} LSB"));
            }
        }
    }
    assert!(worst.is_empty(), "zero-input limit cycles: {worst:?}");
}

#[test]
fn every_stage_recovers_from_nan_and_infinity() {
    let (l0, r0) = program(96_000);
    let bad = [(4000usize, f32::NAN), (4001, f32::INFINITY), (4002, f32::NEG_INFINITY)];
    let mut failed = Vec::new();
    for stage in STAGES {
        let (mut l, mut r) = (l0.clone(), r0.clone());
        let (mut zl, mut zr) = (l0.clone(), r0.clone());
        for (i, v) in bad {
            l[i] = v;
            zl[i] = 0.0;
        }
        run_stage(stage, &mut l, &mut r, 256);
        run_stage(stage, &mut zl, &mut zr, 256);
        // A bare stage may pass the bad sample itself through; nothing after it may be touched,
        // and the assembled core must never emit a non-finite value.
        let non_finite = l
            .iter()
            .enumerate()
            .chain(r.iter().enumerate())
            .filter(|(i, v)| !v.is_finite() && (stage.starts_with("core") || !(4000..4003).contains(i)))
            .count();
        // After one second the damage must be gone (the dither differs only by quantization).
        let late = l[52_000..]
            .iter()
            .zip(&zl[52_000..])
            .chain(r[52_000..].iter().zip(&zr[52_000..]))
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        println!("NaN/Inf, {stage}: unwanted non-finite outputs {non_finite}, deviation after 1 s {late:.1e}");
        if !(late < 1e-3 && non_finite == 0) {
            failed.push(format!("{stage}: non-finite {non_finite}, late {late:.1e}"));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// Processes the buffers, first pushing non-finite parameters when `true`.
type Poisonable<'a> = &'a dyn Fn(bool, &mut [f32], &mut [f32]);

#[test]
fn non_finite_parameters_are_ignored() {
    const NAN: f64 = f64::NAN;
    const NANF: f32 = f32::NAN;
    let (l0, r0) = program(4096);
    let compare = |name: &str, run: Poisonable, failed: &mut Vec<String>| {
        let (mut l, mut r) = (l0.clone(), r0.clone());
        let (mut gl, mut gr) = (l0.clone(), r0.clone());
        run(true, &mut l, &mut r);
        run(false, &mut gl, &mut gr);
        if l != gl || r != gr {
            failed.push(name.to_owned());
        }
    };
    let mut failed = Vec::new();
    compare(
        "limiter",
        &|inject, l, r| {
            let mut x = TruePeakLimiter::new(FS);
            if inject {
                x.configure(FS, NANF, NANF, NANF);
            }
            x.process_in_place(l, r, 4.0);
        },
        &mut failed,
    );
    compare(
        "rbj biquad",
        &|inject, l, r| {
            let mut x = RbjBiquadStereo::default();
            x.set_params(FS, EqMode::Peak, 1000.0, 1.0, 6.0);
            if inject {
                x.set_params(FS, EqMode::Peak, NAN, 1.0, 6.0);
                x.set_params(FS, EqMode::Peak, 1000.0, NAN, 6.0);
                x.set_params(FS, EqMode::Peak, 1000.0, 1.0, NAN);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "svf",
        &|inject, l, r| {
            let mut x = TptSvfStereo::default();
            x.set_params(FS, EqMode::Peak, 1000.0, 1.0, 6.0);
            if inject {
                x.set_params(FS, EqMode::Peak, NAN, NAN, NAN);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "eq bank band",
        &|inject, l, r| {
            let mut x = ParametricEqBank::new();
            let mut bands = demo_bands().to_vec();
            if inject {
                bands.insert(
                    0,
                    EqBand {
                        enabled: true,
                        freq_hz: NAN,
                        ..EqBand::default()
                    },
                );
            }
            x.configure_bands(FS, &bands);
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "widener",
        &|inject, l, r| {
            let mut x = StereoWidener::new(FS);
            x.configure(FS, 1.5, 120.0);
            if inject {
                x.configure(FS, NANF, NAN);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "saturator",
        &|inject, l, r| {
            let mut x = AnalogSaturator::new(FS);
            x.set_params(6.0, 0.5);
            if inject {
                x.set_params(NANF, NANF);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "compressor",
        &|inject, l, r| {
            let mut ws = vec![0.0; compressor_workspace_len(FS)];
            let mut x = Compressor3::prepare(FS, &mut ws).unwrap();
            if inject {
                let bad = aurelia_core::CompressorBand {
                    ratio: NANF,
                    ..Default::default()
                };
                x.set_band(1, bad);
                x.set_band(9, Default::default());
                x.set_times(NANF, NANF);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "leveler",
        &|inject, l, r| {
            let mut x = Leveler::new(FS);
            if inject {
                x.set_params(NANF, NANF);
            }
            x.process_in_place(l, r, true);
        },
        &mut failed,
    );
    compare(
        "reverb",
        &|inject, l, r| {
            let mut ws = vec![0.0; fdn_workspace_len(FS)];
            let mut x = FdnReverb::prepare(FS, &mut ws).unwrap();
            if inject {
                x.set_params(NANF, NANF, NANF);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    assert!(failed.is_empty(), "NaN parameters changed the output of: {failed:?}");

    // A limiter built with a nonsense rate must still pass audio, not mute it.
    let mut lim = TruePeakLimiter::new(f64::INFINITY);
    let (mut l, mut r) = (vec![0.5f32; 512], vec![0.5f32; 512]);
    lim.process_in_place(&mut l, &mut r, 1.0);
    assert_eq!(l[511], 0.5);

    // What sizes memory by the rate refuses a nonsense one, without panicking or asking for a
    // workspace the size of the address space.
    for fs in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -48_000.0, 1e12] {
        for len in [
            core_workspace_len(fs),
            compressor_workspace_len(fs),
            fdn_workspace_len(fs),
        ] {
            assert!(len <= core_workspace_len(384_000.0), "{fs}: {len}");
        }
        let mut ws = vec![0.0; core_workspace_len(384_000.0)];
        assert!(AureliaCore::prepare(fs, &mut ws).is_none(), "{fs}");
        assert!(Compressor3::prepare(fs, &mut ws).is_none(), "{fs}");
        assert!(FdnReverb::prepare(fs, &mut ws).is_none(), "{fs}");
    }
}

#[test]
fn core_never_emits_what_a_live_node_poisons() {
    struct Poison;
    impl aurelia_core::LiveDspNode for Poison {
        fn set_sample_rate(&mut self, _: f64) {}
        fn reset(&mut self) {}
        fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
            left[0] = f32::NAN;
            right[1] = f32::INFINITY;
        }
    }
    let mut ws = vec![0.0; core_workspace_len(FS)];
    let mut core = AureliaCore::prepare(FS, &mut ws).unwrap();
    core.params.limiter_enabled = false;
    core.params.stages.set(Stage::Live, true);
    let (mut l, mut r) = program(64);
    core.process_f32_planar::<MicroFft, _>(&mut l, &mut r, None, Some(&mut Poison));
    assert!(l.iter().chain(&r).all(|v| v.is_finite()));
}

// ---------------------------------------------------------------- AES17 metrology

const TONE: f64 = 997.0 / FS;

#[test]
fn aes17_dynamic_range_matches_tpdf_theory() {
    // Flat TPDF leaves LSB/2 rms of total error over 0..fs/2.
    for bits in [16u32, 24] {
        let mut l = tone(96_000, TONE, 0.001, 0.0); // -60 dBFS
        let mut r = l.clone();
        StereoDither::new(bits, DitherProfile::FlatTpdf).process_in_place(&mut l, &mut r);
        let (residual, _) = residual_after_sine(&l, TONE);
        let range = -dbfs(residual);
        let theory = -dbfs(0.5 / f64::from(1u32 << (bits - 1)));
        println!("AES17 dynamic range, {bits}-bit TPDF, 0..24 kHz unweighted: {range:.1} dB (theory {theory:.1})");
        assert!((range - theory).abs() < 0.2);
    }
}

fn thd_n_db(stage: &str, level_db: f64) -> f64 {
    // A reverb (RT60 1.8 s) is only in steady state once its onset transient has died.
    let n = if stage == "reverb" { 480_000 } else { 96_000 };
    let mut l = tone(n, TONE, 10f64.powf(level_db / 20.0), 0.0);
    let mut r = l.clone();
    run_stage(stage, &mut l, &mut r, 512);
    let (residual, amp) = residual_after_sine(&l[n - 48_000..], TONE);
    20.0 * (residual / (amp * FRAC_1_SQRT_2)).log10()
}

#[test]
fn aes17_thd_n_of_the_linear_stages() {
    for stage in [
        "eq-bank",
        "svf-peak",
        "svf-allpass1",
        "crossfeed",
        "widener",
        "reverb",
        "convolver",
    ] {
        for level in [-1.0, -20.0] {
            let v = thd_n_db(stage, level);
            println!("AES17 THD+N 997 Hz {level:+.0} dBFS, {stage}: {v:.1} dB");
            assert!(v < -110.0, "{stage} at {level}: {v:.1} dB");
        }
    }
    for stage in ["saturator", "core-f32"] {
        for level in [-1.0, -20.0] {
            println!(
                "AES17 THD+N 997 Hz {level:+.0} dBFS, {stage} (nonlinear/dithered): {:.1} dB",
                thd_n_db(stage, level)
            );
        }
    }
}

#[test]
fn aes17_thd_n_of_the_limiter_below_and_at_threshold() {
    for (level, limit) in [(-20.0, -130.0), (-1.0, -80.0), (6.0, -60.0)] {
        let mut l = tone(96_000, TONE, 10f64.powf(level / 20.0), 0.0);
        let mut r = l.clone();
        TruePeakLimiter::new(FS).process_in_place(&mut l, &mut r, 1.0);
        let (residual, amp) = residual_after_sine(&l[48_000..], TONE);
        let v = 20.0 * (residual / (amp * FRAC_1_SQRT_2)).log10();
        println!("AES17 THD+N 997 Hz {level:+.0} dBFS, limiter: {v:.1} dB");
        assert!(v < limit, "limiter at {level}: {v:.1} dB");
    }
}

fn hf_residue_dbfs(process: impl Fn(&mut [f32], &mut [f32]), freq_hz: f64, level_db: f64) -> f64 {
    let f = freq_hz / FS;
    let mut l = tone(96_000, f, 10f64.powf(level_db / 20.0), 0.3);
    let mut r = l.clone();
    process(&mut l, &mut r);
    // Above fs/4 every harmonic lands back in band, so all that is left is aliasing and noise.
    dbfs(residual_after_sine(&l[48_000..], f).0)
}

#[test]
fn high_frequency_aliasing_of_the_limiter() {
    for freq in [15_001.0, 17_003.0, 19_001.0, 19_997.0] {
        let v = hf_residue_dbfs(|l, r| TruePeakLimiter::new(FS).process_in_place(l, r, 1.0), freq, 6.0);
        println!("limiter +6 dBFS {freq} Hz: spurious {v:.1} dBFS");
        assert!(v < -50.0, "{freq}: {v:.1} dBFS");
    }
}

/// Limits of the 4x oversampled shaper, 3 dB or more above what it measures. Without any
/// antialiasing the same cases read -76, -27 and -22 dBFS.
#[test]
fn high_frequency_aliasing_of_the_saturator() {
    for (drive, level, limit) in [(0.0, -20.0, -120.0), (0.0, -1.0, -88.0), (6.0, -1.0, -60.0)] {
        for freq in [15_001.0, 17_003.0, 19_001.0, 19_997.0] {
            let v = hf_residue_dbfs(
                |l, r| {
                    let mut s = AnalogSaturator::new(FS);
                    s.set_params(drive, 0.2);
                    s.process_in_place(l, r);
                },
                freq,
                level,
            );
            println!("saturator drive {drive} dB, {level} dBFS {freq} Hz: alias {v:.1} dBFS");
            assert!(v < limit, "drive {drive}, {level} dBFS, {freq} Hz: {v:.1} dBFS");
        }
    }
}

// ---------------------------------------------------------------- f64 golden oracle

#[derive(Clone, Copy, Debug)]
enum Rbj {
    Lowpass,
    Peak(f64),
}

/// Audio EQ Cookbook (R. Bristow-Johnson), written independently of the crate.
fn rbj(kind: Rbj, freq: f64, q: f64) -> [f64; 5] {
    let w = 2.0 * PI * freq / FS;
    let alpha = w.sin() / (2.0 * q);
    let (b, a) = match kind {
        Rbj::Lowpass => {
            let k = 1.0 - w.cos();
            ([k / 2.0, k, k / 2.0], [1.0 + alpha, -2.0 * w.cos(), 1.0 - alpha])
        }
        Rbj::Peak(db) => {
            let g = 10f64.powf(db / 40.0);
            (
                [1.0 + alpha * g, -2.0 * w.cos(), 1.0 - alpha * g],
                [1.0 + alpha / g, -2.0 * w.cos(), 1.0 - alpha / g],
            )
        }
    };
    [b[0] / a[0], b[1] / a[0], b[2] / a[0], a[1] / a[0], a[2] / a[0]]
}

fn direct_form_1(c: [f64; 5], x: &[f32]) -> Vec<f64> {
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    x.iter()
        .map(|&v| {
            let x0 = f64::from(v);
            let y = c[0] * x0 + c[1] * x1 + c[2] * x2 - c[3] * y1 - c[4] * y2;
            (x2, x1, y2, y1) = (x1, x0, y1, y);
            y
        })
        .collect()
}

fn snr_db(out: impl Iterator<Item = f64>, oracle: &[f64]) -> f64 {
    let (mut s, mut e) = (0.0, 0.0);
    for (a, &b) in out.zip(oracle) {
        s += b * b;
        e += (a - b).powi(2);
    }
    10.0 * (s / e.max(1e-300)).log10()
}

#[test]
fn filters_match_an_f64_oracle() {
    let mut x = noise(48_000, 31, 0.1);
    x.extend(log_sweep(48_000, 20.0, 20_000.0, 0.1));
    // At 30 Hz the Q31 figure is set by 32-bit coefficient quantization, not by round-off.
    for (freq, q, min_biquad, min_svf, min_q31) in [
        (30.0, 2.0, 130.0, 60.0, 80.0),
        (1000.0, 0.707, 135.0, 110.0, 130.0),
        (15_000.0, 2.0, 135.0, 120.0, 130.0),
    ] {
        for (kind, mode, gain) in [
            (Rbj::Lowpass, EqMode::Lowpass, 0.0),
            (Rbj::Peak(6.0), EqMode::Peak, 6.0),
        ] {
            let oracle = direct_form_1(rbj(kind, freq, q), &x);

            let mut biquad = RbjBiquadStereo::default();
            biquad.set_params(FS, mode, freq, q, gain);
            let (mut l, mut r) = (x.clone(), x.clone());
            biquad.process_in_place(&mut l, &mut r);
            let a = snr_db(l.iter().map(|&v| f64::from(v)), &oracle);

            let mut svf = TptSvfStereo::default();
            svf.set_params(FS, mode, freq, q, gain);
            let (mut l, mut r) = (x.clone(), x.clone());
            svf.process_in_place(&mut l, &mut r);
            let b = snr_db(l.iter().map(|&v| f64::from(v)), &oracle);

            let [b0, b1, b2, a1, a2] = rbj(kind, freq, q);
            let mut fixed = BiquadQ31::from_f64_coeffs(b0, b1, b2, a1, a2);
            let q_in: Vec<f32> = x
                .iter()
                .map(|&v| aurelia_core::q31_to_f32(aurelia_core::f32_to_q31(v)))
                .collect();
            let q_oracle = direct_form_1(rbj(kind, freq, q), &q_in);
            let out = x
                .iter()
                .map(|&v| f64::from(fixed.process_sample(aurelia_core::f32_to_q31(v))) / 2_147_483_648.0);
            let c = snr_db(out, &q_oracle);

            println!("f64 oracle {mode:?} {freq} Hz Q {q}: biquad {a:.0} dB, SVF (f32) {b:.0} dB, Q31 {c:.0} dB SNR");
            assert!(
                a > min_biquad && b > min_svf && c > min_q31,
                "{mode:?} {freq}: {a:.0}/{b:.0}/{c:.0}"
            );
        }
    }
}

#[test]
fn convolver_matches_f64_direct_convolution() {
    let x = noise(16_384, 41, 0.5);
    let backend = SimdBackend::detect_or_baseline();
    for len in [1usize, 63, 64, 65, 96, 97, 500, 4097] {
        let ir = demo_ir(len);
        let req = HybridNupcConvolver::memory_requirements(len, 64, 256, &MicroFft).unwrap();
        let mut ws = vec![0.0; req.total_f32];
        let mut c = HybridNupcConvolver::prepare(&ir, 64, 256, &mut ws, backend, MicroFft).unwrap();
        let mut y = vec![0.0f32; x.len()];
        for (a, b) in x.chunks(256).zip(y.chunks_mut(256)) {
            c.process_block(a, b).unwrap();
        }
        let oracle: Vec<f64> = (0..x.len())
            .map(|n| {
                (0..len.min(n + 1))
                    .map(|k| f64::from(ir[k]) * f64::from(x[n - k]))
                    .sum()
            })
            .collect();
        let snr = snr_db(y.iter().map(|&v| f64::from(v)), &oracle);
        println!("convolver IR {len}: {snr:.0} dB SNR against f64 direct convolution, latency 0");
        assert!(snr > 110.0, "IR {len}: {snr:.0} dB");
    }
}

#[test]
fn impulse_latency_and_step_gain() {
    let mut lim = TruePeakLimiter::new(FS);
    let (mut l, mut r) = (vec![0.0f32; 1024], vec![0.0f32; 1024]);
    l[0] = 0.5;
    r[0] = 0.5;
    lim.process_in_place(&mut l, &mut r, 1.0);
    assert_eq!(l.iter().position(|&v| v != 0.0), Some(lim.latency_samples()));
    assert_eq!(l[lim.latency_samples()], 0.5);

    for (stage, expected) in [("crossfeed", 0.5), ("widener", 0.5), ("saturator", 0.0)] {
        let (mut l, mut r) = (vec![0.5f32; 96_000], vec![0.5f32; 96_000]);
        run_stage(stage, &mut l, &mut r, 512);
        let end = f64::from(l[95_999]);
        println!("DC step 0.5 through {stage}: settles at {end:.6}");
        assert!((end - expected).abs() < 1e-4, "{stage}: {end}");
    }
}

#[test]
fn report_rounding_is_ties_to_even() {
    // ABNT NBR 5891: an exact half goes to the even digit.
    assert_eq!(
        format!("{:.2} {:.2} {:.0} {:.0}", 0.125, 0.375, 2.5, 3.5),
        "0.12 0.38 2 4"
    );
}
