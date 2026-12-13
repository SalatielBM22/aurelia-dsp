// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Signals, references and the processors under test shared by the `compliance_*` batteries:
//! EBU Tech 3341 (v4.0, 2023) on the ITU-R BS.1770-5 Annex 2 detector, AES17-2020 metrology and
//! numerical stress gates.
//!
//! dBFS follows AES17 (0 dBFS = RMS of a full-scale sine); dBTP is relative to 1.0.
//! fs = 48 kHz unless stated. Rust formats exact ties to even, as ABNT NBR 5891 requires.

// Each battery uses part of it.
#![allow(dead_code, unused_imports)]

pub use core::f64::consts::{FRAC_1_SQRT_2, PI};

pub use aurelia_core::{
    AnalogSaturator, AureliaCore, BiquadQ31, Bs2bCrossfeed, Bs2bPreset, BypassLiveNode, Compressor3, DitherProfile,
    EqBand, EqMode, FdnReverb, FilterFamily, FilterOrder, HybridNupcConvolver, Leveler, ParametricEqBank,
    RbjBiquadStereo, Stage, StageSet, StereoDither, StereoWidener, TptSvfStereo, TruePeakLimiter,
    compressor_workspace_len, core_workspace_len, fdn_workspace_len,
};
pub use rtconv_simd::fft::{Backend as SimdBackend, MicroFft};

pub const FS: f64 = 48_000.0;
pub const CHUNKS: [usize; 6] = [1, 32, 64, 128, 512, 4096];
/// 997 Hz, in cycles per sample.
pub const TONE: f64 = 997.0 / FS;

// ---------------------------------------------------------------- signals and references

/// `freq` in cycles per sample.
pub fn tone(n: usize, freq: f64, amp: f64, phase: f64) -> Vec<f32> {
    (0..n)
        .map(|i| (amp * (2.0 * PI * freq * i as f64 + phase).sin()) as f32)
        .collect()
}

pub fn noise(n: usize, seed: u64, amp: f32) -> Vec<f32> {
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

pub fn log_sweep(n: usize, f0: f64, f1: f64, amp: f64) -> Vec<f32> {
    let k = (f1 / f0).ln();
    let t = n as f64 / FS;
    (0..n)
        .map(|i| {
            let x = i as f64 / n as f64;
            (amp * (2.0 * PI * f0 * t / k * ((x * k).exp() - 1.0)).sin()) as f32
        })
        .collect()
}

pub fn fade(v: &mut [f32], len: usize) {
    let n = v.len();
    for i in 0..len {
        let g = (0.5 - 0.5 * (PI * i as f64 / len as f64).cos()) as f32;
        v[i] *= g;
        v[n - 1 - i] *= g;
    }
}

pub fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..40 {
        term *= (x / (2.0 * k as f64)).powi(2);
        sum += term;
    }
    sum
}

/// Kaiser-windowed sinc, `cutoff` in cycles per sample, taps at offsets `t` in `[-half, half]`.
pub fn sinc(t: f64, cutoff: f64, half: f64, beta: f64) -> f64 {
    let w = bessel_i0(beta * (1.0 - (t / half).powi(2)).max(0.0).sqrt()) / bessel_i0(beta);
    if t == 0.0 {
        2.0 * cutoff * w
    } else {
        (2.0 * PI * cutoff * t).sin() / (PI * t) * w
    }
}

/// Independent true-peak reference: 32x band-limited interpolation, 128 taps per phase.
pub fn reference_true_peak_db(x: &[f32]) -> f64 {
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
pub fn ebu_burst(offset: usize) -> Vec<f32> {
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
pub fn residual_after_sine(x: &[f32], freq: f64) -> (f64, f64) {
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

pub fn dbfs(rms: f64) -> f64 {
    20.0 * (rms / FRAC_1_SQRT_2).max(1e-30).log10()
}

pub fn chunked(l: &mut [f32], r: &mut [f32], chunk: usize, mut f: impl FnMut(&mut [f32], &mut [f32])) {
    for (a, b) in l.chunks_mut(chunk).zip(r.chunks_mut(chunk)) {
        f(a, b);
    }
}

// ---------------------------------------------------------------- processors under test

pub fn demo_bands() -> [EqBand; 4] {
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

pub fn demo_ir(len: usize) -> Vec<f32> {
    noise(len, 0xC0FF_EE11, 0.05)
        .iter()
        .enumerate()
        .map(|(i, v)| v * (-(i as f32) / (len as f32 / 4.0)).exp() + if i == 0 { 0.7 } else { 0.0 })
        .collect()
}

pub const STAGES: [&str; 15] = [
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
pub fn run_stage(stage: &str, l: &mut [f32], r: &mut [f32], chunk: usize) {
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
            chunked(l, r, chunk, |a, b| c.process_in_place_with_fft(&MicroFft, a, b));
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
                core.process_f32_planar::<MicroFft, BypassLiveNode>(l, r, None, None, &MicroFft);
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
                        &MicroFft,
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
                        &MicroFft,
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

pub fn program(n: usize) -> (Vec<f32>, Vec<f32>) {
    let mix = |seed, f: f64| -> Vec<f32> {
        noise(n, seed, 0.4)
            .iter()
            .zip(tone(n, f / FS, 0.5, 0.0))
            .map(|(a, b)| a + b)
            .collect()
    };
    (mix(11, 997.0), mix(23, 3301.0))
}

#[derive(Clone, Copy, Debug)]
pub enum Rbj {
    Lowpass,
    Peak(f64),
}

/// Audio EQ Cookbook (R. Bristow-Johnson), written independently of the crate.
pub fn rbj(kind: Rbj, freq: f64, q: f64) -> [f64; 5] {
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
