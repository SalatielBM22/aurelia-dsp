// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The impulse-response resampler against its specification, measured by direct DTFT in `f64`:
//! gain at DC and over the passband, linear phase, and images and aliases.

#![forbid(unsafe_code)]

use core::f64::consts::{PI, TAU};

use aurelia_host::{AureliaError, resample_ir, resample_lead};

const PAIRS: [(f64, f64); 5] = [
    (44_100.0, 48_000.0),
    (48_000.0, 44_100.0),
    (48_000.0, 96_000.0),
    (96_000.0, 48_000.0),
    (44_100.0, 192_000.0),
];

/// `H(f)` of `h` sampled at `fs`, its first tap at time `t0` samples.
fn dtft(h: &[f32], f: f64, fs: f64, t0: f64) -> (f64, f64) {
    h.iter().enumerate().fold((0.0, 0.0), |(re, im), (n, &v)| {
        let w = -TAU * f / fs * (n as f64 + t0);
        (re + f64::from(v) * w.cos(), im + f64::from(v) * w.sin())
    })
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

/// Upper edge of the passband the resampler promises: 20 kHz at 44.1 kHz.
fn pass_edge(src: f64, dst: f64) -> f64 {
    src.min(dst) * 20_000.0 / 44_100.0
}

fn hann_tone(len: usize, f: f64, fs: f64) -> Vec<f32> {
    (0..len)
        .map(|n| {
            let w = 0.5 - 0.5 * (TAU * n as f64 / (len - 1) as f64).cos();
            (0.5 * w * (TAU * f / fs * n as f64).sin()) as f32
        })
        .collect()
}

#[test]
fn gain_holds_from_dc_through_the_passband_for_every_rate_pair() {
    for (src, dst) in PAIRS {
        let lead = resample_lead(src, dst);
        let out = resample_ir(&[1.0], src, dst).unwrap();
        assert_eq!(out.len(), 2 * lead + 1, "{src} -> {dst}");
        let edge = pass_edge(src, dst);
        let mut worst = 0.0f64;
        for i in 0..=400 {
            let f = edge * f64::from(i) / 400.0;
            let (re, im) = dtft(&out, f, dst, -(lead as f64));
            worst = worst.max(db(re.hypot(im)).abs());
        }
        println!("{src} -> {dst} Hz: passband 0..{edge:.0} Hz within {worst:.1e} dB, lead {lead}");
        assert!(worst < 0.02, "{src} -> {dst}: {worst} dB");
    }
}

#[test]
fn a_symmetric_response_keeps_linear_phase() {
    // Linear-phase low-pass, 129 taps around tap 64: a Hann-windowed sinc at 8 kHz.
    let taps: Vec<f32> = (0..129)
        .map(|n| {
            let u = n as f64 - 64.0;
            let sinc = if u == 0.0 {
                1.0
            } else {
                (PI * u / 3.0).sin() / (PI * u / 3.0)
            };
            (sinc * (0.5 + 0.5 * (PI * u / 65.0).cos()) / 3.0) as f32
        })
        .collect();
    // At twice the rate the centre lands on a sample: the taps are symmetric about it.
    let out = resample_ir(&taps, 48_000.0, 96_000.0).unwrap();
    let centre = 128 + resample_lead(48_000.0, 96_000.0);
    let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let asym = (1..=centre)
        .map(|k| (out[centre + k] - out[centre - k]).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(out.len(), 2 * centre + 1);
    assert!(asym <= peak * 1e-6, "asymmetry {asym}");
    // Elsewhere the centre falls between samples; the phase is that of the same delay in seconds.
    for (src, dst) in PAIRS {
        let input = resample_ir(&taps, 48_000.0, src).unwrap();
        let delay_s = 64.0 / 48_000.0 + resample_lead(48_000.0, src) as f64 / src;
        let out = resample_ir(&input, src, dst).unwrap();
        let tau = delay_s * dst + resample_lead(src, dst) as f64;
        let mut worst = 0.0f64;
        for i in 1..=60 {
            let f = 6_000.0 * f64::from(i) / 60.0;
            let (re, im) = dtft(&out, f, dst, -tau);
            worst = worst.max(im.atan2(re).abs());
        }
        println!("{src} -> {dst} Hz: phase off linear by {worst:.1e} rad below 6 kHz");
        assert!(worst < 1e-5, "{src} -> {dst}: {worst} rad");
    }
}

#[test]
fn images_and_aliases_stay_below_minus_120_db() {
    let fold = |f: f64, fs: f64| {
        let f = f.rem_euclid(fs);
        if f > fs / 2.0 { fs - f } else { f }
    };
    for (src, dst) in PAIRS {
        let (tone, ghost) = if dst > src {
            // Up: a tone in the passband and its first image, folded into the output band.
            (15_000.0, fold(src - 15_000.0, dst))
        } else {
            // Down: a tone between the two Nyquist frequencies and where it would alias to.
            let f = 0.5 * (dst / 2.0 + src / 2.0);
            (f, fold(f, dst))
        };
        let x = hann_tone(4096, tone, src);
        let out = resample_ir(&x, src, dst).unwrap();
        let (re, im) = dtft(&x, tone, src, 0.0);
        let reference = re.hypot(im);
        let (re, im) = dtft(&out, ghost, dst, 0.0);
        let level = db(re.hypot(im) / reference);
        println!("{src} -> {dst} Hz: tone {tone:.0} Hz, at {ghost:.0} Hz {level:.1} dB");
        assert!(level < -120.0, "{src} -> {dst}: {level} dB");
    }
}

#[test]
fn equal_rates_copy_and_bad_input_is_refused() {
    let ir = [0.5f32, -0.25, 0.125];
    assert_eq!(resample_ir(&ir, 48_000.0, 48_000.2).unwrap(), ir);
    assert_eq!(resample_lead(48_000.0, 48_000.0), 0);
    assert_eq!(resample_lead(44_100.0, 48_000.0), 105);
    assert_eq!(resample_lead(96_000.0, 48_000.0), 96);
    for fs in [7_999.0, 384_001.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            resample_ir(&ir, fs, 48_000.0),
            Err(AureliaError::InvalidSampleRate { .. })
        ));
        assert!(matches!(
            resample_ir(&ir, 48_000.0, fs),
            Err(AureliaError::InvalidSampleRate { .. })
        ));
    }
    assert!(matches!(
        resample_ir(&[], 44_100.0, 48_000.0),
        Err(AureliaError::InvalidIr { .. })
    ));
    assert!(matches!(
        resample_ir(&[0.0, f32::NAN], 44_100.0, 48_000.0),
        Err(AureliaError::InvalidIr { .. })
    ));
}

#[test]
fn a_rate_that_is_not_a_whole_number_matches_the_rational_path() {
    // 44 100.5 Hz takes the `f64` path, 44 100 Hz the exact one; their kernels nearly coincide.
    let x = hann_tone(512, 1_000.0, 44_100.0);
    let exact = resample_ir(&x, 44_100.0, 48_000.0).unwrap();
    let float = resample_ir(&x, 44_100.5, 48_000.0).unwrap();
    assert_eq!(exact.len(), float.len());
    let worst = exact
        .iter()
        .zip(&float)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < 1e-3, "{worst}");
}
