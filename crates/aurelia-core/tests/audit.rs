// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Gaps found by checking the stages against the literature (References in
//! `docs/ARCHITECTURE_AND_LIMITATIONS.md`), measured on the output.

#![forbid(unsafe_code)]

use aurelia_core::{
    AnalogSaturator, EqBand, EqMode, FdnReverb, FilterFamily, ParametricEqBank, RbjBiquadStereo, fdn_workspace_len,
};

const FS: f64 = 48_000.0;

/// Decay times of the `freq` band of the reverb tail, from the -5..-20 dB and the -30..-45 dB
/// parts of its Schroeder integral, each extrapolated to 60 dB.
fn band_decay(rt60: f32, damp_hz: f32, freq: f64) -> (f64, f64) {
    let mut ws = vec![0.0; fdn_workspace_len(FS)];
    let mut rv = FdnReverb::prepare(FS, &mut ws).unwrap();
    rv.set_params(rt60, damp_hz, 1.0);
    let n = (FS * 2.0 * f64::from(rt60)) as usize;
    let (mut l, mut r) = (vec![0.0f32; n], vec![0.0f32; n]);
    (l[0], r[0]) = (1.0, 1.0);
    rv.process_in_place(&mut l, &mut r);
    // The direct sound is not part of the tail.
    (l[0], r[0]) = (0.0, 0.0);
    for _ in 0..4 {
        let mut band = RbjBiquadStereo::default();
        band.set_params(FS, EqMode::BandpassPeak, freq, 4.0, 0.0);
        band.process_in_place(&mut l, &mut r);
    }
    let mut edc: Vec<f64> = l
        .iter()
        .zip(&r)
        .rev()
        .scan(0.0, |sum, (&a, &b)| {
            *sum += f64::from(a).powi(2) + f64::from(b).powi(2);
            Some(*sum)
        })
        .collect();
    edc.reverse();
    let crossing = |db: f64| edc.iter().position(|&e| e <= edc[0] * 10f64.powf(db / 10.0)).unwrap();
    let t60 = |from: f64, to: f64| (crossing(to) - crossing(from)) as f64 / FS * 60.0 / (from - to);
    (t60(-5.0, -20.0), t60(-30.0, -45.0))
}

/// With one damping filter for all delay lines the short lines die first and the long ones ring
/// on, so a heavily damped tail has two slopes (late/early was 1.95 and 1.61 here).
#[test]
fn reverb_highs_decay_at_one_rate() {
    for (rt60, damp_hz) in [(1.8, 1000.0), (0.6, 1000.0), (1.8, 6500.0)] {
        let (early, late) = band_decay(rt60, damp_hz, 8_000.0);
        let ratio = late / early;
        println!(
            "FDN {rt60} s, damping {damp_hz} Hz, T60 at 8 kHz: early {early:.3} s, late {late:.3} s, ratio {ratio:.2}"
        );
        assert!((0.8..1.25).contains(&ratio), "two-slope decay: {ratio:.2}");
    }
}

/// Magnitude in dB of the analog prototype behind the Audio EQ Cookbook, at `f` Hz.
fn analog_db(mode: EqMode, f: f64, f0: f64, q: f64, gain_db: f64) -> f64 {
    let a = 10f64.powf(gain_db / 40.0);
    let x = f / f0;
    // |c2 s^2 + c1 s + c0| at s = jx
    let mag = |c2: f64, c1: f64, c0: f64| (c0 - c2 * x * x).hypot(c1 * x);
    let sa = a.sqrt();
    let h = match mode {
        EqMode::Peak => mag(1.0, a / q, 1.0) / mag(1.0, 1.0 / (a * q), 1.0),
        EqMode::LowShelf => a * mag(1.0, sa / q, a) / mag(a, sa / q, 1.0),
        EqMode::HighShelf => a * mag(a, sa / q, 1.0) / mag(1.0, sa / q, a),
        _ => unreachable!(),
    };
    20.0 * h.log10()
}

/// Largest distance from the analog curve, 20 Hz to 20 kHz.
fn eq_error_db(family: FilterFamily, mode: EqMode, f0: f64, q: f64, gain_db: f64) -> f64 {
    let mut bank = ParametricEqBank::new();
    let band = EqBand {
        enabled: true,
        mode,
        family,
        freq_hz: f0,
        q,
        gain_db,
        ..EqBand::default()
    };
    bank.configure_bands(FS, &[band]);
    (0..400)
        .map(|i| 20.0 * 1000f64.powf(f64::from(i) / 399.0))
        .map(|f| (20.0 * bank.combined_magnitude_at(FS, f).log10() - analog_db(mode, f, f0, q, gain_db)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn matched_eq_follows_the_analog_curve_up_to_20_khz() {
    for mode in [EqMode::Peak, EqMode::LowShelf, EqMode::HighShelf] {
        let (mut worst, mut worst_rbj) = (0.0f64, 0.0f64);
        for f0 in [100.0, 1_000.0, 5_000.0, 10_000.0, 16_000.0, 20_000.0] {
            for (q, gain_db) in [(0.707, 6.0), (0.707, -12.0), (2.0, 6.0), (1.4, 12.0)] {
                worst = worst.max(eq_error_db(FilterFamily::Matched, mode, f0, q, gain_db));
                worst_rbj = worst_rbj.max(eq_error_db(FilterFamily::Butterworth, mode, f0, q, gain_db));
            }
        }
        println!("{mode:?}: largest error to the analog curve, matched {worst:.2} dB, RBJ {worst_rbj:.2} dB");
        assert!(worst < 1.0, "{mode:?}: {worst:.2} dB");
        // At low frequencies there is nothing to correct.
        assert!(eq_error_db(FilterFamily::Matched, mode, 100.0, 2.0, 6.0) < 0.01);
    }
}

#[test]
fn saturator_antialiasing_leaves_the_pass_band_flat() {
    for freq in [100.0, 1_000.0, 10_000.0, 15_000.0, 20_000.0] {
        let mut s = AnalogSaturator::new(FS);
        s.set_params(0.0, 0.0);
        let tone = |t: f64| 1e-3 * (core::f64::consts::TAU * freq * t / FS).sin();
        let mut l: Vec<f32> = (0..48_000).map(|i| tone(f64::from(i)) as f32).collect();
        let mut r = l.clone();
        s.process_in_place(&mut l, &mut r);
        let power = l[24_000..].iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / 24_000.0;
        let gain_db = 10.0 * (power / (0.5 * 1e-6)).log10();
        println!("saturator, small signal at {freq} Hz: {gain_db:+.3} dB");
        assert!(gain_db.abs() < 0.05, "{freq} Hz: {gain_db:+.3} dB");
        // Above the DC blocker the output is the input, late by the documented amount.
        if freq >= 10_000.0 {
            let late = f64::from(AnalogSaturator::LATENCY_SAMPLES);
            let miss = (24_000..48_000)
                .map(|i| (f64::from(l[i]) - tone(i as f64 - late)).abs())
                .fold(0.0, f64::max);
            assert!(miss < 1e-3 * 0.01, "{freq} Hz: {miss:e} off the delayed input");
        }
    }
}
