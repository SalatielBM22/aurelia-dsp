// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Virtual bass measured by tone: which harmonics appear, how loud, and what is left alone.

#![forbid(unsafe_code)]

use aurelia_core::VirtualBass;
use std::f64::consts::TAU;

const FS: f64 = 48_000.0;

/// Two seconds of the given tones through the module; the first second is settling.
fn render(bass: &mut VirtualBass, tones: &[(f64, f64)]) -> Vec<f32> {
    let mut left: Vec<f32> = (0..96_000)
        .map(|i| {
            tones
                .iter()
                .map(|&(hz, a)| a * (TAU * hz * i as f64 / FS).sin())
                .sum::<f64>() as f32
        })
        .collect();
    let mut right = left.clone();
    for (l, r) in left.chunks_mut(64).zip(right.chunks_mut(64)) {
        bass.process_in_place(l, r);
    }
    assert_eq!(left, right, "a mono input stays mono");
    left.split_off(48_000)
}

/// Amplitude of the component at a whole number of hertz, over one second.
fn amplitude(signal: &[f32], hz: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &x) in signal.iter().enumerate() {
        let phase = TAU * hz * i as f64 / FS;
        re += f64::from(x) * phase.cos();
        im += f64::from(x) * phase.sin();
    }
    2.0 * (re * re + im * im).sqrt() / signal.len() as f64
}

fn db(ratio: f64) -> f64 {
    20.0 * ratio.max(1e-12).log10()
}

fn fourth_order(r: f64) -> f64 {
    1.0 / (1.0 + r.powi(4))
}

#[test]
fn a_bass_tone_gains_harmonics_two_to_five_at_the_asked_slope() {
    let mut bass = VirtualBass::new(FS);
    bass.set_params(120.0, 0.0, 6.0, 0.0);
    let out = render(&mut bass, &[(100.0, 0.25)]);
    // What reaches the generator, then the weight, the high pass at the cutoff and the low pass
    // at five times it.
    let source = 0.25 * fourth_order(100.0 / 120.0);
    for n in 2..=5 {
        let hz = 100.0 * f64::from(n);
        let weight = 10f64.powf(-6.0 * f64::from(n - 2) / 20.0);
        let expected = source * weight * (1.0 - fourth_order(hz / 120.0)) / (1.0 + (hz / 600.0).powi(4)).sqrt();
        let miss = db(amplitude(&out, hz) / expected);
        assert!(miss.abs() < 0.5, "harmonic {n}: {miss:+.2} dB from {expected:.4}");
    }
    // The fundamental is untouched and nothing else is added.
    assert!(db(amplitude(&out, 100.0) / 0.25).abs() < 0.1);
    for hz in [50.0, 150.0, 700.0, 900.0] {
        assert!(
            db(amplitude(&out, hz) / source) < -60.0,
            "{hz} Hz: {:.1} dB",
            db(amplitude(&out, hz) / source)
        );
    }
}

#[test]
fn the_harmonic_balance_does_not_depend_on_the_level() {
    let relative = |level: f64| {
        let out = render(&mut VirtualBass::new(FS), &[(70.0, level)]);
        [140.0, 210.0, 280.0, 350.0].map(|hz| db(amplitude(&out, hz) / level))
    };
    let (loud, quiet) = (relative(0.5), relative(0.005));
    assert!(loud[0] > -12.0, "second harmonic of a 70 Hz tone: {:.1} dB", loud[0]);
    for (a, b) in loud.iter().zip(quiet) {
        assert!((a - b).abs() < 0.05, "{loud:?} against {quiet:?}");
    }
}

#[test]
fn the_original_bass_can_be_taken_away() {
    let mut bass = VirtualBass::new(FS);
    bass.set_params(120.0, 0.0, 6.0, 1.0);
    let out = render(&mut bass, &[(60.0, 0.25)]);
    // Fourth-order high pass an octave below its cutoff: -24.6 dB.
    assert!(
        (db(amplitude(&out, 60.0) / 0.25) + 24.6).abs() < 0.5,
        "{:.1} dB",
        db(amplitude(&out, 60.0) / 0.25)
    );
    assert!(db(amplitude(&out, 180.0) / 0.25) > -14.0);
}

#[test]
fn what_is_above_the_cutoff_passes() {
    let out = render(&mut VirtualBass::new(FS), &[(1_000.0, 0.5)]);
    assert!(db(amplitude(&out, 1_000.0) / 0.5).abs() < 0.05);
    let power: f64 = out.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / out.len() as f64;
    let residual = power - amplitude(&out, 1_000.0).powi(2) / 2.0;
    assert!(
        residual / power < 1e-6,
        "{:.1} dB of the output is not the tone",
        10.0 * (residual / power).log10()
    );
}

#[test]
fn notes_far_apart_barely_intermodulate() {
    // With the default cutoff of 120 Hz the bands meet at 54 and 84 Hz.
    for (a, b, limit) in [(45.0, 100.0, -11.0), (50.0, 110.0, -11.0), (40.0, 70.0, -6.0)] {
        let out = render(&mut VirtualBass::new(FS), &[(a, 0.2), (b, 0.2)]);
        let (mut harmonics, mut others) = (0.0, 0.0);
        for hz in 100..700 {
            let hz = f64::from(hz);
            let power = amplitude(&out, hz).powi(2);
            if [a, b].iter().any(|f| (2..=5).any(|n| f * f64::from(n) == hz)) {
                harmonics += power;
            } else if hz != a && hz != b {
                others += power;
            }
        }
        let ratio = 10.0 * (others / harmonics).log10();
        assert!(
            ratio < limit,
            "{a} + {b} Hz: other tones {ratio:.1} dB against the harmonics"
        );
    }
}

#[test]
fn no_harmonic_cancels_where_the_bands_meet() {
    for hz in (36..=117).step_by(3) {
        let hz = f64::from(hz);
        let out = render(&mut VirtualBass::new(FS), &[(hz, 0.25)]);
        let n = if 2.0 * hz >= 120.0 { 3.0 } else { 4.0 };
        let source = 0.25 * fourth_order(hz / 120.0);
        let weight = 10f64.powf(-6.0 * (n - 2.0) / 20.0);
        let expected = source * weight * (1.0 - fourth_order(n * hz / 120.0)) / (1.0 + (n * hz / 600.0).powi(4)).sqrt();
        if n * hz >= 120.0 {
            let miss = db(amplitude(&out, n * hz) / expected);
            assert!(miss.abs() < 0.5, "{hz} Hz, harmonic {n}: {miss:+.2} dB");
        }
    }
}

#[test]
fn silence_stays_silent_and_a_note_ends_when_it_ends() {
    let mut bass = VirtualBass::new(FS);
    let (mut left, mut right) = (vec![0.0f32; 4_800], vec![0.0f32; 4_800]);
    bass.process_in_place(&mut left, &mut right);
    assert!(left.iter().chain(&right).all(|&x| x == 0.0));
    let mut left: Vec<f32> = (0..48_000)
        .map(|i| {
            if i < 9_600 {
                (0.5 * (TAU * 60.0 * i as f64 / FS).sin()) as f32
            } else {
                0.0
            }
        })
        .collect();
    let mut right = left.clone();
    bass.process_in_place(&mut left, &mut right);
    let tail = left[24_000..].iter().fold(0.0f32, |m, x| m.max(x.abs()));
    assert!(tail < 1e-6, "still sounding 0.3 s later: {tail:e}");
}
