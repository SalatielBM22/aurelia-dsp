// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! ITU-R BS.1770-5 loudness, EBU Tech 3341 minimum requirement signals 1 to 5 (tolerance
//! +-0.1 LU), and the automatic leveler. Signal levels are dBFS peak, as in Tech 3341.

#![forbid(unsafe_code)]

use aurelia_core::{Leveler, LoudnessMeter};

const FS: f64 = 48_000.0;

/// Stereo sine segments of `(level dBFS, seconds)`, fed in blocks of 480 frames.
fn feed(fs: f64, freq: f64, segments: &[(f64, f64)], mut sink: impl FnMut(&mut [f32], &mut [f32])) {
    let mut n = 0u64;
    for &(level, seconds) in segments {
        let amp = if level <= -200.0 { 0.0 } else { 10f64.powf(level / 20.0) };
        let mut left = (seconds * fs).round() as usize;
        while left > 0 {
            let len = left.min(480);
            let mut l: Vec<f32> = (0..len)
                .map(|i| (amp * (core::f64::consts::TAU * freq * (n + i as u64) as f64 / fs).sin()) as f32)
                .collect();
            let mut r = l.clone();
            sink(&mut l, &mut r);
            n += len as u64;
            left -= len;
        }
    }
}

fn meter(fs: f64, segments: &[(f64, f64)]) -> LoudnessMeter {
    let mut m = LoudnessMeter::new(fs);
    feed(fs, 1_000.0, segments, |l, r| m.process(l, r));
    m
}

fn close(name: &str, got: f32, want: f32) {
    println!("{name}: {got:.2} LUFS (expected {want:.1})");
    assert!((got - want).abs() <= 0.1, "{name}: {got:.3}, expected {want}");
}

#[test]
fn ebu_tech3341_signals_1_and_2() {
    for (level, fs) in [
        (-23.0, 48_000.0),
        (-33.0, 48_000.0),
        (-23.0, 44_100.0),
        (-23.0, 96_000.0),
    ] {
        let m = meter(fs, &[(level, 20.0)]);
        let want = level as f32;
        close(
            &format!("Tech 3341 {level} dBFS at {fs} Hz, momentary"),
            m.momentary_lufs(),
            want,
        );
        close("  short-term", m.short_term_lufs(), want);
        close("  integrated", m.integrated_lufs(), want);
    }
}

#[test]
fn ebu_tech3341_signals_3_to_5_gating() {
    let case = |name, segments: &[(f64, f64)]| close(name, meter(FS, segments).integrated_lufs(), -23.0);
    case("Tech 3341 signal 3", &[(-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0)]);
    case(
        "Tech 3341 signal 4",
        &[
            (-72.0, 10.0),
            (-36.0, 10.0),
            (-23.0, 60.0),
            (-36.0, 10.0),
            (-72.0, 10.0),
        ],
    );
    case("Tech 3341 signal 5", &[(-26.0, 20.0), (-20.0, 20.1), (-26.0, 20.0)]);
}

/// BS.1770: a 0 dBFS, 997 Hz sine in one front channel reads -3.01 LKFS.
#[test]
fn bs1770_single_channel_calibration() {
    let mut m = LoudnessMeter::new(FS);
    feed(FS, 997.0, &[(0.0, 5.0)], |l, r| {
        r.fill(0.0);
        m.process(l, r);
    });
    close("BS.1770 calibration", m.integrated_lufs(), -3.01);
}

#[test]
fn silence_reads_minus_infinity_and_reset_forgets() {
    let mut m = meter(FS, &[(-300.0, 5.0)]);
    assert_eq!(m.integrated_lufs(), f32::NEG_INFINITY);
    assert_eq!(m.momentary_lufs(), f32::NEG_INFINITY);
    feed(FS, 1_000.0, &[(-23.0, 5.0)], |l, r| m.process(l, r));
    m.reset();
    assert_eq!(m.integrated_lufs(), f32::NEG_INFINITY);
}

fn level(leveler: &mut Leveler, enabled: bool, input_db: f64, seconds: f64) -> f32 {
    feed(FS, 1_000.0, &[(input_db, seconds)], |l, r| {
        leveler.process_in_place(l, r, enabled)
    });
    leveler.gain_db()
}

#[test]
fn the_leveler_brings_quiet_and_loud_sources_to_the_target() {
    let mut lv = Leveler::new(FS);
    lv.set_params(-16.0, 12.0);
    // Quiet source: rises slowly, 1 dB/s.
    let early = level(&mut lv, true, -26.0, 3.4);
    assert!((2.5..3.5).contains(&early), "after 3.4 s: {early}");
    let there = level(&mut lv, true, -26.0, 12.0);
    assert!((there - 10.0).abs() < 0.1, "{there}");
    // Loud source: comes down quickly.
    let down = level(&mut lv, true, -6.0, 5.0);
    assert!((down + 10.0).abs() < 0.2, "{down}");
}

#[test]
fn the_leveler_holds_its_gain_through_a_pause_and_caps_the_boost() {
    let mut lv = Leveler::new(FS);
    lv.set_params(-16.0, 6.0);
    let before = level(&mut lv, true, -40.0, 20.0);
    assert!((before - 6.0).abs() < 0.01, "boost cap: {before}");
    lv.set_params(-16.0, 12.0);
    let before = level(&mut lv, true, -24.0, 20.0);
    let after = level(&mut lv, true, -300.0, 10.0);
    assert!(
        (after - before).abs() < 0.5,
        "pause moved the gain from {before} to {after}"
    );
}

#[test]
fn a_disabled_leveler_returns_to_unity_and_then_leaves_the_signal_alone() {
    let mut lv = Leveler::new(FS);
    level(&mut lv, true, -30.0, 20.0);
    assert!(lv.gain_db() > 6.0);
    assert_eq!(level(&mut lv, false, -30.0, 1.0), 0.0);
    let x: Vec<f32> = (0..4_800).map(|i| 0.3 * (i as f32 * 0.37).sin()).collect();
    let (mut l, mut r) = (x.clone(), x.clone());
    lv.process_in_place(&mut l, &mut r, false);
    assert_eq!((l, r), (x.clone(), x));
}
