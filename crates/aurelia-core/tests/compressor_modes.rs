// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The compressor splitting in the time or in the frequency domain, with movable crossovers.

#![forbid(unsafe_code)]

use aurelia_core::{AureliaCore, BypassLiveNode, Stage, StageSet, core_workspace_len};
use rtconv_simd::fft::MicroFft;
use std::f64::consts::TAU;

const FS: f64 = 48_000.0;
/// Frequency domain at 48 kHz: half a frame of 2048 and a hop of 256.
const LATENCY: usize = 1_280;
const TIME: f32 = 0.0;
const FREQUENCY: f32 = 1.0;

fn with_core<R>(fs: f64, f: impl FnOnce(&mut AureliaCore<'_>) -> R) -> R {
    let mut workspace = vec![0.0; core_workspace_len(fs)];
    let mut core = AureliaCore::prepare(fs, &mut workspace).unwrap();
    core.params.stages = StageSet::of(&[Stage::Compressor]);
    core.params.limiter_enabled = false;
    f(&mut core)
}

fn set(core: &mut AureliaCore<'_>, name: &str, value: f32) {
    let index = Stage::Compressor
        .param_index(name)
        .unwrap_or_else(|| panic!("no control {name}"));
    assert!(core.set_param(Stage::Compressor, index, value));
}

/// Every band at unity: only the splitting is left.
fn neutral(core: &mut AureliaCore<'_>) {
    for name in [
        "low ratio",
        "mid ratio",
        "high ratio",
        "low lift ratio",
        "mid lift ratio",
        "high lift ratio",
    ] {
        set(core, name, 1.0);
    }
}

fn run(core: &mut AureliaCore<'_>, left: &mut [f32], right: &mut [f32], block: usize) {
    for (l, r) in left.chunks_mut(block).zip(right.chunks_mut(block)) {
        core.process_f32_planar::<MicroFft, BypassLiveNode>(l, r, None, None);
    }
}

fn sine(hz: f64, amplitude: f64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (amplitude * (TAU * hz * i as f64 / FS).sin()) as f32)
        .collect()
}

/// Amplitude of the component at a whole number of hertz, over the last second.
fn amplitude(signal: &[f32], hz: f64) -> f64 {
    let tail = &signal[signal.len() - 48_000..];
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &x) in tail.iter().enumerate() {
        let phase = TAU * hz * i as f64 / FS;
        re += f64::from(x) * phase.cos();
        im += f64::from(x) * phase.sin();
    }
    2.0 * (re * re + im * im).sqrt() / tail.len() as f64
}

fn db(ratio: f64) -> f64 {
    20.0 * ratio.max(1e-12).log10()
}

/// Largest second difference: where a click shows.
fn roughness(signal: &[f32]) -> f32 {
    signal
        .windows(3)
        .fold(0.0, |m, w| m.max((w[2] - 2.0 * w[1] + w[0]).abs()))
}

#[test]
fn without_compression_the_frequency_mode_only_delays() {
    for (fs, latency) in [
        (48_000.0, LATENCY),
        (44_100.0, LATENCY),
        (96_000.0, 2_560),
        (192_000.0, 5_120),
    ] {
        with_core(fs, |core| {
            neutral(core);
            set(core, "frequency domain", FREQUENCY);
            assert_eq!(core.compressor.target_latency_samples(), latency, "{fs}");
            let mut state = 5u32;
            let input: Vec<f32> = (0..24_000)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state as i32) as f32 / i32::MAX as f32 * 0.4
                })
                .collect();
            let (mut left, mut right) = (input.clone(), input.clone());
            run(core, &mut left, &mut right, 192);
            assert_eq!(core.compressor.latency_samples(), latency, "{fs}");
            // The saturator (off) and the limiter delay as well.
            let total = core.latency_samples();
            for n in 0..input.len() {
                let expected = if n < total { 0.0 } else { input[n - total] };
                assert!(
                    (left[n] - expected).abs() < 2e-6,
                    "{fs}: sample {n}: {} vs {expected}",
                    left[n]
                );
            }
            assert_eq!(left, right);
        });
    }
}

/// Level change at `hz` with the middle band 12 dB up and nothing else.
fn mid_band_gain(mode: f32, low: f32, high: f32, hz: f64) -> f64 {
    with_core(FS, |core| {
        neutral(core);
        set(core, "frequency domain", mode);
        set(core, "low crossover", low);
        set(core, "high crossover", high);
        set(core, "mid makeup", 12.0);
        let mut left = sine(hz, 0.1, 72_000);
        let mut right = left.clone();
        run(core, &mut left, &mut right, 256);
        db(amplitude(&left, hz) / 0.1)
    })
}

#[test]
fn the_bands_change_where_the_crossovers_are_put() {
    // The frequency mode is sharp: an octave away from a crossover a band has all or nothing.
    for (low, high, expected) in [
        (
            150.0,
            4_000.0,
            [(50.0, 0.0), (300.0, 12.0), (2_000.0, 12.0), (8_000.0, 0.0)],
        ),
        (
            500.0,
            2_000.0,
            [(50.0, 0.0), (250.0, 0.0), (1_000.0, 12.0), (4_000.0, 0.0)],
        ),
        (
            40.0,
            16_000.0,
            [(200.0, 12.0), (1_000.0, 12.0), (8_000.0, 12.0), (22_000.0, 0.0)],
        ),
    ] {
        for (hz, db) in expected {
            let got = mid_band_gain(FREQUENCY, low, high, hz);
            assert!(
                (got - db).abs() < 0.1,
                "frequency, {low}/{high} at {hz} Hz: {got:.2} dB"
            );
        }
    }
    // The time mode splits with first-order filters: soft, and exactly as they say.
    let one_pole = |fc: f64, hz: f64| {
        let a = 1.0 - (-TAU * fc / FS).exp();
        let w = TAU * hz / FS;
        let (re, im) = (1.0 - (1.0 - a) * w.cos(), (1.0 - a) * w.sin());
        let d = re * re + im * im;
        (a * re / d, -a * im / d)
    };
    for (low, high) in [(150.0, 4_000.0), (500.0, 2_000.0)] {
        for hz in [50.0, 300.0, 1_000.0, 8_000.0] {
            let (first, second) = (one_pole(low, hz), one_pole(high, hz));
            let extra = 10f64.powf(12.0 / 20.0) - 1.0;
            let wanted = db((1.0 + extra * (second.0 - first.0)).hypot(extra * (second.1 - first.1)));
            let got = mid_band_gain(TIME, low as f32, high as f32, hz);
            assert!(
                (got - wanted).abs() < 0.1,
                "time, {low}/{high} at {hz} Hz: {got:.2} against {wanted:.2} dB"
            );
        }
    }
}

/// A -6 dBFS tone against a -24 dB threshold at 4:1: output change and the band's gain, in dB.
fn compressed(mode: f32, band: usize, hz: f64) -> (f64, f32) {
    with_core(FS, |core| {
        set(core, "frequency domain", mode);
        for name in ["low", "mid", "high"] {
            set(core, &format!("{name} lift ratio"), 1.0);
            set(core, &format!("{name} threshold"), -24.0);
            set(core, &format!("{name} ratio"), 4.0);
        }
        let mut left = sine(hz, 0.5, 96_000);
        let mut right = left.clone();
        run(core, &mut left, &mut right, 256);
        (db(amplitude(&left, hz) / 0.5), core.compressor.gain_db(band))
    })
}

#[test]
fn the_frequency_detector_reads_true_levels_at_both_ends_of_the_spectrum() {
    // The detection window is the whole frame at the bottom and two hops at the top.
    for (band, hz) in [(0, 50.0), (1, 1_000.0), (2, 10_000.0), (2, 18_000.0)] {
        let (out, gain) = compressed(FREQUENCY, band, hz);
        // 18 dB over the threshold at 4:1 is 13.5 dB down.
        assert!(
            (out + 13.5).abs() < 0.5 && (gain + 13.5).abs() < 0.5,
            "{hz} Hz: {out:.2}, {gain:.2}"
        );
    }
}

#[test]
fn both_domains_drive_the_band_alike() {
    let (time, frequency) = (compressed(TIME, 1, 1_000.0), compressed(FREQUENCY, 1, 1_000.0));
    assert!(
        (time.1 - frequency.1).abs() < 0.7,
        "time {time:?}, frequency {frequency:?}"
    );
    // The soft time crossovers leave part of the tone in bands that compress it less.
    assert!(time.0 > frequency.0, "time {time:?}, frequency {frequency:?}");
}

#[test]
fn moving_a_crossover_while_playing_does_not_click() {
    for mode in [TIME, FREQUENCY] {
        with_core(FS, |core| {
            neutral(core);
            set(core, "frequency domain", mode);
            set(core, "mid makeup", 12.0);
            let mut left = sine(500.0, 0.2, 144_000);
            let mut right = left.clone();
            run(core, &mut left[..60_007], &mut right[..60_007], 64);
            // 500 Hz leaves the boosted middle band for the low one.
            set(core, "low crossover", 1_000.0);
            run(core, &mut left[60_007..], &mut right[60_007..], 64);
            let before = roughness(&left[50_000..60_000]);
            let during = roughness(&left[60_000..70_000]);
            // Measured 1.22 with the ramp in the time domain, 13 with the filter moved at once.
            assert!(
                during < 1.5 * before,
                "mode {mode}: {during} against {before} when steady"
            );
            let (was, is) = (amplitude(&left[..60_000], 500.0), amplitude(&left, 500.0));
            assert!(is < 0.8 * was, "mode {mode}: {was} then {is}");
        });
    }
}

#[test]
fn a_domain_asked_for_during_a_change_is_taken_up_after_it() {
    with_core(FS, |core| {
        neutral(core);
        let input = sine(1_000.0, 0.2, 48_000);
        let (mut left, mut right) = (input.clone(), input.clone());
        // To the frequency domain, back, and to it again before the second change is over.
        for (from, to, mode) in [
            (0, 12_000, TIME),
            (12_000, 24_000, FREQUENCY),
            (24_000, 24_640, TIME),
            (24_640, 48_000, FREQUENCY),
        ] {
            set(core, "frequency domain", mode);
            run(core, &mut left[from..to], &mut right[from..to], 64);
        }
        let late = core.latency_samples();
        for n in 36_000..input.len() {
            assert!(
                (left[n] - input[n - late]).abs() < 2e-6,
                "sample {n}: {} vs {}",
                left[n],
                input[n - late]
            );
        }
        assert_eq!(core.compressor.latency_samples(), LATENCY);
    });
}

#[test]
fn the_frequency_mode_does_not_depend_on_the_block_size() {
    let render = |block: usize| {
        with_core(FS, |core| {
            set(core, "frequency domain", FREQUENCY);
            let mut left = sine(97.0, 0.5, 24_000);
            let mut right = sine(5_003.0, 0.3, 24_000);
            run(core, &mut left[..6_001], &mut right[..6_001], block);
            set(core, "low crossover", 80.0);
            set(core, "high crossover", 6_000.0);
            run(core, &mut left[6_001..12_345], &mut right[6_001..12_345], block);
            set(core, "frequency domain", TIME);
            run(core, &mut left[12_345..], &mut right[12_345..], block);
            (left, right)
        })
    };
    let whole = render(24_000);
    for block in [1, 64, 255, 256, 480] {
        assert!(render(block) == whole, "block {block} differs");
    }
}

#[test]
fn reset_forgets_the_frequency_history() {
    with_core(FS, |core| {
        set(core, "frequency domain", FREQUENCY);
        let tone = sine(440.0, 0.4, 4_000);
        let (mut first, mut right) = (tone.clone(), tone.clone());
        run(core, &mut first, &mut right, 64);
        core.reset();
        let (mut again, mut right) = (tone.clone(), tone.clone());
        run(core, &mut again, &mut right, 64);
        assert_eq!(first, again);
    });
}

#[test]
fn asking_for_the_domain_already_in_use_changes_nothing() {
    let render = |again: bool| {
        with_core(FS, |core| {
            set(core, "frequency domain", FREQUENCY);
            let mut left = sine(440.0, 0.4, 12_000);
            let mut right = left.clone();
            run(core, &mut left[..6_000], &mut right[..6_000], 64);
            if again {
                // A slider may send anything on the way: it counts as the nearest choice.
                set(core, "frequency domain", 0.8);
            }
            run(core, &mut left[6_000..], &mut right[6_000..], 64);
            left
        })
    };
    assert!(render(false) == render(true));
}

/// A tone jumping from under the threshold to 18 dB over it, in the frequency domain.
#[test]
fn a_jump_in_level_is_not_ducked_ahead_of_time_and_echoes_little() {
    const ONSET: usize = 48_000;
    for hz in [60.0, 1_000.0, 8_000.0] {
        with_core(FS, |core| {
            set(core, "frequency domain", FREQUENCY);
            for name in ["low", "mid", "high"] {
                set(core, &format!("{name} lift ratio"), 1.0);
                set(core, &format!("{name} ratio"), 4.0);
            }
            let input: Vec<f32> = (0..60_000)
                .map(|i| (if i < ONSET { 0.02 } else { 0.5 } * (TAU * hz * i as f64 / FS).sin()) as f32)
                .collect();
            let (mut left, mut right) = (input.clone(), input.clone());
            run(core, &mut left, &mut right, 256);
            let late = core.latency_samples();
            // Gain over one period of the tone (2 ms at least) ending at `end` of the input.
            let width = ((FS / hz) as usize).max(96);
            let gain = |end: usize| {
                let peak = |s: &[f32]| s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                db(f64::from(peak(&left[end - width + late..end + late])) / f64::from(peak(&input[end - width..end])))
            };
            for ahead in [1_536, 1_024, 512, 256] {
                assert!(
                    gain(ONSET - ahead).abs() < 0.5,
                    "{hz} Hz, {ahead} samples ahead: {}",
                    gain(ONSET - ahead)
                );
            }
            // Right up to the jump the frame smears some of it backwards.
            assert!((-0.5..4.0).contains(&gain(ONSET)), "{hz} Hz pre-echo: {}", gain(ONSET));
            assert!(
                (gain(ONSET + width + 960) + 12.0).abs() < 2.0,
                "{hz} Hz at 20 ms: {}",
                gain(ONSET + width + 960)
            );
        });
    }
}
