// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Changing a control while audio runs: it ramps, it does not step, and the result does not
//! depend on the block size.

#![forbid(unsafe_code)]

use aurelia_core::{AureliaCore, BypassLiveNode, EqBand, ParametricEqBank, Stage, StageSet, core_workspace_len};
use rtconv_simd::fft::MicroFft;

const FS: f64 = 48_000.0;

/// Input to output at 48 kHz: saturator and limiter.
const LATENCY: usize = 40 + 240;

fn run(core: &mut AureliaCore<'_>, left: &mut [f32], right: &mut [f32], block: usize) {
    for (l, r) in left.chunks_mut(block).zip(right.chunks_mut(block)) {
        core.process_f32_planar::<MicroFft, BypassLiveNode>(l, r, None, None, &MicroFft);
    }
}

fn sine(hz: f64, amplitude: f64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (amplitude * (core::f64::consts::TAU * hz * i as f64 / FS).sin()) as f32)
        .collect()
}

fn largest_step(signal: &[f32]) -> f32 {
    signal.windows(2).fold(0.0, |m, w| m.max((w[1] - w[0]).abs()))
}

/// Only `stages` run, with neither limiter nor dither.
fn with_core<R>(stages: &[Stage], f: impl FnOnce(&mut AureliaCore<'_>) -> R) -> R {
    let mut workspace = vec![0.0; core_workspace_len(FS)];
    let mut core = AureliaCore::prepare(FS, &mut workspace).unwrap();
    core.params.stages = StageSet::of(stages);
    core.params.limiter_enabled = false;
    f(&mut core)
}

fn index(stage: Stage, name: &str) -> usize {
    stage.param_index(name).unwrap()
}

fn get(core: &AureliaCore<'_>, stage: Stage, name: &str) -> f32 {
    core.module(stage).unwrap().get(index(stage, name))
}

fn set(core: &mut AureliaCore<'_>, stage: Stage, name: &str, value: f32) {
    assert!(core.set_param(stage, index(stage, name), value));
}

#[test]
fn a_running_control_travels_to_its_target_in_twenty_milliseconds() {
    with_core(&[Stage::Widener], |core| {
        let (mut l, mut r) = (vec![0.0; 4096], vec![0.0; 4096]);
        run(core, &mut l[..256], &mut r[..256], 64);
        set(core, Stage::Widener, "width", 2.0);
        let mut seen = vec![get(core, Stage::Widener, "width")];
        for _ in 0..80 {
            run(core, &mut l[..16], &mut r[..16], 16);
            seen.push(get(core, Stage::Widener, "width"));
        }
        assert_eq!(seen[0], 1.0, "nothing moves before audio does");
        assert!(seen.windows(2).all(|w| w[1] >= w[0]), "not monotone: {seen:?}");
        assert!(seen.windows(2).all(|w| w[1] - w[0] < 0.02), "a jump: {seen:?}");
        // 960 samples are 60 ticks of 16.
        assert!(seen[58] < 2.0 && seen[61] == 2.0, "{:?}", &seen[55..64]);
    });
}

#[test]
fn a_stage_that_is_not_running_takes_the_value_at_once() {
    with_core(&[], |core| {
        set(core, Stage::Reverb, "wet", 0.7);
        assert_eq!(get(core, Stage::Reverb, "wet"), 0.7);
        let (mut l, mut r) = ([0.0f32; 64], [0.0f32; 64]);
        run(core, &mut l, &mut r, 64);
        set(core, Stage::Reverb, "wet", 0.1);
        assert_eq!(get(core, Stage::Reverb, "wet"), 0.1);
    });
}

#[test]
fn reset_finishes_the_ramps() {
    with_core(&[Stage::Widener], |core| {
        let (mut l, mut r) = ([0.0f32; 64], [0.0f32; 64]);
        run(core, &mut l, &mut r, 64);
        set(core, Stage::Widener, "width", 0.25);
        core.reset();
        assert_eq!(get(core, Stage::Widener, "width"), 0.25);
    });
}

#[test]
fn a_change_of_level_does_not_step() {
    with_core(&[Stage::Compressor], |core| {
        // No compression, so the band's makeup is a plain gain.
        for name in ["mid ratio", "mid lift ratio"] {
            set(core, Stage::Compressor, name, 1.0);
        }
        let mut left = sine(300.0, 0.2, 24_000);
        let mut right = left.clone();
        run(core, &mut left[..12_000], &mut right[..12_000], 64);
        set(core, Stage::Compressor, "mid makeup", 12.0);
        run(core, &mut left[12_000..], &mut right[12_000..], 64);
        let loud = largest_step(&left[20_000..]);
        let moving = largest_step(&left[11_000..16_000]);
        assert!(moving < 1.05 * loud, "step {moving} against {loud} once settled");
        assert!(
            loud > 3.0 * largest_step(&left[8_000..11_000]),
            "the control did nothing"
        );
    });
}

#[test]
fn the_post_gain_ramps_sample_by_sample() {
    for limiter in [false, true] {
        with_core(&[], |core| {
            core.params.limiter_enabled = limiter;
            core.params.post_gain_lin = 1.0;
            let (mut left, mut right) = (vec![0.25f32; 8_000], vec![0.25f32; 8_000]);
            run(core, &mut left[..4_000], &mut right[..4_000], 64);
            core.params.post_gain_lin = 2.0;
            run(core, &mut left[4_000..], &mut right[4_000..], 64);
            // Past the chain's delay; a constant input shows the gain itself.
            let heard = &left[core.latency_samples()..];
            assert!(
                largest_step(heard) < 0.25 / 900.0,
                "limiter {limiter}: {}",
                largest_step(heard)
            );
            assert_eq!(left[7_999], 0.5);
        });
    }
}

#[test]
fn the_first_block_takes_the_post_gain_at_once() {
    with_core(&[], |core| {
        core.params.post_gain_lin = 2.0;
        let (mut left, mut right) = (vec![0.25f32; 2_000], vec![0.25f32; 2_000]);
        run(core, &mut left, &mut right, 8);
        let late = core.latency_samples();
        assert_eq!(left[late..late + 8], [0.5; 8]);
    });
}

fn bell_at(freq_hz: f64, q: f64, gain_db: f64) -> ParametricEqBank {
    let mut bank = ParametricEqBank::new();
    bank.configure_bands(
        FS,
        &[EqBand {
            enabled: true,
            freq_hz,
            q,
            gain_db,
            ..EqBand::default()
        }],
    );
    bank
}

fn bell(gain_db: f64) -> ParametricEqBank {
    bell_at(300.0, 1.0, gain_db)
}

/// Largest second difference: a click shows here, while the changing level and phase of a filter
/// on the move barely do.
fn roughness(signal: &[f32]) -> f32 {
    signal
        .windows(3)
        .fold(0.0, |m, w| m.max((w[2] - 2.0 * w[1] + w[0]).abs()))
}

/// `first` from the start, then `second` at sample 48 007. Returns the output and the sections
/// left running.
fn change_eq(hz: f64, first: &ParametricEqBank, second: Option<&ParametricEqBank>) -> (Vec<f32>, usize) {
    with_core(&[Stage::Eq], |core| {
        core.set_eq(first);
        let mut left = sine(hz, 0.2, 240_000);
        let mut right = left.clone();
        run(core, &mut left[..48_007], &mut right[..48_007], 64);
        if let Some(bank) = second {
            core.set_eq(bank);
        }
        run(core, &mut left[48_007..], &mut right[48_007..], 64);
        (left, core.eq.active_sections())
    })
}

#[test]
fn an_equalizer_change_glides_and_arrives() {
    let (flat, loud) = (ParametricEqBank::new(), bell(12.0));
    let (heard, sections) = change_eq(300.0, &flat, Some(&loud));
    assert!(
        roughness(&heard[47_000..56_000]) < 1.1 * roughness(&heard[88_000..96_000]),
        "click going up"
    );
    assert_eq!(sections, 1);
    let (reference, _) = change_eq(300.0, &loud, None);
    for i in 88_000..96_000 {
        assert!(
            (heard[i] - reference[i]).abs() < 1e-5,
            "sample {i}: {} vs {}",
            heard[i],
            reference[i]
        );
    }
}

#[test]
fn a_removed_band_rings_out_before_it_is_dropped() {
    // The narrow low one rings for seconds: dropping it after the 20 ms glide was a step of 0.36.
    for (hz, bank) in [
        (300.0, bell(12.0)),
        (30.0, bell_at(30.0, 10.0, 12.0)),
        (300.0, bell_at(300.0, 6.0, -18.0)),
    ] {
        let (heard, sections) = change_eq(hz, &bank, Some(&ParametricEqBank::new()));
        let steady = roughness(&heard[40_000..47_000]).max(roughness(&heard[232_000..]));
        let moving = roughness(&heard[47_000..232_000]);
        assert!(moving < 1.2 * steady, "{hz} Hz: {moving} against {steady} when steady");
        assert_eq!(sections, 0, "{hz} Hz: the removed band still runs");
        assert!((heard[239_999] - sine(hz, 0.2, 240_000)[239_999 - LATENCY]).abs() < 1e-5);
    }
}

#[test]
fn ramps_do_not_depend_on_the_block_size() {
    let render = |block: usize| {
        with_core(
            &[
                Stage::Saturator,
                Stage::Eq,
                Stage::Widener,
                Stage::Reverb,
                Stage::Compressor,
            ],
            |core| {
                core.params.limiter_enabled = true;
                let mut left = sine(150.0, 0.5, 6_000);
                let mut right = sine(211.0, 0.4, 6_000);
                run(core, &mut left[..1_003], &mut right[..1_003], block);
                set(core, Stage::Saturator, "drive", 9.0);
                set(core, Stage::Widener, "mono below", 300.0);
                set(core, Stage::Reverb, "wet", 0.6);
                set(core, Stage::Compressor, "low threshold", -40.0);
                core.params.post_gain_lin = 0.5;
                core.set_eq(&bell(-9.0));
                run(core, &mut left[1_003..], &mut right[1_003..], block);
                (left, right)
            },
        )
    };
    let whole = render(4_096);
    for block in [1, 7, 16, 64, 480] {
        assert!(render(block) == whole, "block {block} differs");
    }
}

#[test]
fn a_new_ceiling_keeps_the_limiter_playing() {
    with_core(&[], |core| {
        core.params.limiter_enabled = true;
        let mut left = sine(300.0, 0.5, 8_000);
        let mut right = left.clone();
        run(core, &mut left[..4_000], &mut right[..4_000], 64);
        core.limiter.configure(FS, -3.0, 50.0, 2.5);
        run(core, &mut left[4_000..], &mut right[4_000..], 64);
        let peak = |range: &[f32]| range.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let gap = peak(&left[4_000..4_120]);
        assert!(gap > 0.4, "the delay line was emptied: peak {gap}");
        assert!(largest_step(&left[3_900..4_300]) < 1.05 * largest_step(&left[2_000..3_900]));
        // And a ceiling lowered under the signal holds once the lookahead has passed.
        core.limiter.configure(FS, -12.0, 50.0, 2.5);
        let (mut l, mut r) = (sine(300.0, 0.5, 4_000), sine(300.0, 0.5, 4_000));
        run(core, &mut l, &mut r, 64);
        assert!(peak(&l[120..]) <= 10f32.powf(-12.0 / 20.0), "{}", peak(&l[120..]));
    });
}
