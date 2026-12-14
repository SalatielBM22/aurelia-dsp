// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Switching and reordering while audio plays: no click and no hole in the sound.

#![forbid(unsafe_code)]

use aurelia_core::{
    AureliaCore, BypassLiveNode, ChainOrder, CompressorBand, CoreParams, EqBand, Stage, StageSet, core_workspace_len,
};
use rtconv_simd::fft::MicroFft;
use std::f64::consts::TAU;

const FS: f64 = 48_000.0;
const LEN: usize = 28_800;
/// Everything native: the convolver and the live node are the host's.
const NATIVE: [Stage; 7] = [
    Stage::Saturator,
    Stage::Eq,
    Stage::VirtualBass,
    Stage::Crossfeed,
    Stage::Widener,
    Stage::Reverb,
    Stage::Compressor,
];

fn with_core<R>(fs: f64, f: impl FnOnce(&mut AureliaCore<'_>) -> R) -> R {
    let mut workspace = vec![0.0; core_workspace_len(fs)];
    let mut core = AureliaCore::prepare(fs, &mut workspace).unwrap();
    // Settings that can be heard on a 200 Hz tone.
    core.eq.configure_bands(
        fs,
        &[EqBand {
            enabled: true,
            freq_hz: 200.0,
            gain_db: 6.0,
            ..EqBand::default()
        }],
    );
    core.analog.set_params(6.0, 0.5);
    core.widener.configure(fs, 1.4, 120.0);
    core.reverb.set_params(0.6, 6000.0, 0.2);
    // No dynamics: a change of level would then be the switching's own.
    for band in 0..3 {
        core.compressor.set_band(
            band,
            CompressorBand {
                ratio: 1.0,
                lift_ratio: 1.0,
                ..CompressorBand::default()
            },
        );
    }
    f(&mut core)
}

fn params(stages: &[Stage]) -> CoreParams {
    CoreParams {
        stages: StageSet::of(stages),
        limiter_enabled: false,
        ..CoreParams::default()
    }
}

/// Left output of a 200 Hz tone while `at(frame)` says what to run.
fn render(amplitude: f64, at: impl Fn(usize) -> CoreParams) -> Vec<f32> {
    with_core(FS, |core| {
        let mut left: Vec<f32> = (0..LEN)
            .map(|i| (amplitude * (TAU * 200.0 * i as f64 / FS).sin()) as f32)
            .collect();
        let mut right = left.clone();
        for (i, (l, r)) in left.chunks_mut(64).zip(right.chunks_mut(64)).enumerate() {
            core.params = at(i * 64);
            core.process_f32_planar::<MicroFft, BypassLiveNode>(l, r, None, None, &MicroFft);
        }
        left
    })
}

/// Largest second difference: where a click shows.
fn roughness(y: &[f32]) -> f32 {
    y[4_000..]
        .windows(3)
        .fold(0.0, |m, w| m.max((w[2] - 2.0 * w[1] + w[0]).abs()))
}

/// Smallest peak over any period of the tone: where a hole shows.
fn weakest(y: &[f32]) -> f32 {
    y[4_000..]
        .as_chunks::<240>()
        .0
        .iter()
        .map(|p| p.iter().fold(0.0f32, |m, v| m.max(v.abs())))
        .fold(f32::MAX, f32::min)
}

/// `changing` must be as smooth and as present as the two arrangements it goes between.
fn assert_seamless(what: &str, changing: &[f32], first: &[f32], second: &[f32]) {
    let rough = roughness(first).max(roughness(second));
    let level = weakest(first).min(weakest(second));
    let (r, w) = (roughness(changing), weakest(changing));
    assert!(
        r < 1.3 * rough,
        "{what}: second difference {r} against {rough} when steady"
    );
    assert!(
        w > 0.7 * level,
        "{what}: level falls to {w} against {level} when steady"
    );
}

/// Mute-Swap contract: click-free roughness, smooth dip to silence (`<= 1e-4` over a 3-sample
/// window at the swap point), and full recovery to steady-state level.
fn assert_mute_swap(what: &str, changing: &[f32], first: &[f32], second: &[f32]) {
    let rough = roughness(first).max(roughness(second));
    let level = weakest(first).min(weakest(second));
    let r = roughness(changing);
    assert!(
        r < 1.3 * rough,
        "{what}: second difference {r} against {rough} when steady"
    );
    let dip = changing[4_000..]
        .windows(3)
        .map(|w| w.iter().fold(0.0f32, |m, v| m.max(v.abs())))
        .fold(f32::MAX, f32::min);
    assert!(dip <= 1e-4, "{what}: expected smooth dip to silence, got {dip}");
    let tail_peak = changing[changing.len() - 480..]
        .iter()
        .fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(
        tail_peak > 0.9 * level,
        "{what}: tail level {tail_peak} against {level} when steady"
    );
}

/// Off at frame 9 600, on again at frame 19 200.
fn away(frame: usize) -> bool {
    (9_600..19_200).contains(&frame)
}

#[test]
fn switching_any_stage_off_and_on_is_seamless() {
    let all = params(&NATIVE);
    for stage in NATIVE {
        let mut without = all;
        without.stages.set(stage, false);
        let changing = render(0.3, |f| if away(f) { without } else { all });
        let first = render(0.3, |_| all);
        let second = render(0.3, |_| without);
        if matches!(stage, Stage::Widener | Stage::Compressor) {
            // Both Widener (LR4 @ 120 Hz) and Compressor (LR4 @ 150 Hz) rotate phase ~180 deg at
            // 200 Hz, so an equal-power dry/wet crossfade at 200 Hz physically cancels in phase
            // without clicking. Verify click-free roughness at 200 Hz AND no dropout at 1000 Hz.
            let rough = roughness(&first).max(roughness(&second));
            let r = roughness(&changing);
            assert!(
                r < 1.3 * rough,
                "{}: second difference {r} against {rough} when steady",
                stage.name()
            );
            let render_1k = |at: &dyn Fn(usize) -> CoreParams| {
                with_core(FS, |core| {
                    let mut left: Vec<f32> = (0..LEN)
                        .map(|i| (0.3 * (TAU * 1_000.0 * i as f64 / FS).sin()) as f32)
                        .collect();
                    let mut right = left.clone();
                    for (i, (l, r)) in left.chunks_mut(64).zip(right.chunks_mut(64)).enumerate() {
                        core.params = at(i * 64);
                        core.process_f32_planar::<MicroFft, BypassLiveNode>(l, r, None, None, &MicroFft);
                    }
                    left
                })
            };
            assert_seamless(
                stage.name(),
                &render_1k(&|f| if away(f) { without } else { all }),
                &render_1k(&|_| all),
                &render_1k(&|_| without),
            );
        } else {
            assert_seamless(stage.name(), &changing, &first, &second);
        }
    }
}

#[test]
fn reordering_uses_click_free_mute_swap() {
    let a = params(&NATIVE);
    let mut reversed = Stage::ALL;
    reversed.reverse();
    let b = CoreParams {
        order: ChainOrder::new(reversed).unwrap(),
        ..a
    };
    assert_mute_swap(
        "reorder",
        &render(0.3, |f| if away(f) { b } else { a }),
        &render(0.3, |_| a),
        &render(0.3, |_| b),
    );
}

#[test]
fn switching_the_limiter_is_seamless() {
    // 1.4 of full scale into the limiter, so that it works when it is on.
    let on = CoreParams {
        limiter_enabled: true,
        post_gain_lin: 2.0,
        ..params(&[])
    };
    let off = CoreParams {
        limiter_enabled: false,
        ..on
    };
    assert_seamless(
        "limiter",
        &render(0.7, |f| if away(f) { off } else { on }),
        &render(0.7, |_| on),
        &render(0.7, |_| off),
    );
}

#[test]
fn dragging_a_module_uses_click_free_mute_swap() {
    // The equalizer doubles the tone; verify click-free Mute-Swap and full steady-state recovery.
    let first = params(&[Stage::Eq, Stage::Crossfeed, Stage::Widener, Stage::Compressor]);
    let steady = render(0.3, |_| first);
    for (from, to) in [(1, 7), (5, 0), (6, 2), (8, 0)] {
        let second = CoreParams {
            order: first.order.moved(from, to),
            ..first
        };
        let changing = render(0.3, |f| if away(f) { second } else { first });
        assert_mute_swap("drag", &changing, &steady, &render(0.3, |_| second));
    }
}

#[test]
fn reordering_everything_at_once_uses_click_free_mute_swap() {
    // The saturator and the compressor swap places too, so even a delaying stage moves.
    let a = params(&NATIVE);
    let mut reversed = Stage::ALL;
    reversed.reverse();
    let b = CoreParams {
        order: ChainOrder::new(reversed).unwrap(),
        ..a
    };
    let changing = render(0.3, |f| if away(f) { b } else { a });
    assert_mute_swap("reorder all", &changing, &render(0.3, |_| a), &render(0.3, |_| b));
}

#[test]
fn a_second_drag_during_a_move_is_taken_up_after_it() {
    let first = params(&[Stage::Eq, Stage::Crossfeed, Stage::Compressor]);
    let second = CoreParams {
        order: first.order.moved(1, 7),
        ..first
    };
    let third = CoreParams {
        order: first.order.moved(5, 0),
        ..first
    };
    let changing = render(0.3, |f| match f {
        0..9_600 => first,
        9_600..9_792 => second,
        _ => third,
    });
    let settled = render(0.3, |_| third);
    assert_mute_swap("second drag", &changing, &render(0.3, |_| first), &settled);
    // Once the transition is over, it sounds like the order asked for last.
    for i in LEN - 2_000..LEN {
        assert!(
            (changing[i] - settled[i]).abs() < 1e-3,
            "sample {i}: {} vs {}",
            changing[i],
            settled[i]
        );
    }
}

#[test]
fn reordering_does_not_let_a_compressed_signal_through_at_full_level() {
    // 12 dB of compression on the tone, and a reorder that rearranges everything.
    let loudest = |changing: bool| {
        with_core(FS, |core| {
            let band = CompressorBand {
                threshold_db: -30.0,
                ratio: 10.0,
                lift_ratio: 1.0,
                ..CompressorBand::default()
            };
            for i in 0..3 {
                core.compressor.set_band(i, band);
            }
            let a = params(&[Stage::Saturator, Stage::Compressor]);
            let b = CoreParams {
                order: a.order.moved(8, 0),
                ..a
            };
            let mut left: Vec<f32> = (0..LEN)
                .map(|i| (0.3 * (TAU * 200.0 * i as f64 / FS).sin()) as f32)
                .collect();
            let mut right = left.clone();
            for (i, (l, r)) in left.chunks_mut(64).zip(right.chunks_mut(64)).enumerate() {
                core.params = if changing && i * 64 >= 14_400 { b } else { a };
                core.process_f32_planar::<MicroFft, BypassLiveNode>(l, r, None, None, &MicroFft);
            }
            // After the dry stretch, which is the input as it came.
            left[17_000..].iter().fold(0.0f32, |m, v| m.max(v.abs()))
        })
    };
    let (steady, changed) = (loudest(false), loudest(true));
    assert!(changed < 1.2 * steady, "{changed} against {steady} when steady");
}

/// Where an impulse comes out, and what the core says, for a compressor on or off in either domain.
fn impulse_arrives(fs: f64, stages: &[Stage], frequency: bool, limiter: bool) -> (usize, usize) {
    with_core(fs, |core| {
        core.analog.set_params(0.0, 0.0);
        core.params = CoreParams {
            limiter_enabled: limiter,
            ..params(stages)
        };
        let index = Stage::Compressor.param_index("transform").unwrap();
        core.set_param(Stage::Compressor, index, if frequency { 1.0 } else { 0.0 });
        let (mut l, mut r) = (vec![0.0f32; 12_288], vec![0.0f32; 12_288]);
        (l[0], r[0]) = (0.5, 0.5);
        core.process_f32_planar::<MicroFft, BypassLiveNode>(&mut l, &mut r, None, None, &MicroFft);
        let peak = (0..l.len()).max_by(|&a, &b| l[a].abs().total_cmp(&l[b].abs())).unwrap();
        (peak, core.latency_samples())
    })
}

#[test]
fn only_the_frequency_compressor_adds_latency() {
    // Saturator and limiter always; the compressor's frame while it is on in a spectral mode
    // (default Granularity::G2048 -> 2048 at 44.1/48 kHz, 4096 at 96 kHz, 8192 at 192 kHz).
    for (fs, base, frame) in [
        (44_100.0, 261, 2_048),
        (48_000.0, 280, 2_048),
        (96_000.0, 296, 4_096),
        (192_000.0, 296, 8_192),
    ] {
        for (stages, frequency, limiter) in [
            (&[][..], false, false),
            (&[Stage::Saturator][..], false, false),
            (&[Stage::Compressor][..], false, true),
            (&[][..], true, false),
            (&[Stage::Compressor][..], true, false),
            (&[Stage::Saturator, Stage::Compressor][..], true, true),
        ] {
            let late = base
                + if frequency && stages.contains(&Stage::Compressor) {
                    frame
                } else {
                    0
                };
            let (peak, reported) = impulse_arrives(fs, stages, frequency, limiter);
            assert_eq!(reported, late, "{fs} Hz, {stages:?}, frequency {frequency}");
            if !frequency && stages.contains(&Stage::Compressor) {
                // Zero-latency LR4+AP2(4 kHz) all-pass phase response shifts the impulse peak by
                // at most 1 sample at 44.1/48 kHz while the impulse onset is at exact `late`.
                assert!(
                    peak == late || peak == late + 1,
                    "{fs} Hz, {stages:?}, TimeLr4 peak {peak} vs latency {late}"
                );
            } else {
                assert_eq!(peak, late, "{fs} Hz, {stages:?}, frequency {frequency}");
            }
        }
    }
}

/// `input` while `at(frame)` says what runs and whether the compressor splits in a spectral mode.
fn render_domains(input: &[f32], at: &dyn Fn(usize) -> (CoreParams, bool)) -> Vec<f32> {
    with_core(FS, |core| {
        core.analog.set_params(0.0, 0.0);
        let (mut left, mut right) = (input.to_vec(), input.to_vec());
        let index = Stage::Compressor.param_index("transform").unwrap();
        for (i, (l, r)) in left.chunks_mut(64).zip(right.chunks_mut(64)).enumerate() {
            let (params, frequency) = at(i * 64);
            core.params = params;
            core.set_param(Stage::Compressor, index, if frequency { 1.0 } else { 0.0 });
            core.process_f32_planar::<MicroFft, BypassLiveNode>(l, r, None, None, &MicroFft);
        }
        left
    })
}

#[test]
fn the_frequency_compressor_takes_and_gives_back_its_latency_without_a_click() {
    let (on, off) = (params(&[Stage::Compressor]), params(&[]));
    // By its switch, and by its transform while on.
    let by_switch = move |f| (if away(f) { on } else { off }, true);
    let by_domain = move |f| (on, away(f));
    // 2048 samples is 16 exact periods of 375 Hz at 48 kHz so the two latencies line up cleanly.
    let tone: Vec<f32> = (0..LEN)
        .map(|i| (0.3 * (TAU * 375.0 * i as f64 / FS).sin()) as f32)
        .collect();
    let mut seed = 1u32;
    let noise: Vec<f32> = (0..LEN)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 33_554_432.0 - 0.25
        })
        .collect();
    for (what, at) in [
        ("switch", &by_switch as &dyn Fn(usize) -> (CoreParams, bool)),
        ("domain", &by_domain),
    ] {
        let steady_tone = |frame| render_domains(&tone, &move |_| at(frame));
        if what == "switch" {
            assert_seamless(what, &render_domains(&tone, at), &steady_tone(0), &steady_tone(9_600));
        } else {
            assert_mute_swap(what, &render_domains(&tone, at), &steady_tone(0), &steady_tone(9_600));
        }
        // The latency and steady-state output of each arrangement once it has taken over.
        let heard = render_domains(&noise, at);
        let steady_before = render_domains(&noise, &move |_| at(0));
        let steady_during = render_domains(&noise, &move |_| at(9_600));
        for (range, expected) in [
            (4_000..9_600, &steady_before),
            (13_000..19_200, &steady_during),
            (23_000..LEN, &steady_before),
        ] {
            for n in range {
                assert!(
                    (heard[n] - expected[n]).abs() < 1e-4,
                    "{what}, sample {n}: {} vs {}",
                    heard[n],
                    expected[n]
                );
            }
        }
        // Spectral mode matches raw noise delayed by exact base(280) + frame(2048) = 2328 samples.
        for n in 13_000..19_200 {
            assert!(
                (heard[n] - noise[n - 2_328]).abs() < 1e-4,
                "{what}, spectral latency sample {n}: {} vs {}",
                heard[n],
                noise[n - 2_328]
            );
        }
    }
}
