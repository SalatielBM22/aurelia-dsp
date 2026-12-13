// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! What every registered module has to satisfy. A new one is checked by being in the registry.

#![forbid(unsafe_code)]

use aurelia_core::{AureliaCore, BypassLiveNode, Stage, StageSet, core_workspace_len};
use rtconv_simd::fft::MicroFft;

const FS: f64 = 48_000.0;

fn with_core<R>(f: impl FnOnce(&mut AureliaCore<'_>) -> R) -> R {
    let mut workspace = vec![0.0; core_workspace_len(FS)];
    f(&mut AureliaCore::prepare(FS, &mut workspace).unwrap())
}

fn modules() -> impl Iterator<Item = Stage> {
    with_core(|core| {
        Stage::ALL
            .into_iter()
            .filter(|&s| core.module(s).is_some())
            .collect::<Vec<_>>()
    })
    .into_iter()
}

/// A bass note, a mid tone and noise, different on each side.
fn signal() -> (Vec<f32>, Vec<f32>) {
    let mut state = 22_222u32;
    let mut channel = |f: f64| -> Vec<f32> {
        (0..8_000)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = f64::from(state as i32) / f64::from(i32::MAX);
                let t = core::f64::consts::TAU * i as f64 / FS;
                (0.3 * (55.0 * t).sin() + 0.2 * (f * t).sin() + 0.05 * noise) as f32
            })
            .collect()
    };
    (channel(700.0), channel(1_100.0))
}

fn process(core: &mut AureliaCore<'_>, stage: Stage, block: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut left, mut right) = signal();
    let module = core.module_mut(stage).unwrap();
    for (l, r) in left.chunks_mut(block).zip(right.chunks_mut(block)) {
        module.process(l, r);
    }
    (left, right)
}

#[test]
fn the_descriptions_are_true() {
    with_core(|core| {
        for stage in modules() {
            let module = core.module(stage).unwrap();
            assert_eq!(module.params(), stage.params(), "{}", stage.name());
            for (i, p) in stage.params().iter().enumerate() {
                let name = format!("{} \"{}\"", stage.name(), p.name);
                assert!(p.min < p.max && (p.min..=p.max).contains(&p.default), "{name}: {p:?}");
                assert_eq!(stage.param_index(p.name), Some(i), "{name} is not a unique name");
                assert!(
                    (module.get(i) - p.default).abs() < 1e-4,
                    "{name}: starts at {}",
                    module.get(i)
                );
            }
        }
    });
}

#[test]
fn controls_hold_what_they_are_given() {
    with_core(|core| {
        for stage in modules() {
            for (i, p) in stage.params().iter().enumerate() {
                let name = format!("{} \"{}\"", stage.name(), p.name);
                let middle = (0.5 * (p.min + p.max)).round();
                for (asked, held) in [
                    (p.min, p.min),
                    (p.max, p.max),
                    (middle, middle),
                    (p.max + 1e6, p.max),
                    (p.min - 1e6, p.min),
                ] {
                    assert!(core.set_param(stage, i, asked));
                    let got = core.module(stage).unwrap().get(i);
                    assert!(
                        (got - held).abs() < 1e-3 * held.abs().max(1.0),
                        "{name}: {asked} gave {got}"
                    );
                }
                assert!(
                    !core.set_param(stage, i, f32::NAN) && !core.set_param(stage, i, f32::INFINITY),
                    "{name}"
                );
            }
            assert!(!core.set_param(stage, stage.params().len(), 0.0));
        }
    });
}

#[test]
fn the_output_is_finite_at_both_ends_of_every_control() {
    for stage in modules() {
        for end in [false, true] {
            with_core(|core| {
                for (i, p) in stage.params().iter().enumerate() {
                    core.set_param(stage, i, if end { p.max } else { p.min });
                }
                core.module_mut(stage).unwrap().adopt();
                let (left, right) = process(core, stage, 64);
                let peak = left.iter().chain(&right).fold(0.0f32, |m, x| m.max(x.abs()));
                assert!(
                    peak.is_finite() && peak < 16.0,
                    "{} at {}: {peak}",
                    stage.name(),
                    if end { "max" } else { "min" }
                );
            });
        }
    }
}

#[test]
fn the_block_size_does_not_change_the_output_and_reset_forgets() {
    for stage in modules() {
        let whole = with_core(|core| process(core, stage, 8_000));
        for block in [1, 63, 512] {
            assert!(
                with_core(|core| process(core, stage, block)) == whole,
                "{} at block {block}",
                stage.name()
            );
        }
        let again = with_core(|core| {
            process(core, stage, 480);
            core.module_mut(stage).unwrap().reset();
            process(core, stage, 8_000)
        });
        assert!(again == whole, "{} remembers through reset", stage.name());
    }
}

#[test]
fn silence_stays_silent() {
    with_core(|core| {
        for stage in modules() {
            let (mut left, mut right) = ([0.0f32; 2_048], [0.0f32; 2_048]);
            core.module_mut(stage).unwrap().process(&mut left, &mut right);
            assert!(left.iter().chain(&right).all(|&x| x == 0.0), "{}", stage.name());
        }
    });
}

#[test]
fn every_stage_can_run_together() {
    with_core(|core| {
        core.params.stages = StageSet::of(&Stage::ALL);
        let (mut left, mut right) = signal();
        core.process_f32_planar::<MicroFft, BypassLiveNode>(&mut left, &mut right, None, None, &MicroFft);
        assert!(left.iter().chain(&right).all(|x| x.is_finite() && x.abs() <= 1.0));
    });
}
