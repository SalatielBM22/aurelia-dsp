// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The audio-thread engine driven by messages from a control thread.

#![forbid(unsafe_code)]

use std::sync::mpsc;
use std::thread::{self, ThreadId};

use aurelia_core::{
    AureliaCore, Bs2bPreset, CompressorBand, CoreParams, DitherProfile, EqBand, FilterFamily, HostSlots, LiveDspNode,
    ParametricEqBank, Stage, StageSet, StereoDither, core_workspace_len,
};
use aurelia_host::{AureliaError, Command, Controller, Engine, StereoIr, TimeLessFftBackend, TimeLessNupcConvolver};

const FS: f64 = 48_000.0;

fn tone(n: usize, freq: f64, amp: f64) -> Vec<f32> {
    (0..n)
        .map(|i| (amp * (core::f64::consts::TAU * freq * i as f64 / FS).sin()) as f32)
        .collect()
}

fn send(ctl: &mut Controller, command: Command) {
    ctl.send(command).unwrap_or_else(|_| panic!("queue full"));
}

fn run(engine: &mut Engine, l: &mut [f32], r: &mut [f32], block: usize) {
    for (a, b) in l.chunks_mut(block).zip(r.chunks_mut(block)) {
        engine.process(a, b);
    }
}

/// One tap of `gain` at `delay`.
fn tap(delay: usize, gain: f32) -> Vec<f32> {
    let mut ir = vec![0.0; delay + 1];
    ir[delay] = gain;
    ir
}

fn param(stage: Stage, name: &str, value: f32) -> Command {
    Command::Param {
        stage,
        index: stage.param_index(name).unwrap(),
        value,
    }
}

fn all_on() -> CoreParams {
    CoreParams {
        stages: StageSet::of(&[
            Stage::Saturator,
            Stage::Eq,
            Stage::Convolver,
            Stage::VirtualBass,
            Stage::Crossfeed,
            Stage::Widener,
            Stage::Reverb,
            Stage::Compressor,
        ]),
        leveler_enabled: true,
        dither_enabled: true,
        post_gain_lin: 1.3,
        ..CoreParams::default()
    }
}

#[test]
fn commands_have_exactly_the_effect_of_the_direct_calls() {
    let ir: Vec<f32> = (0..3_000)
        .map(|i| (-(i as f32) / 400.0).exp() * (i as f32 * 0.7).sin() * 0.1)
        .collect();
    let bands = [EqBand {
        enabled: true,
        freq_hz: 12_000.0,
        gain_db: 5.0,
        family: FilterFamily::Matched,
        ..EqBand::default()
    }];
    let band = CompressorBand {
        threshold_db: -33.0,
        ratio: 3.0,
        ..CompressorBand::default()
    };

    let (mut engine, mut ctl) = Engine::new(FS);
    let mut bank = ParametricEqBank::new();
    bank.configure_bands(FS, &bands);
    for command in [
        Command::Params(all_on()),
        Command::Eq(Box::new(bank)),
        param(Stage::Saturator, "drive", 5.0),
        param(Stage::Saturator, "warmth", 0.7),
        param(Stage::Crossfeed, "feed", 6.0),
        param(Stage::VirtualBass, "cutoff", 90.0),
        param(Stage::VirtualBass, "remove bass", 0.5),
        param(Stage::Widener, "width", 1.6),
        param(Stage::Widener, "mono below", 180.0),
        param(Stage::Reverb, "decay", 0.9),
        param(Stage::Reverb, "damping", 3_000.0),
        param(Stage::Reverb, "wet", 0.3),
        param(Stage::Compressor, "mid threshold", -33.0),
        param(Stage::Compressor, "mid ratio", 3.0),
        param(Stage::Compressor, "attack", 3.0),
        param(Stage::Compressor, "release", 90.0),
        Command::Leveler {
            target_lufs: -20.0,
            max_boost_db: 8.0,
        },
        Command::Limiter {
            ceiling_db: -3.0,
            release_ms: 80.0,
            lookahead_ms: 4.0,
        },
        Command::Dither {
            bits: 16,
            profile: DitherProfile::FlatTpdf,
        },
        Command::ImpulseResponse(Some(Box::new(StereoIr::new(&ir, &ir).unwrap()))),
    ] {
        send(&mut ctl, command);
    }

    let mut ca = TimeLessNupcConvolver::new(&ir).unwrap();
    let mut cb = TimeLessNupcConvolver::new(&ir).unwrap();
    let mut ws = vec![0.0; core_workspace_len(FS)];
    let mut core = AureliaCore::prepare(FS, &mut ws).unwrap();
    core.params = all_on();
    core.eq.configure_bands(FS, &bands);
    core.analog.set_params(5.0, 0.7);
    core.bass.set_params(90.0, 0.0, 6.0, 0.5);
    core.crossfeed.configure(FS, Bs2bPreset::Cmoy);
    core.widener.configure(FS, 1.6, 180.0);
    core.reverb.set_params(0.9, 3_000.0, 0.3);
    core.compressor.set_band(1, band);
    core.compressor.set_times(3.0, 90.0);
    core.leveler.set_params(-20.0, 8.0);
    core.limiter.configure(FS, -3.0, 80.0, 4.0);
    core.dither = StereoDither::new(16, DitherProfile::FlatTpdf);

    let (mut l, mut r) = (tone(48_000, 440.0, 0.2), tone(48_000, 5_000.0, 0.1));
    let (mut el, mut er) = (l.clone(), r.clone());
    run(&mut engine, &mut el, &mut er, 192);
    let spectral_fft = TimeLessFftBackend::for_sizes(aurelia_core::Compressor3::spectral_fft_sizes(FS));
    let (mut tl, mut tr) = (vec![0.0f32; 256], vec![0.0f32; 256]);
    for (a, b) in l.chunks_mut(192).zip(r.chunks_mut(192)) {
        let slots: HostSlots<'_> = HostSlots {
            convolver: Some((&mut ca, &mut cb, &mut tl, &mut tr)),
            ..HostSlots::with_fft(&spectral_fft)
        };
        core.process_with_spares(a, b, slots);
    }
    assert!(el == l && er == r, "engine and core disagree");

    let meters = ctl.meters();
    assert_eq!(meters.limiter_gain_reduction_db, core.limiter.gain_reduction_db());
    assert_eq!(meters.compressor_gain_db[1], core.compressor.gain_db(1));
    assert_eq!(meters.leveler_gain_db, core.leveler.gain_db());
    assert_eq!(meters.momentary_lufs, core.leveler.meter().momentary_lufs());
    assert_eq!(meters.integrated_lufs, core.leveler.meter().integrated_lufs());
}

#[test]
fn replacing_the_impulse_response_while_playing_does_not_click() {
    let convolver_only = CoreParams {
        stages: StageSet::of(&[Stage::Convolver]),
        limiter_enabled: false,
        ..CoreParams::default()
    };
    let render = |block: usize, swap: bool| {
        let (mut engine, mut ctl) = Engine::new(FS);
        send(&mut ctl, Command::Params(convolver_only));
        let a = tap(0, 0.8);
        send(
            &mut ctl,
            Command::ImpulseResponse(Some(Box::new(StereoIr::new(&a, &a).unwrap()))),
        );
        let mut l = tone(19_200, 200.0, 0.5);
        let mut r = l.clone();
        let (head_l, tail_l) = l.split_at_mut(9_600);
        let (head_r, tail_r) = r.split_at_mut(9_600);
        run(&mut engine, head_l, head_r, block);
        if swap {
            let b = tap(100, -0.8);
            send(
                &mut ctl,
                Command::ImpulseResponse(Some(Box::new(StereoIr::new(&b, &b).unwrap()))),
            );
        }
        run(&mut engine, tail_l, tail_r, block);
        l
    };
    let step = |y: &[f32]| {
        y[1_000..]
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max)
    };
    let swapped = render(192, true);
    println!(
        "IR swap: largest step {:.4} against {:.4} when steady",
        step(&swapped),
        step(&render(192, false))
    );
    assert!(step(&swapped) < 1.1 * step(&render(192, false)));
    // The new response is in force once the crossfade is over and the chain's delay has passed.
    let input = tone(19_200, 200.0, 0.5);
    let late = 280;
    for i in 12_500..19_200 {
        assert!(
            (swapped[i] + 0.8 * input[i - 100 - late]).abs() < 1e-3,
            "sample {i}: {}",
            swapped[i]
        );
    }
    // Mute-Swap dips smoothly to silence at the swap point and settles to the new response.
    let dip = swapped[9_600..11_000]
        .windows(3)
        .map(|w| w.iter().fold(0.0f32, |m, v| m.max(v.abs())))
        .fold(f32::MAX, f32::min);
    assert!(dip <= 1e-4, "expected smooth dip to silence during IR swap, got {dip}");
    for period in swapped[12_500..].as_chunks::<240>().0 {
        let peak = period.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((0.36..0.42).contains(&peak), "{peak}");
    }
    for block in [1, 64, 960] {
        assert_eq!(render(block, true), swapped, "block {block}");
    }
}

#[test]
fn dragging_the_convolver_in_the_engine_uses_click_free_mute_swap() {
    // Twice the signal, so steady level confirms the convolver stays active after moving.
    let params = CoreParams {
        stages: StageSet::of(&[Stage::Convolver, Stage::Widener]),
        limiter_enabled: false,
        ..CoreParams::default()
    };
    let (mut engine, mut ctl) = Engine::new(FS);
    let ir = tap(0, 2.0);
    send(&mut ctl, Command::Params(params));
    send(
        &mut ctl,
        Command::ImpulseResponse(Some(Box::new(StereoIr::new(&ir, &ir).unwrap()))),
    );
    let mut l = tone(19_200, 200.0, 0.3);
    let mut r = l.clone();
    run(&mut engine, &mut l[..9_600], &mut r[..9_600], 192);
    send(
        &mut ctl,
        Command::Params(CoreParams {
            order: params.order.moved(2, 7),
            ..params
        }),
    );
    run(&mut engine, &mut l[9_600..], &mut r[9_600..], 192);
    let late = ctl.latency_samples();
    assert_eq!(late, 280);
    let step = l[late + 960..]
        .windows(2)
        .fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()));
    assert!(step < 0.018, "step {step}");
    let dip = l[9_600..11_000]
        .windows(3)
        .map(|w| w.iter().fold(0.0f32, |m, v| m.max(v.abs())))
        .fold(f32::MAX, f32::min);
    assert!(dip <= 1e-4, "expected smooth dip to silence during reorder, got {dip}");
    // Steady level restored after Mute-Swap completes.
    for (i, period) in l[11_500..].as_chunks::<240>().0.iter().enumerate() {
        let peak = period.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((peak - 0.6).abs() < 0.01, "period {i}: {peak}");
    }
}

#[test]
fn the_controller_reads_the_latency_the_chain_has_now() {
    let (mut engine, mut ctl) = Engine::new(FS);
    assert_eq!(ctl.latency_samples(), 280);
    let on = CoreParams {
        stages: StageSet::of(&[Stage::Compressor]),
        ..CoreParams::default()
    };
    let (mut left, mut right) = ([0.0f32; 192], [0.0f32; 192]);
    for (command, late) in [
        (Command::Params(on), 280),
        (param(Stage::Compressor, "transform", 1.0), 2_328),
        (param(Stage::Compressor, "granularity", 0.0), 792),
        (param(Stage::Compressor, "transform", 3.0), 792),
        (Command::Params(CoreParams::default()), 280),
    ] {
        send(&mut ctl, command);
        // Let any latency-changing crossfade settle before asserting and queuing the next one.
        for _ in 0..20 {
            engine.process(&mut left, &mut right);
        }
        assert_eq!(ctl.latency_samples(), late);
    }
}

/// A 200 Hz tone of 0.3 through `stage`, `change` sent at its crest: the output once under way.
fn changed_at_a_crest(stages: &[Stage], before: Vec<Command>, change: Command) -> Vec<f32> {
    let (mut engine, mut ctl) = Engine::new(FS);
    let params = CoreParams {
        stages: StageSet::of(stages),
        limiter_enabled: false,
        ..CoreParams::default()
    };
    send(&mut ctl, Command::Params(params));
    before.into_iter().for_each(|command| send(&mut ctl, command));
    let mut l = tone(28_800, 200.0, 0.3);
    let mut r = l.clone();
    run(&mut engine, &mut l[..9_660], &mut r[..9_660], 192);
    send(&mut ctl, change);
    run(&mut engine, &mut l[9_660..], &mut r[9_660..], 192);
    l.split_off(3_000)
}

/// Neither a jump (a 0.6 tone at 200 Hz moves 0.016 a sample) nor a hole.
fn assert_comes_in_smoothly(heard: &[f32], ends_at: f32) {
    let step = heard.windows(2).fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()));
    assert!(step < 0.018, "step {step}");
    for (i, period) in heard.as_chunks::<240>().0.iter().enumerate() {
        let peak = period.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((0.29..0.61).contains(&peak), "period {i}: {peak}");
    }
    let last = heard[heard.len() - 240..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!((last - ends_at).abs() < 0.01, "ends at {last}");
}

/// Mute-Swap host replacement: click-free step, smooth dip to silence (`<= 1e-4`), and full
/// recovery to `ends_at`.
fn assert_mute_swaps_smoothly(heard: &[f32], ends_at: f32) {
    let step = heard.windows(2).fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()));
    assert!(step < 0.018, "step {step}");
    let dip = heard
        .windows(3)
        .map(|w| w.iter().fold(0.0f32, |m, v| m.max(v.abs())))
        .fold(f32::MAX, f32::min);
    assert!(dip <= 1e-4, "expected smooth dip to silence, got {dip}");
    let last = heard[heard.len() - 240..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!((last - ends_at).abs() < 0.01, "ends at {last}");
}

fn impulse_response(ir: &[f32]) -> Command {
    Command::ImpulseResponse(Some(Box::new(StereoIr::new(ir, ir).unwrap())))
}

#[test]
fn the_first_impulse_response_is_mute_swapped_in() {
    let heard = changed_at_a_crest(&[Stage::Convolver], vec![], impulse_response(&tap(0, 2.0)));
    assert_mute_swaps_smoothly(&heard, 0.6);
}

#[test]
fn the_first_program_is_mute_swapped_in() {
    let node = Tattle(2.0, mpsc::channel().0);
    let heard = changed_at_a_crest(&[Stage::Live], vec![], Command::LiveNode(Some(Box::new(node))));
    assert_mute_swaps_smoothly(&heard, 0.6);
}

#[test]
fn a_response_with_a_delay_of_its_own_is_switched_on_without_a_hole() {
    // 50 ms, as a long linear-phase filter would have: ten periods, so it lines up again.
    let params = CoreParams {
        stages: StageSet::of(&[Stage::Convolver]),
        limiter_enabled: false,
        ..CoreParams::default()
    };
    let heard = changed_at_a_crest(&[], vec![impulse_response(&tap(2_400, 1.0))], Command::Params(params));
    assert_comes_in_smoothly(&heard, 0.3);
}

/// Reports the thread it is dropped on.
struct Tattle(f32, mpsc::Sender<ThreadId>);

impl Drop for Tattle {
    fn drop(&mut self) {
        // Nobody listens any more once the test is over.
        let _ = self.1.send(thread::current().id());
    }
}

impl LiveDspNode for Tattle {
    fn set_sample_rate(&mut self, _: f64) {}
    fn reset(&mut self) {}
    fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        left.iter_mut().chain(right).for_each(|x| *x *= self.0);
    }
    fn set_control(&mut self, name: &str, value: f64) -> bool {
        let known = name == "gain";
        if known {
            self.0 = value as f32;
        }
        known
    }
    fn set_control_by_index(&mut self, index: usize, value: f64) -> bool {
        index == 0 && self.set_control("gain", value)
    }
}

#[test]
fn a_live_control_can_be_set_by_index() {
    let (mut engine, mut ctl) = Engine::new(FS);
    let params = CoreParams {
        stages: StageSet::of(&[Stage::Live]),
        limiter_enabled: false,
        ..CoreParams::default()
    };
    send(&mut ctl, Command::Params(params));
    send(
        &mut ctl,
        Command::LiveNode(Some(Box::new(Tattle(0.5, mpsc::channel().0)))),
    );
    send(&mut ctl, Command::LiveParamByIndex { index: 0, value: 2.0 });
    send(&mut ctl, Command::LiveParamByIndex { index: 1, value: 9.0 });
    send(
        &mut ctl,
        Command::LiveParamByIndex {
            index: 0,
            value: f64::NAN,
        },
    );
    let (mut l, mut r) = (vec![0.5f32; 8_192], vec![0.5f32; 8_192]);
    run(&mut engine, &mut l, &mut r, 256);
    assert_eq!(l[8_191], 1.0);
}

#[test]
fn replaced_objects_are_handed_back_and_dropped_on_the_control_thread() {
    let (mut engine, mut ctl) = Engine::new(FS);
    let (dropped_tx, dropped) = mpsc::channel();
    let (to_audio, from_control) = mpsc::channel::<()>();
    let (done_tx, done) = mpsc::channel::<f32>();
    let audio = thread::spawn(move || {
        while from_control.recv().is_ok() {
            // Long enough for a crossfade and the chain's delay.
            let (mut l, mut r) = (vec![0.5f32; 4_096], vec![0.5f32; 4_096]);
            engine.process(&mut l, &mut r);
            done_tx.send(l[4_095]).unwrap();
        }
    });
    let block = || {
        to_audio.send(()).unwrap();
        done.recv().unwrap()
    };
    send(
        &mut ctl,
        Command::Params(CoreParams {
            stages: StageSet::of(&[Stage::Live]),
            limiter_enabled: false,
            ..CoreParams::default()
        }),
    );
    send(
        &mut ctl,
        Command::LiveNode(Some(Box::new(Tattle(0.5, dropped_tx.clone())))),
    );
    block();
    assert_eq!(block(), 0.25);
    send(
        &mut ctl,
        Command::LiveParam {
            name: "gain".into(),
            value: 2.0,
        },
    );
    send(
        &mut ctl,
        Command::LiveParam {
            name: "no such".into(),
            value: 9.0,
        },
    );
    send(
        &mut ctl,
        Command::LiveParam {
            name: "gain".into(),
            value: f64::NAN,
        },
    );
    assert_eq!(block(), 1.0);
    send(
        &mut ctl,
        Command::LiveNode(Some(Box::new(Tattle(3.0, dropped_tx.clone())))),
    );
    assert_eq!(block(), 1.5, "new node, once the fade has passed");
    assert!(
        dropped.try_recv().is_err(),
        "the old node must not be dropped on the audio thread"
    );
    ctl.collect();
    assert_eq!(dropped.try_recv(), Ok(thread::current().id()));
    send(&mut ctl, Command::LiveNode(None));
    assert_eq!(block(), 0.5);
    ctl.collect();
    assert_eq!(dropped.try_recv(), Ok(thread::current().id()));
    drop(to_audio);
    audio.join().unwrap();
}

#[test]
fn a_full_queue_gives_the_command_back() {
    let (engine, mut ctl) = Engine::new(FS);
    let mut accepted = 0;
    let rejected = loop {
        match ctl.try_send(param(Stage::Reverb, "wet", 0.1)) {
            Ok(()) => accepted += 1,
            Err((error, command)) => {
                assert_eq!(error, AureliaError::QueueFull);
                break command;
            }
        }
        assert!(accepted <= 10_000);
    };
    assert!(accepted >= 64, "{accepted}");
    assert!(matches!(
        rejected,
        Command::Param {
            stage: Stage::Reverb,
            ..
        }
    ));
    drop(engine);
    let (error, rejected) = ctl.try_send(rejected).err().unwrap();
    assert_eq!(error, AureliaError::EngineDisconnected);
    assert!(ctl.send(rejected).is_err());
}

#[test]
fn a_control_the_stage_does_not_have_never_reaches_the_queue() {
    let (_engine, mut ctl) = Engine::new(FS);
    let wet = Stage::Reverb.param_index("wet").unwrap();
    let cases = [
        (
            Stage::Reverb,
            99,
            0.5,
            AureliaError::UnknownStageParam {
                stage: Stage::Reverb,
                index: 99,
            },
        ),
        (
            Stage::Convolver,
            0,
            0.5,
            AureliaError::UnknownStageParam {
                stage: Stage::Convolver,
                index: 0,
            },
        ),
        (
            Stage::Reverb,
            wet,
            f32::NAN,
            AureliaError::NonFiniteParam {
                stage: Stage::Reverb,
                index: wet,
            },
        ),
    ];
    for (stage, index, value, expected) in cases {
        let (error, back) = ctl.try_send(Command::Param { stage, index, value }).err().unwrap();
        assert_eq!(error, expected);
        assert!(matches!(back, Command::Param { index: i, .. } if i == index));
    }
}

#[test]
fn a_rate_the_engine_cannot_run_at_is_named() {
    for fs in [4_000.0, 400_000.0] {
        assert_eq!(Engine::try_new(fs).err(), Some(AureliaError::InvalidSampleRate { fs }));
    }
    assert!(matches!(
        Engine::try_new(f64::NAN),
        Err(AureliaError::InvalidSampleRate { .. })
    ));
}

#[test]
fn a_bad_impulse_response_is_refused_before_it_reaches_the_audio_thread() {
    assert!(StereoIr::new(&[], &[1.0]).is_err());
    assert!(StereoIr::new(&[1.0], &[f32::NAN]).is_err());
}
