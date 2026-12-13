// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Reorderable effect chain: the order is honoured, changing it does not click.

#![forbid(unsafe_code)]

use aurelia_core::{
    AureliaCore, ChainOrder, CoreParams, EqBand, HostSlots, HybridNupcConvolver, LiveDspNode, STAGE_COUNT,
    SpareConvolvers, Stage, StageSet, TruePeakLimiter, core_workspace_len,
};
use rtconv_simd::fft::{Backend as SimdBackend, MicroFft};

const FS: f64 = 48_000.0;
const LEN: usize = 12_000;

type Conv<'a> = HybridNupcConvolver<'a, MicroFft>;

/// Nonlinear and offset, so that its position in the chain is audible.
struct Bend;

impl LiveDspNode for Bend {
    // Stateless: it is its own second instance, and so can be moved without dropping out.
    fn twin(&mut self) -> Option<&mut dyn LiveDspNode> {
        Some(self)
    }
    fn set_sample_rate(&mut self, _fs: f64) {}
    fn reset(&mut self) {}
    fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        for x in left.iter_mut().chain(right) {
            *x = *x / (1.0 + x.abs()) + 0.05;
        }
    }
}

// One lifetime for both convolvers: the engine takes them as a pair.
fn with_rig<R>(run: impl for<'w> FnOnce(&mut AureliaCore<'_>, &mut Conv<'w>, &mut Conv<'w>) -> R) -> R {
    let ir: Vec<f32> = (0..256)
        .map(|i| match i {
            0 => 0.8,
            100 => 0.25,
            _ => 0.0,
        })
        .collect();
    let simd = SimdBackend::detect_or_baseline();
    let req = Conv::memory_requirements(ir.len(), 64, 64, &MicroFft).unwrap();
    let (mut wa, mut wb) = (vec![0.0; req.total_f32], vec![0.0; req.total_f32]);
    let mut ca = Conv::prepare(&ir, 64, 64, &mut wa, simd, MicroFft).unwrap();
    let mut cb = Conv::prepare(&ir, 64, 64, &mut wb, simd, MicroFft).unwrap();
    let mut ws = vec![0.0; core_workspace_len(FS)];
    let mut core = AureliaCore::prepare(FS, &mut ws).unwrap();
    core.eq.configure_bands(
        FS,
        &[EqBand {
            enabled: true,
            freq_hz: 400.0,
            gain_db: 6.0,
            ..EqBand::default()
        }],
    );
    core.analog.set_params(6.0, 0.5);
    core.widener.configure(FS, 1.4, 120.0);
    core.reverb.set_params(0.6, 6000.0, 0.2);
    run(&mut core, &mut ca, &mut cb)
}

/// Every movable stage on; limiter and dither off so positions are sample accurate.
fn params(order: ChainOrder) -> CoreParams {
    CoreParams {
        stages: StageSet::of(&Stage::ALL),
        leveler_enabled: false,
        limiter_enabled: false,
        dither_enabled: false,
        post_gain_lin: 1.0,
        order,
    }
}

fn signal() -> (Vec<f32>, Vec<f32>) {
    let tone = |f: f64| {
        (0..LEN)
            .map(|i| (0.4 * (core::f64::consts::TAU * f * i as f64 / FS).sin()) as f32)
            .collect()
    };
    (tone(200.0), tone(313.0))
}

fn run_block<'w>(
    core: &mut AureliaCore<'_>,
    ca: &mut Conv<'w>,
    cb: &mut Conv<'w>,
    left: &mut [f32],
    right: &mut [f32],
) {
    let (mut tl, mut tr) = ([0.0f32; 64], [0.0f32; 64]);
    core.process_f32_planar(
        left,
        right,
        Some((ca, cb, &mut tl[..], &mut tr[..])),
        Some(&mut Bend),
        &MicroFft,
    );
}

/// Left output when `order` is requested from the start and `changes` at the given frames.
fn render(block: usize, order: ChainOrder, changes: &[(usize, ChainOrder)], tweak: fn(&mut CoreParams)) -> Vec<f32> {
    with_rig(|core, ca, cb| {
        let (mut left, mut right) = signal();
        let mut at = 0;
        for (l, r) in left.chunks_mut(block).zip(right.chunks_mut(block)) {
            let wanted = changes.iter().rfind(|c| c.0 <= at).map_or(order, |c| c.1);
            let mut p = params(wanted);
            tweak(&mut p);
            core.params = p;
            run_block(core, ca, cb, l, r);
            at += l.len();
        }
        left
    })
}

fn largest_step(y: &[f32]) -> f32 {
    y[2_000..].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max)
}

fn reversed() -> ChainOrder {
    let mut stages = Stage::ALL;
    stages.reverse();
    ChainOrder::new(stages).unwrap()
}

fn permutations(stages: &mut [Stage; STAGE_COUNT], k: usize, out: &mut Vec<[Stage; STAGE_COUNT]>) {
    if k == stages.len() {
        out.push(*stages);
        return;
    }
    for i in k..stages.len() {
        stages.swap(k, i);
        permutations(stages, k + 1, out);
        stages.swap(k, i);
    }
}

#[test]
fn the_default_order_is_the_documented_one() {
    use Stage::*;
    assert_eq!(
        CoreParams::default().order.stages(),
        &[
            Saturator,
            Eq,
            Convolver,
            Live,
            VirtualBass,
            Crossfeed,
            Widener,
            Reverb,
            Compressor
        ]
    );
}

#[test]
fn every_permutation_round_trips_and_duplicates_are_rejected() {
    let mut all = Vec::new();
    permutations(&mut Stage::ALL.clone(), 0, &mut all);
    assert_eq!(all.len(), (1..=STAGE_COUNT).product());
    for stages in all {
        let order = ChainOrder::new(stages).unwrap();
        assert_eq!(ChainOrder::from_bits(order.to_bits()), Some(order));
    }
    assert!(ChainOrder::new([Stage::Eq; STAGE_COUNT]).is_none());
    for bad in [
        0,
        u64::MAX,
        0x0888_8888,
        ChainOrder::default().to_bits() | (1 << (4 * STAGE_COUNT)),
    ] {
        assert_eq!(ChainOrder::from_bits(bad), None, "{bad:#x}");
    }
}

#[test]
fn moved_drags_one_stage_and_keeps_the_others_in_order() {
    use Stage::*;
    let d = ChainOrder::default();
    assert_eq!(
        d.moved(7, 0).stages(),
        &[
            Reverb,
            Saturator,
            Eq,
            Convolver,
            Live,
            VirtualBass,
            Crossfeed,
            Widener,
            Compressor
        ]
    );
    assert_eq!(
        d.moved(0, 2).stages(),
        &[
            Eq,
            Convolver,
            Saturator,
            Live,
            VirtualBass,
            Crossfeed,
            Widener,
            Reverb,
            Compressor
        ]
    );
    assert_eq!(d.moved(9, 0), d);
    for from in 0..STAGE_COUNT {
        for to in 0..STAGE_COUNT {
            let m = d.moved(from, to);
            assert_eq!(m.stages()[to], d.stages()[from]);
            let rest = |o: &ChainOrder, skip: usize| {
                let mut v = o.stages().to_vec();
                v.remove(skip);
                v
            };
            assert_eq!(rest(&m, to), rest(&d, from));
        }
    }
}

#[test]
fn the_engine_matches_the_stages_applied_by_hand_in_that_order() {
    let orders = [
        ChainOrder::default(),
        reversed(),
        ChainOrder::default().moved(7, 0),
        ChainOrder::default().moved(1, 6),
    ];
    let mut outputs = Vec::new();
    for order in orders {
        let by_hand = with_rig(|core, ca, cb| {
            let (mut left, mut right) = signal();
            let mut tmp = [0.0f32; 64];
            for (l, r) in left.chunks_mut(64).zip(right.chunks_mut(64)) {
                for &stage in order.stages() {
                    match stage {
                        Stage::Saturator => core.analog.process_in_place(l, r),
                        Stage::Eq => core.eq.process_in_place(l, r),
                        Stage::Convolver => {
                            let m = l.len();
                            ca.process_block(l, &mut tmp[..m]).unwrap();
                            l.copy_from_slice(&tmp[..m]);
                            cb.process_block(r, &mut tmp[..m]).unwrap();
                            r.copy_from_slice(&tmp[..m]);
                        }
                        Stage::Live => Bend.process_in_place(l, r),
                        Stage::VirtualBass => core.bass.process_in_place(l, r),
                        Stage::Crossfeed => core.crossfeed.process_in_place(l, r),
                        Stage::Widener => core.widener.process_in_place(l, r),
                        Stage::Reverb => core.reverb.process_in_place(l, r),
                        Stage::Compressor => core.compressor.process_in_place_with_fft(&MicroFft, l, r),
                    }
                }
            }
            left
        });
        let engine = render(64, order, &[], |_| {});
        // The limiter is off, but its delay is part of the latency all the same.
        let late = TruePeakLimiter::new(FS).latency_samples();
        assert_eq!(engine[late..], by_hand[..LEN - late], "{order:?}");
        outputs.push(engine);
    }
    assert!(
        outputs.windows(2).all(|w| w[0] != w[1]),
        "orders must be audibly different"
    );
}

/// Like [`render`], with a second pair of convolvers if `spares`, and only `stages` on.
fn dragged(stages: &[Stage], spares: bool, at: usize, to: ChainOrder) -> Vec<f32> {
    // Twice the signal, so that a level is heard that a missing convolver would not give.
    let ir: Vec<f32> = (0..256)
        .map(|i| {
            if i == 0 {
                1.6
            } else if i == 100 {
                0.5
            } else {
                0.0
            }
        })
        .collect();
    let simd = SimdBackend::detect_or_baseline();
    let req = Conv::memory_requirements(ir.len(), 64, 64, &MicroFft).unwrap();
    let mut memory: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0; req.total_f32]).collect();
    let mut convolvers: Vec<Conv<'_>> = memory
        .iter_mut()
        .map(|w| Conv::prepare(&ir, 64, 64, w, simd, MicroFft).unwrap())
        .collect();
    let [ca, cb, sa, sb] = convolvers.as_mut_slice() else {
        unreachable!()
    };
    let mut ws = vec![0.0; core_workspace_len(FS)];
    let mut core = AureliaCore::prepare(FS, &mut ws).unwrap();
    core.params = CoreParams {
        stages: StageSet::of(stages),
        limiter_enabled: false,
        ..CoreParams::default()
    };
    core.widener.configure(FS, 1.4, 120.0);
    let (mut left, mut right) = signal();
    let (mut tl, mut tr) = ([0.0f32; 64], [0.0f32; 64]);
    for (i, (l, r)) in left.chunks_mut(64).zip(right.chunks_mut(64)).enumerate() {
        if i * 64 >= at {
            core.params.order = to;
        }
        let spare: SpareConvolvers = (&mut *sa, &mut *sb);
        let slots = HostSlots {
            convolver: Some((&mut *ca, &mut *cb, &mut tl[..], &mut tr[..])),
            spare_convolver: spares.then_some(spare),
            live: Some(&mut Bend),
            ..HostSlots::with_fft(&MicroFft)
        };
        core.process_with_spares(l, r, slots);
    }
    left
}

/// Largest second difference past the start, and the smallest peak over a period of the tone.
fn heard(y: &[f32]) -> (f32, f32) {
    let rough = y[4_000..]
        .windows(3)
        .fold(0.0f32, |m, w| m.max((w[2] - 2.0 * w[1] + w[0]).abs()));
    let weakest = y[4_000..]
        .as_chunks::<240>()
        .0
        .iter()
        .map(|p| p.iter().fold(0.0f32, |m, v| m.max(v.abs())))
        .fold(f32::MAX, f32::min);
    (rough, weakest)
}

#[test]
fn the_convolver_moves_without_dropping_out_when_it_has_a_second_instance() {
    let stages = [Stage::Convolver, Stage::Widener];
    // The convolver goes past the widener, and its echo would replay a splice in its input.
    let (a, b) = (ChainOrder::default(), ChainOrder::default().moved(2, 7));
    let steady = [
        heard(&dragged(&stages, true, LEN, b)),
        heard(&dragged(&stages, true, 0, b)),
    ];
    let (rough, weakest) = heard(&dragged(&stages, true, 4_800, b));
    let (limit, level) = (steady[0].0.max(steady[1].0), steady[0].1.min(steady[1].1));
    assert!(
        rough < 1.3 * limit,
        "second difference {rough} against {limit} when steady"
    );
    assert!(weakest > 0.9 * level, "level {weakest} against {level} when steady");
    // With a single instance it steps aside for a moment instead, still without a click.
    let alone = dragged(&stages, false, 4_800, b);
    assert!(
        heard(&alone).0 < 1.3 * limit,
        "second difference {} when stepping aside",
        heard(&alone).0
    );
    assert!(a != b);
}

#[test]
fn reordering_everything_while_playing_does_not_click() {
    let (a, b) = (ChainOrder::default(), reversed());
    let (sa, sb) = (render(64, a, &[], |_| {}), render(64, b, &[], |_| {}));
    let steady_step = largest_step(&sa).max(largest_step(&sb));
    let roughness = |y: &[f32]| {
        y[2_000..]
            .windows(3)
            .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
            .fold(0.0f32, f32::max)
    };
    let steady_rough = roughness(&sa).max(roughness(&sb));
    let changed = render(64, a, &[(4_800, b)], |_| {});
    let step = largest_step(&changed);
    let rough = roughness(&changed);
    assert!(
        rough < 1.3 * steady_rough,
        "second difference {rough} against {steady_rough} when steady"
    );
    assert!(
        step < 1.5 * steady_step,
        "step {step} against {steady_step} when steady"
    );
    assert_eq!(changed[..4_800], sa[..4_800]);
}

#[test]
fn reordering_is_independent_of_the_block_size() {
    let (a, b) = (ChainOrder::default(), reversed());
    let reference = render(1, a, &[(4_096, b)], |_| {});
    for block in [32, 64, 128, 512, 4_096] {
        assert_eq!(render(block, a, &[(4_096, b)], |_| {}), reference, "block {block}");
    }
}

#[test]
fn dragging_a_switched_off_stage_changes_nothing() {
    let no_reverb: fn(&mut CoreParams) = |p| p.stages.set(Stage::Reverb, false);
    let a = ChainOrder::default();
    assert_eq!(
        render(64, a, &[(4_800, a.moved(7, 0))], no_reverb),
        render(64, a, &[], no_reverb)
    );
}

/// Stages with memory only, so silence in must give silence out.
fn with_memory() -> CoreParams {
    CoreParams {
        stages: StageSet::of(&[Stage::Eq, Stage::Convolver, Stage::Reverb]),
        limiter_enabled: false,
        ..CoreParams::default()
    }
}

#[test]
fn a_stage_switched_back_on_does_not_replay_old_audio() {
    let peak = with_rig(|core, ca, cb| {
        let (mut left, mut right) = signal();
        core.params = with_memory();
        for (l, r) in left.chunks_mut(64).zip(right.chunks_mut(64)) {
            run_block(core, ca, cb, l, r);
        }
        let off = CoreParams {
            limiter_enabled: false,
            ..CoreParams::default()
        };
        let mut peak = 0.0f32;
        // Long enough for the fade and for the chain's delay to empty, then back on with nothing at
        // the input.
        for (params, blocks) in [(off, 64), (with_memory(), 100)] {
            core.params = params;
            for _ in 0..blocks {
                let (mut l, mut r) = ([0.0f32; 64], [0.0f32; 64]);
                run_block(core, ca, cb, &mut l, &mut r);
                if params.stages.contains(Stage::Reverb) {
                    peak = l.iter().chain(&r).fold(peak, |m, x| m.max(x.abs()));
                }
            }
        }
        peak
    });
    assert_eq!(peak, 0.0, "audio from before the stages were switched off came back");
}

/// Saturator, EQ and live node switched together per block. Delay effects stay on: one that is
/// switched on repeats its own abrupt start later, which is not the switch clicking.
fn switching(on: fn(usize) -> bool) -> Vec<f32> {
    with_rig(|core, ca, cb| {
        let (mut left, mut right) = signal();
        for (i, (l, r)) in left.chunks_mut(64).zip(right.chunks_mut(64)).enumerate() {
            let mut p = params(ChainOrder::default());
            for stage in [Stage::Saturator, Stage::Eq, Stage::Live] {
                p.stages.set(stage, on(i));
            }
            core.params = p;
            run_block(core, ca, cb, l, r);
        }
        left
    })
}

#[test]
fn switching_a_stage_while_playing_does_not_click() {
    let steady = largest_step(&switching(|_| true)).max(largest_step(&switching(|_| false)));
    // Off at frame 4 800, on again at frame 8 000.
    let step = largest_step(&switching(|i| !(75..125).contains(&i)));
    assert!(step < 1.5 * steady, "step {step} against {steady} when steady");
}

#[test]
fn a_second_change_during_the_fade_wins() {
    let (a, b, c) = (ChainOrder::default(), reversed(), ChainOrder::default().moved(7, 0));
    assert_eq!(
        render(64, a, &[(4_800, b), (4_864, c)], |_| {}),
        render(64, a, &[(4_800, c)], |_| {})
    );
}

#[test]
fn reset_during_a_fade_applies_the_requested_order_at_once() {
    let (a, b) = (ChainOrder::default(), reversed());
    let after_reset = with_rig(|core, ca, cb| {
        let (mut left, mut right) = signal();
        core.params = params(a);
        run_block(core, ca, cb, &mut left[..64], &mut right[..64]);
        core.params = params(b);
        run_block(core, ca, cb, &mut left[64..128], &mut right[64..128]);
        core.reset();
        ca.reset();
        cb.reset();
        let (mut left, mut right) = signal();
        for (l, r) in left.chunks_mut(64).zip(right.chunks_mut(64)) {
            run_block(core, ca, cb, l, r);
        }
        left
    });
    assert_eq!(after_reset, render(64, b, &[], |_| {}));
}
