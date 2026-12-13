// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Real-time contract of the assembled chain: no heap traffic on the audio thread.
//! The only `unsafe` here is the counting allocator, which forwards to the system one.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
#[cfg(feature = "faust")]
use std::time::Instant;

#[cfg(feature = "faust")]
use aurelia_core::{AureliaCore, DitherProfile, HybridNupcConvolver, core_workspace_len};
use aurelia_core::{CoreParams, EqBand, ParametricEqBank, Stage, StageSet};
#[cfg(feature = "faust")]
use aurelia_host::{AtomicCoreParams, FaustBackend, FaustLiveNode, TimeLessFftBackend};
use aurelia_host::{Command, Engine, StereoIr};
#[cfg(feature = "faust")]
use rtconv_simd::fft::Backend as SimdBackend;

thread_local! {
    static HEAP_CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        HEAP_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HEAP_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[cfg(feature = "faust")]
#[test]
fn full_chain_never_touches_the_heap_while_processing() {
    const FS: f64 = 48_000.0;
    const BLOCK: usize = 256;
    let ir: Vec<f32> = (0..16_384)
        .map(|i| {
            if i == 0 {
                0.8
            } else {
                0.01 * (-(i as f32) / 2000.0).exp() * (i as f32).sin()
            }
        })
        .collect();
    for backend in [FaustBackend::Interp, FaustBackend::Cranelift] {
        let name = format!("{backend:?}");
        let (fft_l, fft_r) = (TimeLessFftBackend::new(), TimeLessFftBackend::new());
        let req = HybridNupcConvolver::memory_requirements(ir.len(), 64, BLOCK, &fft_l).unwrap();
        let (mut wa, mut wb) = (vec![0.0; req.total_f32], vec![0.0; req.total_f32]);
        let simd = SimdBackend::detect_or_baseline();
        let mut ca = HybridNupcConvolver::prepare(&ir, 64, BLOCK, &mut wa, simd, fft_l).unwrap();
        let mut cb = HybridNupcConvolver::prepare(&ir, 64, BLOCK, &mut wb, simd, fft_r).unwrap();
        let mut node =
            FaustLiveNode::from_source("lp", "lp = *(0.2) : + ~ *(0.8); process = lp, lp;", FS, BLOCK, backend)
                .unwrap_or_else(|e| panic!("{e:?}"));
        let mut ws = vec![0.0; core_workspace_len(FS)];
        let mut core = AureliaCore::prepare(FS, &mut ws).unwrap();
        let published = AtomicCoreParams::new(CoreParams {
            stages: StageSet::of(&Stage::ALL),
            leveler_enabled: true,
            limiter_enabled: true,
            dither_enabled: true,
            post_gain_lin: 1.2,
            ..CoreParams::default()
        });
        let spectral_fft = TimeLessFftBackend::for_sizes(aurelia_core::Compressor3::spectral_fft_sizes(FS));
        let (mut l, mut r) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        let (mut tl, mut tr) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        let mut run = |blocks: usize| {
            let mut slowest = 0.0f64;
            for b in 0..blocks {
                for (i, (x, y)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
                    *x = 0.4 * ((b * BLOCK + i) as f32 * 0.13).sin();
                    *y = -*x;
                }
                let start = Instant::now();
                if b % 40 == 39 {
                    // The UI drags a module and toggles two others while audio runs.
                    let mut p = published.load();
                    p.order = p.order.moved(0, 6);
                    for stage in [Stage::Convolver, Stage::Live] {
                        p.stages.set(stage, !p.stages.contains(stage));
                    }
                    published.store(p);
                }
                core.params = published.load();
                core.process_f32_planar(
                    &mut l,
                    &mut r,
                    Some((&mut ca, &mut cb, &mut tl, &mut tr)),
                    Some(&mut node),
                    &spectral_fft,
                );
                slowest = slowest.max(start.elapsed().as_secs_f64());
            }
            slowest
        };
        // Unoptimized builds are ~70x slower and only the heap count means anything there.
        let (blocks, profile) = if cfg!(debug_assertions) {
            (300, "debug")
        } else {
            (2000, "release")
        };
        run(100);
        let before = HEAP_CALLS.with(Cell::get);
        let slowest = run(blocks);
        let calls = HEAP_CALLS.with(Cell::get) - before;
        println!(
            "full chain, Faust {name}: {calls} heap calls in {blocks} blocks, slowest block ({profile}) {:.2} ms of a {:.2} ms deadline",
            slowest * 1e3,
            BLOCK as f64 / FS * 1e3
        );
        assert_eq!(calls, 0);
    }
}

/// Every kind of change, including new impulse responses and Faust programs, reaches the engine
/// without the audio side touching the heap.
#[cfg(feature = "faust")]
#[test]
fn the_engine_takes_every_command_without_touching_the_heap() {
    const FS: f64 = 48_000.0;
    const BLOCK: usize = 256;
    for backend in [FaustBackend::Interp, FaustBackend::Cranelift] {
        let name = format!("{backend:?}");
        let program = |gain: f32| {
            let source = format!("g = hslider(\"gain\", {gain}, 0, 1, 0.01); process = *(g), *(g);");
            let node = FaustLiveNode::from_source("g", &source, FS, BLOCK, backend).unwrap_or_else(|e| panic!("{e:?}"));
            Command::LiveNode(Some(Box::new(node)))
        };
        let response = |len: usize| {
            let ir: Vec<f32> = (0..len).map(|i| 0.5 * (-(i as f32) / 300.0).exp()).collect();
            Command::ImpulseResponse(Some(Box::new(StereoIr::new(&ir, &ir).unwrap())))
        };
        let param = |stage: Stage, name: &str, value: f32| Command::Param {
            stage,
            index: stage.param_index(name).unwrap(),
            value,
        };
        let params = CoreParams {
            stages: StageSet::of(&Stage::ALL),
            leveler_enabled: true,
            dither_enabled: true,
            ..CoreParams::default()
        };
        let mut bank = ParametricEqBank::new();
        bank.configure_bands(
            FS,
            &[EqBand {
                enabled: true,
                gain_db: 4.0,
                ..EqBand::default()
            }],
        );
        let (mut engine, mut ctl) = Engine::new(FS);
        let mut changes = vec![
            vec![Command::Params(params), program(0.5), response(2_000)],
            vec![Command::Eq(Box::new(bank)), param(Stage::Saturator, "drive", 3.0)],
            vec![
                param(Stage::Crossfeed, "cutoff", 650.0),
                param(Stage::Widener, "width", 1.2),
            ],
            vec![param(Stage::Reverb, "wet", 0.2), Command::ResetLoudness],
            vec![param(Stage::VirtualBass, "harmonics", -3.0)],
            vec![
                param(Stage::Compressor, "high threshold", -30.0),
                param(Stage::Compressor, "attack", 5.0),
            ],
            vec![
                param(Stage::Compressor, "transform", 3.0),
                param(Stage::Compressor, "granularity", 1.0),
                param(Stage::Compressor, "time constant", 0.0),
            ],
            vec![
                param(Stage::Compressor, "low crossover", 300.0),
                param(Stage::Compressor, "high crossover", 6_000.0),
            ],
            vec![
                Command::Leveler {
                    target_lufs: -18.0,
                    max_boost_db: 6.0,
                },
                Command::Limiter {
                    ceiling_db: -2.0,
                    release_ms: 60.0,
                    lookahead_ms: 3.0,
                },
                Command::Dither {
                    bits: 16,
                    profile: DitherProfile::Gesemann48,
                },
            ],
            vec![response(40_000)],
            vec![program(0.9)],
            vec![Command::LiveParam {
                name: "gain".into(),
                value: 0.25,
            }],
            vec![Command::LiveParamByIndex { index: 0, value: 0.5 }],
            vec![response(500), response(600), program(0.1), program(0.2)],
            vec![Command::ImpulseResponse(None), Command::LiveNode(None)],
            vec![Command::Params(CoreParams {
                order: params.order.moved(0, 7),
                ..params
            })],
        ]
        .into_iter();
        let (mut l, mut r) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        let mut calls = 0;
        for block in 0..700 {
            if block % 40 == 0
                && let Some(batch) = changes.next()
            {
                for command in batch {
                    assert!(ctl.send(command).is_ok());
                }
            }
            for (i, (x, y)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
                *x = 0.3 * ((block * BLOCK + i) as f32 * 0.07).sin();
                *y = *x;
            }
            let before = HEAP_CALLS.with(Cell::get);
            engine.process(&mut l, &mut r);
            calls += HEAP_CALLS.with(Cell::get) - before;
            assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        }
        assert!(changes.next().is_none());
        println!("engine, Faust {name}: {calls} heap calls in 700 blocks of commands");
        assert_eq!(calls, 0);
    }
}

/// The same under real contention: the audio thread runs blocks without pause while the control
/// thread builds responses and programs, sends bursts of every kind of change and frees what comes
/// back. Only the audio thread's heap calls are counted. Without the `faust` feature it runs with
/// no Faust programs.
#[test]
fn the_audio_thread_never_touches_the_heap_while_the_control_thread_works() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    const FS: f64 = 48_000.0;
    const BLOCK: usize = 256;
    let (mut engine, mut ctl) = Engine::new(FS);
    let stop = Arc::new(AtomicBool::new(false));
    let audio = std::thread::spawn({
        let stop = Arc::clone(&stop);
        move || {
            let (mut l, mut r) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
            let (mut calls, mut blocks) = (0usize, 0usize);
            while !stop.load(Ordering::Acquire) {
                for (i, (x, y)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
                    *x = 0.3 * ((blocks * BLOCK + i) as f32 * 0.07).sin();
                    *y = -*x;
                }
                let before = HEAP_CALLS.with(Cell::get);
                engine.process(&mut l, &mut r);
                calls += HEAP_CALLS.with(Cell::get) - before;
                assert!(l.iter().chain(&r).all(|v| v.is_finite()));
                blocks += 1;
            }
            (calls, blocks, engine)
        }
    });

    #[cfg(feature = "faust")]
    let program = |gain: f32| {
        let source = format!("g = hslider(\"gain\", {gain}, 0, 1, 0.01); process = *(g), *(g);");
        let node = FaustLiveNode::from_source("g", &source, FS, BLOCK, FaustBackend::Interp)
            .unwrap_or_else(|e| panic!("{e:?}"));
        Command::LiveNode(Some(Box::new(node)))
    };
    let response = |len: usize| {
        let ir: Vec<f32> = (0..len).map(|i| 0.5 * (-(i as f32) / 300.0).exp()).collect();
        Command::ImpulseResponse(Some(Box::new(StereoIr::new(&ir, &ir).unwrap())))
    };
    let params = CoreParams {
        stages: StageSet::of(&Stage::ALL),
        ..CoreParams::default()
    };
    let transform = Stage::Compressor.param_index("transform").unwrap();
    let granularity = Stage::Compressor.param_index("granularity").unwrap();
    let mut send = |mut command: Command| loop {
        match ctl.send(command) {
            Ok(()) => return,
            Err(back) => {
                command = back;
                std::thread::yield_now();
            }
        }
    };
    for round in 0..12 {
        let mut bank = ParametricEqBank::new();
        bank.configure_bands(
            FS,
            &[EqBand {
                enabled: true,
                gain_db: round as f64 - 6.0,
                ..EqBand::default()
            }],
        );
        let order = params.order.moved(round % 9, (round * 4) % 9);
        send(Command::Params(CoreParams { order, ..params }));
        send(Command::Eq(Box::new(bank)));
        send(Command::Param {
            stage: Stage::Compressor,
            index: transform,
            value: (round % 4) as f32,
        });
        send(Command::Param {
            stage: Stage::Compressor,
            index: granularity,
            value: ((round / 2) % 4) as f32,
        });
        send(response(500 + 1_500 * round));
        #[cfg(feature = "faust")]
        send(program(0.08 * round as f32));
        send(Command::LiveParam {
            name: "gain".into(),
            value: 0.5,
        });
        send(Command::LiveParamByIndex { index: 0, value: 0.25 });
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    send(Command::ImpulseResponse(None));
    send(Command::LiveNode(None));
    std::thread::sleep(std::time::Duration::from_millis(50));
    stop.store(true, Ordering::Release);
    let (calls, blocks, engine) = audio.join().unwrap();
    drop(engine);
    ctl.collect();
    println!("engine on its own thread: {calls} heap calls in {blocks} blocks under concurrent commands");
    assert!(blocks > 0);
    assert_eq!(calls, 0);
}
