// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Block sizing: cost of each stage and of the full native chain per host block size.
//!
//! ```bash
//! cargo run --release -p aurelia-host --example block_sizing
//! ```
//! Pin to one core to compare cores, e.g. prefix with `taskset -c 7`.

#![forbid(unsafe_code)]

use std::time::Instant;

use aurelia_core::{
    AureliaCore, Compressor3, CoreParams, DEFAULT_HEAD_LEN, EqBand, HostSlots, HybridNupcConvolver, Stage, StageSet,
    TransformMode, compressor_workspace_len, core_workspace_len, fdn_workspace_len,
};
use aurelia_host::TimeLessFftBackend;
use rtconv_simd::fft::Backend as SimdBackend;

const FS: f64 = 48_000.0;
const SECONDS: usize = 8;
const BLOCKS: [usize; 11] = [32, 64, 96, 128, 192, 240, 256, 480, 512, 1024, 2048];

/// Returns the mean load in % of one core, then the 99.9th percentile and the worst block
/// in % of the block deadline.
fn run(params: CoreParams, mode: TransformMode, ir_len: usize, block: usize) -> (f64, f64, f64) {
    let ir: Vec<f32> = (0..ir_len)
        .map(|i| {
            let decay = (-(i as f32) * 6.0 / ir_len as f32).exp();
            if i == 0 { 0.8 } else { 0.01 * decay * (i as f32).sin() }
        })
        .collect();
    let (fft_l, fft_r) = (TimeLessFftBackend::new(), TimeLessFftBackend::new());
    let req =
        HybridNupcConvolver::memory_requirements(ir.len(), DEFAULT_HEAD_LEN, block, &fft_l).expect("convolver size");
    let (mut wa, mut wb) = (vec![0.0; req.total_f32], vec![0.0; req.total_f32]);
    let simd = SimdBackend::detect_or_baseline();
    let mut ca =
        HybridNupcConvolver::prepare(&ir, DEFAULT_HEAD_LEN, block, &mut wa, simd, fft_l).expect("left convolver");
    let mut cb =
        HybridNupcConvolver::prepare(&ir, DEFAULT_HEAD_LEN, block, &mut wb, simd, fft_r).expect("right convolver");

    // The engine's transform for the compressor's spectral modes.
    let spectral = TimeLessFftBackend::for_sizes(Compressor3::spectral_fft_sizes(FS));
    let mut ws = vec![0.0; core_workspace_len(FS)];
    let mut core = AureliaCore::prepare(FS, &mut ws).expect("core");
    let bands: Vec<EqBand> = (0..10)
        .map(|i| EqBand {
            enabled: true,
            freq_hz: 31.25 * f64::from(1u32 << i),
            q: 1.4,
            gain_db: if i % 2 == 0 { 3.0 } else { -3.0 },
            ..EqBand::default()
        })
        .collect();
    core.eq.configure_bands(FS, &bands);
    core.analog.set_params(6.0, 0.5);
    core.widener.configure(FS, 1.3, 120.0);
    core.reverb.set_params(1.8, 6000.0, 0.25);
    core.compressor.set_transform(mode);
    core.params = params;

    let (mut l, mut r) = (vec![0.0f32; block], vec![0.0f32; block]);
    let (mut tl, mut tr) = (vec![0.0f32; block], vec![0.0f32; block]);
    let warmup = FS as usize / block;
    let measured = FS as usize * SECONDS / block;
    let mut times = Vec::with_capacity(measured);
    let mut seed = 1u32;
    for b in 0..warmup + measured {
        for x in l.iter_mut().chain(r.iter_mut()) {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *x = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
        }
        let start = Instant::now();
        let slots: HostSlots<'_> = HostSlots {
            convolver: Some((&mut ca, &mut cb, &mut tl, &mut tr)),
            ..HostSlots::with_fft(&spectral)
        };
        core.process_with_spares(&mut l, &mut r, slots);
        if b >= warmup {
            times.push(start.elapsed().as_secs_f64());
        }
    }
    let deadline = block as f64 / FS;
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    times.sort_by(f64::total_cmp);
    let p999 = times[(times.len() - 1) * 999 / 1000];
    let worst = times[times.len() - 1];
    (
        100.0 * mean / deadline,
        100.0 * p999 / deadline,
        100.0 * worst / deadline,
    )
}

fn main() {
    let off = CoreParams {
        limiter_enabled: false,
        ..CoreParams::default()
    };
    let full = CoreParams {
        stages: StageSet::of(&Stage::ALL),
        leveler_enabled: true,
        limiter_enabled: true,
        dither_enabled: true,
        post_gain_lin: 1.5,
        ..CoreParams::default()
    };

    for ir_len in [4096, 65_536] {
        println!("\nFull native chain, {ir_len}-tap stereo convolver, 48 kHz, {SECONDS} s per row");
        println!("frames |    ms | mean load % | p99.9 % of deadline | worst %");
        for block in BLOCKS {
            let (mean, p999, worst) = run(full, TransformMode::TimeLr4, ir_len, block);
            println!(
                "{block:6} | {:5.2} | {mean:11.1} | {p999:19.1} | {worst:7.1}",
                block as f64 / FS * 1e3
            );
        }
    }

    println!("\nMemory");
    let fft = TimeLessFftBackend::new();
    for ir_len in [4096, 65_536] {
        let req =
            HybridNupcConvolver::memory_requirements(ir_len, DEFAULT_HEAD_LEN, 2048, &fft).expect("convolver size");
        println!(
            "convolver {ir_len:6} taps: {:6} KiB per channel",
            req.total_f32 * 4 / 1024
        );
    }
    println!("reverb workspace      : {:6} KiB", fdn_workspace_len(FS) * 4 / 1024);
    println!(
        "compressor workspace  : {:6} KiB",
        compressor_workspace_len(FS) * 4 / 1024
    );
    // Reverb and compressor twice, and the delay lines of the chain.
    println!("core workspace, all   : {:6} KiB", core_workspace_len(FS) * 4 / 1024);
    println!(
        "core state            : {:6.1} KiB",
        size_of::<AureliaCore>() as f64 / 1024.0
    );

    println!("\nOne stage at a time, 192 frames, mean load % of one core");
    let stages: [(&str, CoreParams, usize); 13] = [
        ("empty chain", off, 64),
        (
            "saturator",
            CoreParams {
                stages: StageSet::of(&[Stage::Saturator]),
                ..off
            },
            64,
        ),
        (
            "EQ, 10 bands",
            CoreParams {
                stages: StageSet::of(&[Stage::Eq]),
                ..off
            },
            64,
        ),
        (
            "convolver 4096",
            CoreParams {
                stages: StageSet::of(&[Stage::Convolver]),
                ..off
            },
            4096,
        ),
        (
            "convolver 65536",
            CoreParams {
                stages: StageSet::of(&[Stage::Convolver]),
                ..off
            },
            65_536,
        ),
        (
            "virtual bass",
            CoreParams {
                stages: StageSet::of(&[Stage::VirtualBass]),
                ..off
            },
            64,
        ),
        (
            "crossfeed",
            CoreParams {
                stages: StageSet::of(&[Stage::Crossfeed]),
                ..off
            },
            64,
        ),
        (
            "widener",
            CoreParams {
                stages: StageSet::of(&[Stage::Widener]),
                ..off
            },
            64,
        ),
        (
            "reverb",
            CoreParams {
                stages: StageSet::of(&[Stage::Reverb]),
                ..off
            },
            64,
        ),
        (
            "compressor",
            CoreParams {
                stages: StageSet::of(&[Stage::Compressor]),
                ..off
            },
            64,
        ),
        (
            "leveler",
            CoreParams {
                leveler_enabled: true,
                ..off
            },
            64,
        ),
        (
            "true-peak limiter",
            CoreParams {
                limiter_enabled: true,
                post_gain_lin: 1.5,
                ..off
            },
            64,
        ),
        (
            "dither",
            CoreParams {
                dither_enabled: true,
                ..off
            },
            64,
        ),
    ];
    for (name, params, ir_len) in stages {
        let (mean, _, _) = run(params, TransformMode::TimeLr4, ir_len, 192);
        println!("{name:18} {mean:6.2}");
    }

    println!("\nCompressor modes, alone (default granularity 2048 at 48 kHz)");
    println!("mode               | frames | mean load % | p99.9 % of deadline");
    let compressor = CoreParams {
        stages: StageSet::of(&[Stage::Compressor]),
        ..off
    };
    for (label, mode) in [
        ("TimeLr4 (LR4+AP2)", TransformMode::TimeLr4),
        ("SpectralTightWola", TransformMode::SpectralTightWola),
        ("SpectralPseudoMr", TransformMode::SpectralPseudoMr),
        ("SpectralDualRes", TransformMode::SpectralDualRes),
    ] {
        for block in [64, 192, 256] {
            let (mean, p999, _) = run(compressor, mode, 64, block);
            println!("{label:18} | {block:6} | {mean:11.2} | {p999:19.2}");
        }
    }
}
