// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! One outlined function per stage the audio thread runs, for `scripts/check_asm.py` to find in the
//! release disassembly (`aurelia_hotloop_*`) and audit with everything of `aurelia_core` they call:
//! no allocator call, no panic edge inside a loop, a bounded stack frame.
//!
//! ```text
//! cargo build --release -p aurelia-host --no-default-features --example asm_hotloops
//! llvm-objdump -d --demangle target/release/examples/asm_hotloops > target/hotloops.asm
//! python3 scripts/check_asm.py --arch aarch64 --check-hot-panics target/hotloops.asm
//! ```
//!
//! Running it processes one second of noise through each, so the functions are reachable.

#![forbid(unsafe_code)]

use std::hint::black_box;

use aurelia_core::{
    AnalogSaturator, AureliaCore, Bs2bCrossfeed, Bs2bPreset, Compressor3, CoreParams, DitherProfile, EqBand, EqMode,
    FdnReverb, HostSlots, ParametricEqBank, Stage, StageSet, StereoDither, StereoWidener, TransformMode,
    TruePeakLimiter, VirtualBass, compressor_workspace_len, core_workspace_len, fdn_workspace_len,
};
use aurelia_host::{TimeLessFftBackend, TimeLessNupcConvolver};
use rtconv_simd::fft::FftEngine;

const FS: f64 = 48_000.0;
const BLOCK: usize = 256;

#[inline(never)]
pub fn aurelia_hotloop_eq(eq: &mut ParametricEqBank, left: &mut [f32], right: &mut [f32]) {
    eq.process_in_place(left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_limiter(limiter: &mut TruePeakLimiter, left: &mut [f32], right: &mut [f32]) {
    limiter.process_in_place(left, right, 1.0);
}

#[inline(never)]
pub fn aurelia_hotloop_reverb(reverb: &mut FdnReverb<'_>, left: &mut [f32], right: &mut [f32]) {
    reverb.process_in_place(left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_compressor_lr4(
    compressor: &mut Compressor3<'_>,
    fft: &dyn FftEngine,
    left: &mut [f32],
    right: &mut [f32],
) {
    compressor.process_in_place_with_fft(fft, left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_compressor_wola(
    compressor: &mut Compressor3<'_>,
    fft: &dyn FftEngine,
    left: &mut [f32],
    right: &mut [f32],
) {
    compressor.process_in_place_with_fft(fft, left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_compressor_dual_res(
    compressor: &mut Compressor3<'_>,
    fft: &dyn FftEngine,
    left: &mut [f32],
    right: &mut [f32],
) {
    compressor.process_in_place_with_fft(fft, left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_saturator(saturator: &mut AnalogSaturator, left: &mut [f32], right: &mut [f32]) {
    saturator.process_in_place(left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_vbass(bass: &mut VirtualBass, left: &mut [f32], right: &mut [f32]) {
    bass.process_in_place(left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_crossfeed(crossfeed: &mut Bs2bCrossfeed, left: &mut [f32], right: &mut [f32]) {
    crossfeed.process_in_place(left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_widener(widener: &mut StereoWidener, left: &mut [f32], right: &mut [f32]) {
    widener.process_in_place(left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_dither(dither: &mut StereoDither, left: &mut [f32], right: &mut [f32]) {
    dither.process_in_place(left, right);
}

#[inline(never)]
pub fn aurelia_hotloop_convolver_timeless(conv: &mut TimeLessNupcConvolver, input: &[f32], output: &mut [f32]) {
    let _ = conv.process_block(input, output);
}

/// The whole chain once it runs steadily: every core stage on, no host slot.
#[inline(never)]
pub fn aurelia_hotloop_kernel(core: &mut AureliaCore<'_>, fft: &dyn FftEngine, left: &mut [f32], right: &mut [f32]) {
    let slots: HostSlots<'_> = HostSlots::with_fft(fft);
    core.process_with_spares(left, right, slots);
}

fn noise(seed: &mut u32, block: &mut [f32]) {
    for x in block {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *x = (*seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
    }
}

fn main() {
    let mut eq = ParametricEqBank::new();
    let band = EqBand {
        enabled: true,
        mode: EqMode::Peak,
        gain_db: 4.0,
        ..EqBand::default()
    };
    eq.configure_bands(FS, &[band; 8]);
    let mut limiter = TruePeakLimiter::new(FS);
    let mut reverb_memory = vec![0.0; fdn_workspace_len(FS)];
    let mut reverb = FdnReverb::prepare(FS, &mut reverb_memory).expect("reverb");

    let mut lr4_memory = vec![0.0; compressor_workspace_len(FS)];
    let mut comp_lr4 = Compressor3::prepare(FS, &mut lr4_memory).expect("compressor lr4");
    comp_lr4.set_transform(TransformMode::TimeLr4);

    let mut wola_memory = vec![0.0; compressor_workspace_len(FS)];
    let mut comp_wola = Compressor3::prepare(FS, &mut wola_memory).expect("compressor wola");
    comp_wola.set_transform(TransformMode::SpectralTightWola);

    let mut dual_memory = vec![0.0; compressor_workspace_len(FS)];
    let mut comp_dual = Compressor3::prepare(FS, &mut dual_memory).expect("compressor dual");
    comp_dual.set_transform(TransformMode::SpectralDualRes);

    let fft = TimeLessFftBackend::for_sizes(Compressor3::spectral_fft_sizes(FS));
    let mut saturator = AnalogSaturator::new(FS);
    saturator.set_params(6.0, 0.4);
    let mut bass = VirtualBass::new(FS);
    let mut crossfeed = Bs2bCrossfeed::new(FS, Bs2bPreset::Default);
    let mut widener = StereoWidener::new(FS);
    let mut dither = StereoDither::new(16, DitherProfile::Gesemann48);
    let ir: Vec<f32> = (0..4096)
        .map(|i| {
            if i == 0 {
                0.8
            } else {
                0.01 * (-(i as f32) / 500.0).exp()
            }
        })
        .collect();
    let mut conv_timeless = TimeLessNupcConvolver::new(&ir).expect("timeless convolver");
    let mut conv_out = [0.0f32; BLOCK];
    let mut core_memory = vec![0.0; core_workspace_len(FS)];
    let mut core = AureliaCore::prepare(FS, &mut core_memory).expect("core");
    let core_stages = Stage::ALL
        .into_iter()
        .filter(|&s| core.module(s).is_some())
        .collect::<Vec<_>>();
    core.params = CoreParams {
        stages: StageSet::of(&core_stages),
        dither_enabled: true,
        ..CoreParams::default()
    };

    let (mut left, mut right) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
    let mut seed = 1;
    let mut energy = 0.0f32;
    for _ in 0..FS as usize / BLOCK {
        noise(&mut seed, &mut left);
        noise(&mut seed, &mut right);
        let (l, r) = (black_box(&mut left[..]), black_box(&mut right[..]));
        aurelia_hotloop_eq(black_box(&mut eq), l, r);
        aurelia_hotloop_saturator(black_box(&mut saturator), l, r);
        aurelia_hotloop_vbass(black_box(&mut bass), l, r);
        aurelia_hotloop_crossfeed(black_box(&mut crossfeed), l, r);
        aurelia_hotloop_widener(black_box(&mut widener), l, r);
        aurelia_hotloop_reverb(black_box(&mut reverb), l, r);
        aurelia_hotloop_compressor_lr4(black_box(&mut comp_lr4), black_box(&fft), l, r);
        aurelia_hotloop_compressor_wola(black_box(&mut comp_wola), black_box(&fft), l, r);
        aurelia_hotloop_compressor_dual_res(black_box(&mut comp_dual), black_box(&fft), l, r);
        aurelia_hotloop_limiter(black_box(&mut limiter), l, r);
        aurelia_hotloop_dither(black_box(&mut dither), l, r);
        aurelia_hotloop_convolver_timeless(black_box(&mut conv_timeless), l, black_box(&mut conv_out[..]));
        aurelia_hotloop_kernel(black_box(&mut core), black_box(&fft), l, r);
        energy += l
            .iter()
            .chain(r.iter())
            .chain(conv_out.iter())
            .map(|x| x * x)
            .sum::<f32>();
    }
    println!(
        "asm_hotloops: one second through every stage, energy {}",
        black_box(energy)
    );
}
