// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native `timeless-fft` unordered non-uniform partitioned convolver (`#![forbid(unsafe_code)]`).
//!
//! Combines a 64-tap `fearless_simd` direct FIR head (strictly 0-sample latency) with up to 7
//! Wefers-scheduled FDL stages executing directly in `timeless-fft`'s opaque unordered spectral
//! domain (`try_forward_unordered`, `try_zconvolve_accumulate` with exact dyadic `2.0 / N`
//! scaling, and `try_backward_unordered`).
//!
//! Immutable pre-transformed IR spectra live in [`PreparedIr`] and are shared via `Arc<PreparedIr>`
//! between primary and spare convolver instances inside [`crate::StereoIr`]. All mutable state is
//! owned inside [`TimeLessNupcConvolver`] with zero locks, zero `RefCell`, zero `unsafe`, and zero
//! heap allocations during [`ConvolverNode::process_block`] or [`ConvolverNode::reset`].

pub mod plan;
mod stage;

use std::sync::Arc;

use aurelia_core::{ConvolverNode, DENORMAL_GUARD, detect_level};
use fearless_simd::{Level, Simd, SimdBase, dispatch, f32x4};
use rtconv_simd::ConvError;

use plan::{HEAD_LEN, NupcPlan};
use stage::{PreparedStage, StageRuntime};

/// Immutable, shareable impulse response prepared for [`TimeLessNupcConvolver`].
///
/// Build off the audio thread with [`PreparedIr::new`]; share cheaply via `Arc::clone` between
/// primary and spare convolvers of the same channel.
pub struct PreparedIr {
    plan: NupcPlan,
    /// First `head_len <= 64` taps padded with zeros to `head_padded` (multiple of 4).
    head: [f32; HEAD_LEN],
    head_padded: usize,
    stages: Vec<PreparedStage>,
}

impl PreparedIr {
    /// Validates `ir` (rejecting empty or non-finite responses) and pre-transforms all FDL
    /// partitions once into `timeless-fft`'s unordered layout. Allocates; call off the audio thread.
    pub fn new(ir: &[f32]) -> Result<Arc<Self>, ConvError> {
        if ir.is_empty() {
            return Err(ConvError::EmptyIr);
        }
        if let Some(index) = ir.iter().position(|c| !c.is_finite()) {
            return Err(ConvError::NonFiniteCoefficient { index });
        }
        let plan = NupcPlan::build(ir.len())?;
        let mut head = [0.0f32; HEAD_LEN];
        head[..plan.head_len].copy_from_slice(&ir[..plan.head_len]);
        let head_padded = plan.head_len.next_multiple_of(4).min(HEAD_LEN);

        let mut stages = Vec::with_capacity(plan.stages.len());
        for &spec in &plan.stages {
            let slice = &ir[spec.ir_offset..spec.ir_offset + spec.ir_len];
            stages.push(PreparedStage::new(spec, slice)?);
        }

        Ok(Arc::new(Self {
            plan,
            head,
            head_padded,
            stages,
        }))
    }

    #[inline]
    pub fn ir_len(&self) -> usize {
        self.plan.ir_len
    }

    #[inline]
    pub fn plan(&self) -> &NupcPlan {
        &self.plan
    }

    /// Approximate heap memory occupied by the shared immutable spectra, in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.stages.iter().map(PreparedStage::memory_bytes).sum()
    }
}

/// 64-tap direct FIR using a double circular delay line (`2 * HEAD_LEN = 128` floats) so every
/// sample's dot product reads one contiguous slice with zero wrap-around branches.
struct HeadFir {
    delay: [f32; 2 * HEAD_LEN],
    write_pos: usize,
}

impl HeadFir {
    const fn new() -> Self {
        Self {
            delay: [0.0; 2 * HEAD_LEN],
            write_pos: 0,
        }
    }

    fn reset(&mut self) {
        self.delay.fill(0.0);
        self.write_pos = 0;
    }

    #[inline]
    fn process_one(&mut self, level: Level, head: &[f32; HEAD_LEN], head_padded: usize, x: f32) -> f32 {
        self.write_pos = if self.write_pos == 0 {
            HEAD_LEN - 1
        } else {
            self.write_pos - 1
        };
        let pos = self.write_pos;
        if let Some(slot) = self.delay.get_mut(pos) {
            *slot = x;
        }
        if let Some(slot) = self.delay.get_mut(pos + HEAD_LEN) {
            *slot = x;
        }
        let taps = head.get(..head_padded).unwrap_or(&[]);
        let hist = self.delay.get(pos..pos + head_padded).unwrap_or(&[]);
        simd_dot_f32x4(level, taps, hist)
    }
}

/// Zero-latency, zero-alloc real-time convolver backed natively by `timeless-fft` unordered RFFT.
pub struct TimeLessNupcConvolver {
    prepared: Arc<PreparedIr>,
    level: Level,
    head_fir: HeadFir,
    input_ring: Vec<f32>,
    ring_mask: usize,
    ring_write: usize,
    stages: Vec<StageRuntime>,
    tick: u64,
    sub_pos: usize,
    tick_in: [f32; HEAD_LEN],
    tick_out: [f32; HEAD_LEN],
}

// Compile-time check: safe to construct on a worker thread and move to the audio thread.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<TimeLessNupcConvolver>();
};

impl TimeLessNupcConvolver {
    /// Creates an owned real-time convolver sharing immutable spectra from `prepared`.
    /// Allocates runtime buffers and `Rfft` plans; call off the audio thread.
    pub fn from_prepared(prepared: Arc<PreparedIr>) -> Result<Self, ConvError> {
        let mut stages = Vec::with_capacity(prepared.stages.len());
        for ps in &prepared.stages {
            stages.push(StageRuntime::new(ps.spec)?);
        }
        let ring_len = prepared.plan.input_ring_len;
        Ok(Self {
            prepared,
            level: detect_level(),
            head_fir: HeadFir::new(),
            input_ring: vec![0.0f32; ring_len],
            ring_mask: ring_len - 1,
            ring_write: 0,
            stages,
            tick: 0,
            sub_pos: 0,
            tick_in: [0.0; HEAD_LEN],
            tick_out: [0.0; HEAD_LEN],
        })
    }

    /// Convenience constructor that prepares `ir` and builds a single convolver instance.
    pub fn new(ir: &[f32]) -> Result<Self, ConvError> {
        Self::from_prepared(PreparedIr::new(ir)?)
    }

    #[inline]
    pub fn ir_len(&self) -> usize {
        self.prepared.ir_len()
    }

    #[inline]
    pub const fn latency_samples(&self) -> usize {
        0
    }

    /// Approximate per-instance mutable runtime heap memory, in bytes (excluding shared `PreparedIr`).
    pub fn runtime_memory_bytes(&self) -> usize {
        let stage_bytes: usize = self.stages.iter().map(StageRuntime::memory_bytes).sum();
        self.input_ring.len() * size_of::<f32>() + stage_bytes
    }

    /// Processes an audio block of any length (`input.len() == output.len()`) at zero latency,
    /// zero heap allocations, and bit-exact invariance across arbitrary block sizes.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        if input.len() != output.len() {
            return Err(ConvError::MismatchedBufferLength {
                expected: input.len(),
                actual: output.len(),
            });
        }
        let level = self.level;
        let head_padded = self.prepared.head_padded;
        let has_fdl = !self.stages.is_empty();

        for (&raw, dst) in input.iter().zip(output.iter_mut()) {
            let x = if !raw.is_finite() || raw.abs() < DENORMAL_GUARD {
                0.0
            } else {
                raw
            };
            let y_head = self.head_fir.process_one(level, &self.prepared.head, head_padded, x);
            if !has_fdl {
                *dst = y_head;
                continue;
            }
            let fdl_sample = self.tick_out.get(self.sub_pos).copied().unwrap_or(0.0);
            *dst = y_head + fdl_sample;
            if let Some(slot) = self.tick_in.get_mut(self.sub_pos) {
                *slot = x;
            }
            self.sub_pos += 1;
            if self.sub_pos >= HEAD_LEN {
                self.sub_pos = 0;
                self.finish_tick();
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.head_fir.reset();
        self.input_ring.fill(0.0);
        self.ring_write = 0;
        for st in &mut self.stages {
            st.reset();
        }
        self.tick = 0;
        self.sub_pos = 0;
        self.tick_in.fill(0.0);
        self.tick_out.fill(0.0);
    }

    fn finish_tick(&mut self) {
        // Push the completed 64-sample scrubbed tick into the shared power-of-two input ring.
        // Because `ring_len` is a power of two >= 128 and `ring_write` advances by 64, each tick
        // lands contiguously inside `input_ring[ring_write..ring_write + 64]`.
        let w = self.ring_write;
        if let Some(dst) = self.input_ring.get_mut(w..w + HEAD_LEN) {
            dst.copy_from_slice(&self.tick_in);
        }
        self.ring_write = (w + HEAD_LEN) & self.ring_mask;

        // Run one tick of scheduled FDL computation for every active stage.
        let tick = self.tick;
        let ring_mask = self.ring_mask;
        let ring_write = self.ring_write;
        for (rt, prep) in self.stages.iter_mut().zip(self.prepared.stages.iter()) {
            rt.step_tick(prep, tick, &self.input_ring, ring_mask, ring_write);
        }

        // Advance tick and pre-sum the FDL output slice due for the upcoming 64 samples.
        self.tick = tick.wrapping_add(1);
        self.tick_out.fill(0.0);
        let next_tick = self.tick;
        for (rt, prep) in self.stages.iter().zip(self.prepared.stages.iter()) {
            rt.add_due_output(prep, next_tick, &mut self.tick_out);
        }
    }
}

impl ConvolverNode for TimeLessNupcConvolver {
    fn process_block(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        TimeLessNupcConvolver::process_block(self, input, output)
    }

    fn reset(&mut self) {
        TimeLessNupcConvolver::reset(self);
    }
}

#[inline]
fn simd_dot_f32x4(level: Level, a: &[f32], b: &[f32]) -> f32 {
    dispatch!(level, simd => dot_impl(simd, a, b))
}

#[inline(always)]
fn dot_impl<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac8, rem8) = a[..n].as_chunks::<8>();
    let (bc8, brem8) = b[..n].as_chunks::<8>();
    let mut acc0 = <f32x4<S> as SimdBase<S>>::splat(simd, 0.0);
    let mut acc1 = <f32x4<S> as SimdBase<S>>::splat(simd, 0.0);
    for (va, vb) in ac8.iter().zip(bc8.iter()) {
        acc0 += f32x4::from_slice(simd, &va[..4]) * f32x4::from_slice(simd, &vb[..4]);
        acc1 += f32x4::from_slice(simd, &va[4..]) * f32x4::from_slice(simd, &vb[4..]);
    }
    let (ac4, ar) = rem8.as_chunks::<4>();
    let (bc4, br) = brem8.as_chunks::<4>();
    for (va, vb) in ac4.iter().zip(bc4.iter()) {
        acc0 += f32x4::from_slice(simd, va) * f32x4::from_slice(simd, vb);
    }
    let mut lanes = [0.0f32; 4];
    (acc0 + acc1).store_slice(&mut lanes);
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += x * y;
    }
    sum
}
