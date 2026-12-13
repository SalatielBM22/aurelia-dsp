// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation Hybrid Direct + NUPC Convolver (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Composes directly from `rtconv-simd` (`MPL-2.0`): a response up to `head_len` taps runs in a
//! time-domain [`rtconv_simd::DirectConvolver`]; a longer one in one
//! [`rtconv_simd::NonUniformConvolver`] whose first stage is `h[0..head_len]` in the time domain.
//!
//! Algorithmic latency is strictly `0` samples; zero heap allocations occur in `prepare` or `process`.

use crate::simd::flush_denormal;
use rtconv_simd::fft::{Backend as SimdBackend, FftEngine};
use rtconv_simd::nonuniform::{NonUniformConfig, NonUniformPlan, NonUniformStageConfig};
use rtconv_simd::{ConvError, DirectConfig, DirectConvolver, NonUniformConvolver};

/// Default time-domain head length in taps.
pub const DEFAULT_HEAD_LEN: usize = 64;

/// Builds a validated `rtconv_simd::NonUniformPlan` for an impulse response of length `ir_len`.
pub fn build_nupc_plan(ir_len: usize, head_len: usize, host_block_max: usize) -> Result<NonUniformPlan, ConvError> {
    if ir_len == 0 {
        return Err(ConvError::EmptyIr);
    }
    let head = ir_len.min(head_len.max(32));
    let mut stages = [NonUniformStageConfig {
        ir_offset: 0,
        ir_len: 0,
        block_size: 1,
    }; 8];
    let mut count = 0usize;

    stages[count] = NonUniformStageConfig {
        ir_offset: 0,
        ir_len: head,
        block_size: 1,
    };
    count += 1;

    let schedule: &[(usize, usize)] = if head >= 64 {
        &[
            (64, 4),
            (128, 4),
            (256, 4),
            (512, 4),
            (1024, 4),
            (2048, 4),
            (4096, usize::MAX),
        ]
    } else {
        &[
            (32, 4),
            (64, 4),
            (128, 4),
            (256, 4),
            (512, 4),
            (1024, 4),
            (4096, usize::MAX),
        ]
    };

    let mut cursor = head;
    for &(block_size, max_parts) in schedule {
        if cursor >= ir_len || count >= 8 {
            break;
        }
        let remaining = ir_len - cursor;
        let stage_len = if max_parts == usize::MAX || count == 7 {
            remaining
        } else {
            remaining.min(block_size.saturating_mul(max_parts))
        };
        stages[count] = NonUniformStageConfig {
            ir_offset: cursor,
            ir_len: stage_len,
            block_size,
        };
        count += 1;
        cursor += stage_len;
    }

    NonUniformPlan::validate(NonUniformConfig {
        max_ir_len: ir_len,
        host_block_max: host_block_max.max(1),
        stages: &stages[..count],
    })
}

/// Checked workspace size required for [`HybridNupcConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridNupcMemoryReq {
    pub total_f32: usize,
}

/// A response no longer than the head runs on its own; a longer one is one NUPC whose first stage
/// is the head in the time domain.
// Without `alloc` there is no box; the convolver lives in its owner's memory either way.
#[allow(clippy::large_enum_variant)]
enum Inner<'a, F: FftEngine> {
    Direct(DirectConvolver<'a>),
    Nupc(NonUniformConvolver<'a, F>),
}

/// Zero-allocation, zero-latency Hybrid Direct + NUPC Convolver (`f32`).
pub struct HybridNupcConvolver<'a, F: FftEngine> {
    inner: Inner<'a, F>,
    ir_len: usize,
}

impl<'a, F: FftEngine> HybridNupcConvolver<'a, F> {
    /// Computes exact workspace length required inside a single contiguous `&mut [f32]` slice.
    pub fn memory_requirements(
        ir_len: usize,
        head_len: usize,
        host_block_max: usize,
        fft: &F,
    ) -> Result<HybridNupcMemoryReq, ConvError> {
        if ir_len == 0 {
            return Err(ConvError::EmptyIr);
        }
        let total_f32 = if ir_len <= head_len.max(1) {
            DirectConvolver::memory_requirements(DirectConfig { max_ir_len: ir_len })?.total_f32
        } else {
            let plan = build_nupc_plan(ir_len, head_len, host_block_max)?;
            NonUniformConvolver::memory_requirements(&plan, fft)?.total_f32
        };
        Ok(HybridNupcMemoryReq { total_f32 })
    }

    /// Prepares the hybrid convolver inside a single caller-supplied `workspace` slice.
    pub fn prepare(
        ir: &[f32],
        head_len: usize,
        host_block_max: usize,
        workspace: &'a mut [f32],
        backend: SimdBackend,
        fft: F,
    ) -> Result<Self, ConvError> {
        let req = Self::memory_requirements(ir.len(), head_len, host_block_max, &fft)?;
        if workspace.len() < req.total_f32 {
            return Err(ConvError::WorkspaceTooSmall {
                required: req.total_f32,
                provided: workspace.len(),
            });
        }
        let workspace = &mut workspace[..req.total_f32];
        let inner = if ir.len() <= head_len.max(1) {
            let config = DirectConfig { max_ir_len: ir.len() };
            Inner::Direct(DirectConvolver::prepare(ir, config, workspace, backend)?)
        } else {
            let plan = build_nupc_plan(ir.len(), head_len, host_block_max)?;
            Inner::Nupc(NonUniformConvolver::prepare(ir, plan, workspace, backend, fft)?)
        };
        Ok(Self {
            inner,
            ir_len: ir.len(),
        })
    }

    /// Processes an audio block (`input.len() == output.len()`) with zero algorithmic latency.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        if input.len() != output.len() {
            return Err(ConvError::MismatchedBufferLength {
                expected: input.len(),
                actual: output.len(),
            });
        }
        // One NaN would circulate in the partitioned spectra for the whole length of the IR.
        let mut scratch = [0.0f32; 64];
        for (src, dst) in input.chunks(64).zip(output.chunks_mut(64)) {
            let clean = scratch.get_mut(..src.len()).unwrap_or(&mut []);
            for (c, &x) in clean.iter_mut().zip(src) {
                *c = flush_denormal(x);
            }
            match &mut self.inner {
                Inner::Direct(conv) => conv.process_block(clean, dst)?,
                Inner::Nupc(conv) => conv.process_block(clean, dst)?,
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        match &mut self.inner {
            Inner::Direct(conv) => conv.reset(),
            Inner::Nupc(conv) => conv.reset(),
        }
    }

    #[inline]
    pub const fn latency_samples(&self) -> usize {
        0
    }

    #[inline]
    pub const fn ir_len(&self) -> usize {
        self.ir_len
    }
}

/// A convolver as the chain runs it, whatever memory it borrows. A spare taken from another
/// response (the outgoing one of a replacement) lives in other memory than the pair of the block,
/// so the chain takes spares through this (see [`crate::SpareConvolvers`]).
pub trait ConvolverNode {
    /// [`HybridNupcConvolver::process_block`].
    fn process_block(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError>;

    /// [`HybridNupcConvolver::reset`].
    fn reset(&mut self);
}

impl<F: FftEngine> ConvolverNode for HybridNupcConvolver<'_, F> {
    fn process_block(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        HybridNupcConvolver::process_block(self, input, output)
    }

    fn reset(&mut self) {
        HybridNupcConvolver::reset(self);
    }
}
