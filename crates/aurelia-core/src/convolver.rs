// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation Hybrid Direct + NUPC Convolver (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Composes directly from `rtconv-simd` (`MPL-2.0`):
//! 1. A time-domain [`rtconv_simd::DirectConvolver`] covering the IR head `h[0..head_len]`.
//! 2. A frequency-domain [`rtconv_simd::NonUniformConvolver`] covering the IR tail `h[head_len..]`.
//!
//! Algorithmic latency is strictly `0` samples; zero heap allocations occur in `prepare` or `process`.

use crate::simd::flush_denormal;
use rtconv_simd::fft::{Backend as SimdBackend, FftEngine};
use rtconv_simd::nonuniform::{NonUniformConfig, NonUniformPlan, NonUniformStageConfig};
use rtconv_simd::{ConvError, DirectConfig, DirectConvolver, NonUniformConvolver};

/// Default time-domain head length in taps.
pub const DEFAULT_HEAD_LEN: usize = 64;

/// Builds a validated `rtconv_simd::NonUniformPlan` for an impulse response of length `ir_len`.
pub fn build_nupc_plan(
    ir_len: usize,
    head_len: usize,
    host_block_max: usize,
) -> Result<NonUniformPlan, ConvError> {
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

/// Checked workspace sizes required for [`HybridNupcConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridNupcMemoryReq {
    pub head_f32: usize,
    pub tail_f32: usize,
    pub delay_f32: usize,
    pub total_f32: usize,
}

/// Zero-allocation, zero-latency Hybrid Direct + NUPC Convolver (`f32`).
pub struct HybridNupcConvolver<'a, F: FftEngine> {
    head: DirectConvolver<'a>,
    tail: Option<NonUniformConvolver<'a, F>>,
    head_delay: &'a mut [f32],
    delay_pos: usize,
    head_len: usize,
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
        let h_len = ir_len.min(head_len.max(1));
        let head_req = DirectConvolver::memory_requirements(DirectConfig { max_ir_len: h_len })?;
        let tail_f32 = if ir_len > h_len {
            let plan = build_nupc_plan(ir_len - h_len, 32, host_block_max)?;
            NonUniformConvolver::memory_requirements(&plan, fft)?.total_f32
        } else {
            0
        };
        let delay_f32 = h_len;
        let total_f32 = head_req
            .total_f32
            .checked_add(tail_f32)
            .and_then(|v| v.checked_add(delay_f32))
            .ok_or(ConvError::ArithmeticOverflow)?;
        Ok(HybridNupcMemoryReq {
            head_f32: head_req.total_f32,
            tail_f32,
            delay_f32,
            total_f32,
        })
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
        let h_len = ir.len().min(head_len.max(1));
        let (head_ws, rest) = workspace.split_at_mut(req.head_f32);
        let (delay_ws, tail_ws) = rest.split_at_mut(req.delay_f32);
        delay_ws.fill(0.0);

        let head = DirectConvolver::prepare(
            &ir[..h_len],
            DirectConfig { max_ir_len: h_len },
            head_ws,
            backend,
        )?;
        let tail = if ir.len() > h_len {
            let tail_ir = &ir[h_len..];
            let plan = build_nupc_plan(tail_ir.len(), 32, host_block_max)?;
            Some(NonUniformConvolver::prepare(
                tail_ir,
                plan,
                &mut tail_ws[..req.tail_f32],
                backend,
                fft,
            )?)
        } else {
            None
        };

        Ok(Self {
            head,
            tail,
            head_delay: delay_ws,
            delay_pos: 0,
            head_len: h_len,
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
            let clean = &mut scratch[..src.len()];
            for (c, &x) in clean.iter_mut().zip(src) {
                *c = flush_denormal(x);
            }
            self.head.process_block(clean, dst)?;
            if let Some(tail) = &mut self.tail {
                for (&x, y) in clean.iter().zip(dst.iter_mut()) {
                    let delayed = self.head_delay[self.delay_pos];
                    self.head_delay[self.delay_pos] = x;
                    self.delay_pos += 1;
                    if self.delay_pos == self.head_len {
                        self.delay_pos = 0;
                    }
                    *y += tail.process_sample(delayed)?;
                }
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.head.reset();
        self.head_delay.fill(0.0);
        self.delay_pos = 0;
        if let Some(tail) = &mut self.tail {
            tail.reset();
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
