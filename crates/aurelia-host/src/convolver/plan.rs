// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wefers practical non-uniform partitioned convolution (NUPC) schedule and timing plan.
//!
//! Base tick size is `HEAD_LEN = 64` samples:
//! - Direct FIR head covers taps `0..min(ir_len, 64)` at strictly 0-sample latency.
//! - Up to 7 FDL stages cover taps `64..ir_len` with block sizes
//!   `(64, 4), (128, 4), (256, 4), (512, 4), (1024, 4), (2048, 4), (4096, usize::MAX)`
//!   (`N_s = 2 * B_s <= 8192`).
//! - Stages `s >= 1` distribute their forward FFT, `zconvolve_accumulate` partitions, and backward
//!   FFT across `period_ticks = B_s / 64` ticks, with collision-free staggers `[0, 0, 0, 2, 6, 14, 30]`
//!   so no two transforms of size `N >= 512` ever execute on the same tick.

use rtconv_simd::ConvError;

/// Base tick and direct time-domain head length in samples.
pub const HEAD_LEN: usize = 64;

/// Maximum number of FDL stages in the Wefers practical schedule.
pub const MAX_FDL_STAGES: usize = 7;

/// Wefers practical schedule `(block_size, max_partitions)` following the 64-tap direct head.
const SCHEDULE: [(usize, usize); MAX_FDL_STAGES] = [
    (64, 4),
    (128, 4),
    (256, 4),
    (512, 4),
    (1024, 4),
    (2048, 4),
    (4096, usize::MAX),
];

/// Collision-free phase staggers (in 64-sample ticks) for stages `0..7`.
/// Ensures `s = 2..6` (`N = 512..8192`) occupy mutually disjoint forward and backward tick residues
/// modulo 64 while strictly maintaining `finish_tick0 < due_tick0` and `defer_ticks >= 0`.
const STAGGERS: [usize; MAX_FDL_STAGES] = [0, 0, 0, 2, 6, 14, 30];

/// Immutable geometry and tick schedule for one FDL stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageSpec {
    pub stage_index: usize,
    pub ir_offset: usize,
    pub ir_len: usize,
    pub block_size: usize,
    pub fft_size: usize,
    pub fft_order: usize,
    pub partitions: usize,
    /// Stride in `f32` words between spectra (`n + 16` for `n >= 1024` to break L1d 4K-aliasing).
    pub spec_stride: usize,
    pub period_ticks: usize,
    pub period_shift: u32,
    pub slack_ticks: usize,
    pub stagger_ticks: usize,
    /// Number of 64-sample ticks between OLS window availability and the forward-FFT tick.
    pub defer_ticks: usize,
    pub start_tick0: usize,
    pub finish_tick0: usize,
    pub due_tick0: usize,
}

/// Complete validated NUPC plan for an impulse response of length `ir_len`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NupcPlan {
    pub ir_len: usize,
    pub head_len: usize,
    pub stages: Vec<StageSpec>,
    /// Power-of-two shared input ring length in samples covering every stage's OLS capture window.
    pub input_ring_len: usize,
}

impl NupcPlan {
    /// Builds and validates the NUPC schedule for `ir_len` taps.
    pub fn build(ir_len: usize) -> Result<Self, ConvError> {
        if ir_len == 0 {
            return Err(ConvError::EmptyIr);
        }
        let head_len = ir_len.min(HEAD_LEN);
        let mut stages = Vec::new();
        let mut cursor = head_len;
        let mut max_age = HEAD_LEN * 2;

        for (stage_index, &(block_size, max_parts)) in SCHEDULE.iter().enumerate() {
            if cursor >= ir_len {
                break;
            }
            let remaining = ir_len - cursor;
            let stage_len = if max_parts == usize::MAX || stage_index == MAX_FDL_STAGES - 1 {
                remaining
            } else {
                remaining.min(block_size.saturating_mul(max_parts))
            };
            let partitions = stage_len.div_ceil(block_size);
            let fft_size = block_size * 2;
            let fft_order = fft_size.trailing_zeros() as usize;
            let spec_stride = if fft_size >= 1024 { fft_size + 16 } else { fft_size };
            let period_ticks = block_size / HEAD_LEN;
            let period_shift = period_ticks.trailing_zeros();
            let off_ticks = cursor / HEAD_LEN;
            let slack_ticks = (cursor - block_size) / HEAD_LEN;

            let (stagger_ticks, defer_ticks, start_tick0, finish_tick0) = if stage_index == 0 {
                (0, 0, 0, 0)
            } else {
                let max_stagger = (slack_ticks + 1)
                    .saturating_sub(period_ticks)
                    .min(period_ticks.saturating_sub(1));
                let st = STAGGERS[stage_index].min(max_stagger);
                let defer = (slack_ticks + 1) - period_ticks - st;
                let start0 = off_ticks - period_ticks - st;
                let fin0 = off_ticks - 1 - st;
                (st, defer, start0, fin0)
            };

            let age = defer_ticks * HEAD_LEN + fft_size;
            if age > max_age {
                max_age = age;
            }

            stages.push(StageSpec {
                stage_index,
                ir_offset: cursor,
                ir_len: stage_len,
                block_size,
                fft_size,
                fft_order,
                partitions,
                spec_stride,
                period_ticks,
                period_shift,
                slack_ticks,
                stagger_ticks,
                defer_ticks,
                start_tick0,
                finish_tick0,
                due_tick0: off_ticks,
            });
            cursor += stage_len;
        }

        let input_ring_len = if stages.is_empty() {
            HEAD_LEN * 2
        } else {
            max_age.next_power_of_two()
        };

        Ok(Self {
            ir_len,
            head_len,
            stages,
            input_ring_len,
        })
    }
}
