// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Single FDL stage for [`super::TimeLessNupcConvolver`]: immutable pre-transformed IR spectra
//! ([`PreparedStage`]) and per-instance real-time state ([`StageRuntime`]) using `timeless-fft`'s
//! unordered convolution API (`try_forward_unordered`, `try_zconvolve_accumulate`,
//! `try_backward_unordered`).

use aurelia_core::DENORMAL_GUARD;
use rtconv_simd::ConvError;
use timeless_fft::{FftError, Rfft};

use super::plan::{HEAD_LEN, StageSpec};

fn map_fft_err(err: FftError) -> ConvError {
    match err {
        FftError::LengthMismatch { expected, actual, .. } => ConvError::MismatchedBufferLength { expected, actual },
        _ => ConvError::InvalidStateTransition,
    }
}

/// Immutable unordered IR partition spectra for one FDL stage (shared via `Arc<PreparedIr>`).
pub(super) struct PreparedStage {
    pub(super) spec: StageSpec,
    /// `partitions * spec_stride` floats; partition `p` occupies `[p * stride .. p * stride + n]`.
    pub(super) ir_specs: Vec<f32>,
}

impl PreparedStage {
    /// Pre-transforms all partitions of `ir_slice` (corresponding to `spec.ir_offset..`) into
    /// `timeless-fft`'s native unordered layout.
    pub(super) fn new(spec: StageSpec, ir_slice: &[f32]) -> Result<Self, ConvError> {
        let mut rfft = Rfft::<f32>::try_new(spec.fft_order).map_err(map_fft_err)?;
        let n = spec.fft_size;
        let b = spec.block_size;
        let stride = spec.spec_stride;
        let mut ir_specs = vec![0.0f32; spec.partitions * stride];
        let mut time_buf = vec![0.0f32; n];

        for p in 0..spec.partitions {
            time_buf.fill(0.0);
            let start = p * b;
            let end = (start + b).min(ir_slice.len());
            if start < end {
                time_buf[..end - start].copy_from_slice(&ir_slice[start..end]);
            }
            let dst = &mut ir_specs[p * stride..p * stride + n];
            rfft.try_forward_unordered(&time_buf, dst).map_err(map_fft_err)?;
        }

        Ok(Self { spec, ir_specs })
    }

    #[inline]
    pub(super) fn partition(&self, p: usize) -> &[f32] {
        let off = p * self.spec.spec_stride;
        self.ir_specs.get(off..off + self.spec.fft_size).unwrap_or(&[])
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.ir_specs.len() * size_of::<f32>()
    }
}

/// Mutable real-time execution state for one FDL stage (owned, zero locks, zero allocs in audio).
pub(super) struct StageRuntime {
    rfft: Rfft<f32>,
    /// Frequency-domain delay line: `partitions * spec_stride` floats.
    fdl: Vec<f32>,
    /// Complex unordered accumulator: `spec_stride` floats (first `fft_size` active).
    acc: Vec<f32>,
    /// Time-domain OLS scratch: `fft_size` floats.
    time_buf: Vec<f32>,
    /// Double-buffered ping-pong output ring: `2 * block_size` floats.
    out_ring: Vec<f32>,
    /// Exact dyadic scaling `2.0 / N` for `try_zconvolve_accumulate`.
    scaling: f32,
    fdl_head: usize,
    next_part: usize,
    write_half: usize,
}

impl StageRuntime {
    pub(super) fn new(spec: StageSpec) -> Result<Self, ConvError> {
        let rfft = Rfft::<f32>::try_new(spec.fft_order).map_err(map_fft_err)?;
        let n = spec.fft_size;
        let stride = spec.spec_stride;
        Ok(Self {
            rfft,
            fdl: vec![0.0f32; spec.partitions * stride],
            acc: vec![0.0f32; stride],
            time_buf: vec![0.0f32; n],
            out_ring: vec![0.0f32; 2 * spec.block_size],
            scaling: 2.0 / n as f32,
            fdl_head: 0,
            next_part: 0,
            write_half: 0,
        })
    }

    pub(super) fn reset(&mut self) {
        self.fdl.fill(0.0);
        self.acc.fill(0.0);
        self.time_buf.fill(0.0);
        self.out_ring.fill(0.0);
        self.fdl_head = 0;
        self.next_part = 0;
        self.write_half = 0;
    }

    pub(super) fn memory_bytes(&self) -> usize {
        (self.fdl.len() + self.acc.len() + self.time_buf.len() + self.out_ring.len()) * size_of::<f32>()
    }

    /// Executes one 64-sample tick of work for this stage (monolithic for `s == 0`, evenly
    /// distributed across `period_ticks` for `s >= 1`). Zero allocations, zero loop panics.
    pub(super) fn step_tick(
        &mut self,
        prep: &PreparedStage,
        tick: u64,
        input_ring: &[f32],
        ring_mask: usize,
        ring_write: usize,
    ) {
        let spec = prep.spec;
        if spec.stage_index == 0 {
            self.run_forward(spec, input_ring, ring_mask, ring_write);
            self.accumulate_partitions(prep, spec.partitions);
            self.run_backward(spec);
            return;
        }

        let start0 = spec.start_tick0 as u64;
        if tick < start0 {
            return;
        }
        let local = ((tick - start0) as usize) & (spec.period_ticks - 1);
        let last_local = spec.period_ticks - 1;

        if local == 0 {
            self.run_forward(spec, input_ring, ring_mask, ring_write);
            return;
        }

        if local < last_local {
            // For period >= 4 (s >= 2), spread all partitions over 1..=period-2 so backward runs
            // alone on `last_local` whenever partitions <= period - 2 (true up to ~270k taps).
            let span = (spec.period_ticks.saturating_sub(2)).max(1);
            let target = (spec.partitions * local / span).min(spec.partitions);
            self.accumulate_partitions(prep, target);
            return;
        }

        // `local == last_local`: finish any remaining partitions and run backward unordered RFFT.
        self.accumulate_partitions(prep, spec.partitions);
        self.run_backward(spec);
    }

    /// Adds this stage's 64-sample output slice due at `tick` into `dst`.
    #[inline]
    pub(super) fn add_due_output(&self, prep: &PreparedStage, tick: u64, dst: &mut [f32; HEAD_LEN]) {
        let spec = prep.spec;
        let due0 = spec.due_tick0 as u64;
        if tick < due0 {
            return;
        }
        let rel = (tick - due0) as usize;
        let block_k = rel >> spec.period_shift;
        let sub_tick = rel & (spec.period_ticks - 1);
        let half = block_k & 1;
        let start = half * spec.block_size + sub_tick * HEAD_LEN;
        if let Some(src) = self.out_ring.get(start..start + HEAD_LEN) {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
    }

    fn run_forward(&mut self, spec: StageSpec, input_ring: &[f32], ring_mask: usize, ring_write: usize) {
        let n = spec.fft_size;
        let stride = spec.spec_stride;
        let parts = spec.partitions;

        // Capture `n` contiguous OLS samples ending `defer_ticks * HEAD_LEN` samples before `ring_write`.
        let start = ring_write.wrapping_sub(spec.defer_ticks * HEAD_LEN + n) & ring_mask;
        let ring_len = input_ring.len();
        let first_len = (ring_len - start).min(n);
        if let (Some(dst_a), Some(src_a)) = (
            self.time_buf.get_mut(..first_len),
            input_ring.get(start..start + first_len),
        ) {
            dst_a.copy_from_slice(src_a);
        }
        if first_len < n {
            let rem = n - first_len;
            if let (Some(dst_b), Some(src_b)) = (self.time_buf.get_mut(first_len..n), input_ring.get(..rem)) {
                dst_b.copy_from_slice(src_b);
            }
        }

        self.fdl_head += 1;
        if self.fdl_head >= parts {
            self.fdl_head = 0;
        }
        let fdl_off = self.fdl_head * stride;
        if let (Some(time_in), Some(fdl_slot)) = (self.time_buf.get(..n), self.fdl.get_mut(fdl_off..fdl_off + n)) {
            if self.rfft.try_forward_unordered(time_in, fdl_slot).is_err() {
                fdl_slot.fill(0.0);
            }
            flush_slice(fdl_slot);
        }
        if let Some(acc) = self.acc.get_mut(..n) {
            acc.fill(0.0);
        }
        self.next_part = 0;
    }

    fn accumulate_partitions(&mut self, prep: &PreparedStage, target: usize) {
        let spec = prep.spec;
        let n = spec.fft_size;
        let stride = spec.spec_stride;
        let parts = spec.partitions;
        let end = target.min(parts);
        let Some(acc) = self.acc.get_mut(..n) else {
            return;
        };
        while self.next_part < end {
            let p = self.next_part;
            let fdl_idx = if self.fdl_head >= p {
                self.fdl_head - p
            } else {
                self.fdl_head + parts - p
            };
            let fdl_off = fdl_idx * stride;
            let ir_spec = prep.partition(p);
            if let Some(fdl_spec) = self.fdl.get(fdl_off..fdl_off + n)
                && ir_spec.len() == n
            {
                let _ = self.rfft.try_zconvolve_accumulate(fdl_spec, ir_spec, acc, self.scaling);
            }
            self.next_part += 1;
        }
    }

    fn run_backward(&mut self, spec: StageSpec) {
        let n = spec.fft_size;
        let b = spec.block_size;
        if let (Some(acc), Some(time_out)) = (self.acc.get_mut(..n), self.time_buf.get_mut(..n)) {
            flush_slice(acc);
            if self.rfft.try_backward_unordered(acc, time_out).is_err() {
                time_out.fill(0.0);
            }
            let half_off = self.write_half * b;
            if let (Some(valid), Some(dst)) = (time_out.get(b..n), self.out_ring.get_mut(half_off..half_off + b)) {
                dst.copy_from_slice(valid);
            }
        }
        self.write_half ^= 1;
    }
}

#[inline]
fn flush_slice(buf: &mut [f32]) {
    for x in buf {
        if !x.is_finite() || x.abs() < DENORMAL_GUARD {
            *x = 0.0;
        }
    }
}
