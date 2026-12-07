// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2021 Geraint Luff / Signalsmith Audio Ltd. (Hadamard & Householder matrices, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation 8-Channel Feedback Delay Network (FDN) Reverb (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Uses orthogonal `Hadamard` and `Householder` diffusion matrices from Signalsmith DSP (`mix.h`, MIT)
//! with caller-owned delay memory (`&mut [f32]`), per-line 1-pole damping filters, and denormal guards.

use crate::simd::flush_denormal;

/// Number of FDN channels (power of two for orthogonal Hadamard/Householder mixing).
pub const FDN_CHANNELS: usize = 8;

/// Mutually prime delay lengths (at 48 kHz reference) scaled by sample rate.
const BASE_DELAYS_48K: [usize; FDN_CHANNELS] = [1117, 1301, 1487, 1723, 1979, 2267, 2591, 2953];

/// Total `f32` workspace elements required for an `FdnReverb` at `max_fs` Hz.
pub fn fdn_workspace_len(max_fs: f64) -> usize {
    let scale = (max_fs / 48_000.0).max(0.5);
    let mut total = 0usize;
    for &d in &BASE_DELAYS_48K {
        total += ((d as f64) * scale) as usize + 16;
    }
    total
}

/// Orthogonal Householder reflection matrix in-place (`2N` ops, Signalsmith DSP `mix.h`, MIT).
#[inline]
pub fn householder_in_place<const N: usize>(data: &mut [f32; N]) {
    let factor = -2.0 / (N as f32);
    let mut sum = 0.0f32;
    for &x in data.iter() {
        sum += x;
    }
    sum *= factor;
    for x in data.iter_mut() {
        *x += sum;
    }
}

/// Orthogonal 8-point Hadamard transform in-place (Signalsmith DSP `mix.h`, MIT).
#[inline]
pub fn hadamard8_in_place(d: &mut [f32; 8]) {
    for i in (0..8).step_by(2) {
        let (a, b) = (d[i], d[i + 1]);
        d[i] = a + b;
        d[i + 1] = a - b;
    }
    for base in [0usize, 4usize] {
        for i in 0..2 {
            let (a, b) = (d[base + i], d[base + i + 2]);
            d[base + i] = a + b;
            d[base + i + 2] = a - b;
        }
    }
    const INV_SQRT8: f32 = 0.353_553_38;
    for i in 0..4 {
        let (a, b) = (d[i], d[i + 4]);
        d[i] = (a + b) * INV_SQRT8;
        d[i + 4] = (a - b) * INV_SQRT8;
    }
}

/// Zero-allocation 8-channel FDN Reverb operating inside a caller-supplied `&'a mut [f32]` slice.
pub struct FdnReverb<'a> {
    workspace: &'a mut [f32],
    offsets: [usize; FDN_CHANNELS],
    lengths: [usize; FDN_CHANNELS],
    pos: [usize; FDN_CHANNELS],
    damp_state: [f32; FDN_CHANNELS],
    feedback: [f32; FDN_CHANNELS],
    damp_coef: f32,
    wet: f32,
    dry: f32,
    fs: f64,
}

impl<'a> FdnReverb<'a> {
    pub fn prepare(fs: f64, workspace: &'a mut [f32]) -> Option<Self> {
        let fs = fs.max(8_000.0);
        let req = fdn_workspace_len(fs);
        if workspace.len() < req {
            return None;
        }
        workspace[..req].fill(0.0);

        let scale = (fs / 48_000.0).max(0.5);
        let mut offsets = [0usize; FDN_CHANNELS];
        let mut lengths = [0usize; FDN_CHANNELS];
        let mut cursor = 0usize;
        for i in 0..FDN_CHANNELS {
            let len = (((BASE_DELAYS_48K[i] as f64) * scale) as usize).max(16);
            offsets[i] = cursor;
            lengths[i] = len;
            cursor += len;
        }

        let mut rv = Self {
            workspace,
            offsets,
            lengths,
            pos: [0; FDN_CHANNELS],
            damp_state: [0.0; FDN_CHANNELS],
            feedback: [0.5; FDN_CHANNELS],
            damp_coef: 0.3,
            wet: 0.25,
            dry: 0.85,
            fs,
        };
        rv.set_params(1.8, 6500.0, 0.25);
        Some(rv)
    }

    /// A call with a non-finite argument is ignored.
    pub fn set_params(&mut self, rt60_sec: f32, damp_hz: f32, wet_mix: f32) {
        if !(rt60_sec.is_finite() && damp_hz.is_finite() && wet_mix.is_finite()) {
            return;
        }
        let rt60 = rt60_sec.clamp(0.1, 20.0);
        for i in 0..FDN_CHANNELS {
            let delay_sec = (self.lengths[i] as f32) / (self.fs as f32);
            self.feedback[i] = libm::powf(10.0, -3.0 * delay_sec / rt60).clamp(0.0, 0.995);
        }
        let fc = damp_hz.clamp(200.0, (self.fs as f32) * 0.45);
        self.damp_coef =
            1.0 - libm::expf(-2.0 * core::f32::consts::PI * fc / (self.fs as f32));
        let w = wet_mix.clamp(0.0, 1.0);
        self.wet = w;
        self.dry = 1.0 - w * 0.5;
    }

    pub fn reset(&mut self) {
        self.workspace.fill(0.0);
        self.pos = [0; FDN_CHANNELS];
        self.damp_state = [0.0; FDN_CHANNELS];
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let damp = self.damp_coef;
        let one_minus_damp = 1.0 - damp;

        for idx in 0..n {
            let in_l = flush_denormal(left[idx]);
            let in_r = flush_denormal(right[idx]);

            let mut taps = [0.0f32; FDN_CHANNELS];
            for ch in 0..FDN_CHANNELS {
                let raw = self.workspace[self.offsets[ch] + self.pos[ch]];
                let filtered = flush_denormal(raw * damp + self.damp_state[ch] * one_minus_damp);
                self.damp_state[ch] = filtered;
                taps[ch] = filtered * self.feedback[ch];
            }

            let mut mixed = taps;
            hadamard8_in_place(&mut mixed);

            for ch in 0..FDN_CHANNELS {
                let inj = if ch % 2 == 0 { in_l * 0.5 } else { in_r * 0.5 };
                self.workspace[self.offsets[ch] + self.pos[ch]] = flush_denormal(mixed[ch] + inj);
                self.pos[ch] += 1;
                if self.pos[ch] >= self.lengths[ch] {
                    self.pos[ch] = 0;
                }
            }

            let wet_l = (taps[0] + taps[2] - taps[4] + taps[6]) * 0.5;
            let wet_r = (taps[1] - taps[3] + taps[5] + taps[7]) * 0.5;

            left[idx] = in_l * self.dry + wet_l * self.wet;
            right[idx] = in_r * self.dry + wet_r * self.wet;
        }
    }
}
