// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2021 Geraint Luff / Signalsmith Audio Ltd. (Hadamard & Householder matrices, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation 8-Channel Feedback Delay Network (FDN) Reverb (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Uses orthogonal `Hadamard` and `Householder` diffusion matrices from Signalsmith DSP (`mix.h`, MIT)
//! with caller-owned delay memory (`&mut [f32]`), per-line first-order damping shelves, and
//! denormal guards. Each line's loss in dB is proportional to its length (Jot & Chaigne, AES 90th
//! Conv., 1991), so the lines decay at one rate.

use crate::AureliaError;
use crate::module::{DspModule, Param};
use crate::simd::flush_denormal;

/// Number of FDN channels (power of two for orthogonal Hadamard/Householder mixing).
pub const FDN_CHANNELS: usize = 8;

/// Mutually prime delay lengths (at 48 kHz reference) scaled by sample rate.
const BASE_DELAYS_48K: [usize; FDN_CHANNELS] = [1117, 1301, 1487, 1723, 1979, 2267, 2591, 2953];

/// Total `f32` workspace elements required for an `FdnReverb` at `max_fs` Hz.
pub fn fdn_workspace_len(max_fs: f64) -> usize {
    let scale = (crate::sizing_rate(max_fs) / 48_000.0).max(0.5);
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
    /// `[b0, b1, p]` of each line's shelf `(b0 + b1 z^-1) / (1 - p z^-1)`.
    damp: [[f32; 3]; FDN_CHANNELS],
    damp_state: [f32; FDN_CHANNELS],
    feedback: [f32; FDN_CHANNELS],
    wet: f32,
    dry: f32,
    rt60: f32,
    damp_hz: f32,
    fs: f64,
}

impl<'a> FdnReverb<'a> {
    /// Becomes a copy of `other`, tail included; both must be for the same sample rate.
    pub(crate) fn copy_from(&mut self, other: &FdnReverb<'_>) {
        let len = self.workspace.len().min(other.workspace.len());
        self.workspace[..len].copy_from_slice(&other.workspace[..len]);
        (self.offsets, self.lengths, self.pos) = (other.offsets, other.lengths, other.pos);
        (self.damp, self.damp_state, self.feedback) = (other.damp, other.damp_state, other.feedback);
        (self.wet, self.dry, self.rt60, self.damp_hz, self.fs) =
            (other.wet, other.dry, other.rt60, other.damp_hz, other.fs);
    }

    /// [`Self::try_prepare`], `None` on error.
    pub fn prepare(fs: f64, workspace: &'a mut [f32]) -> Option<Self> {
        Self::try_prepare(fs, workspace).ok()
    }

    /// # Errors
    /// [`AureliaError::InvalidSampleRate`] for `fs` outside `8_000.0..=384_000.0`,
    /// [`AureliaError::WorkspaceTooSmall`] for a workspace shorter than [`fdn_workspace_len`].
    pub fn try_prepare(fs: f64, workspace: &'a mut [f32]) -> Result<Self, AureliaError> {
        let fs = crate::error::checked_sample_rate(fs)?;
        let req = fdn_workspace_len(fs);
        crate::error::check_workspace(req, workspace.len())?;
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
            damp: [[1.0, 0.0, 0.0]; FDN_CHANNELS],
            wet: 0.25,
            dry: 0.85,
            rt60: 1.8,
            damp_hz: 6500.0,
            fs,
        };
        rv.set_params(1.8, 6500.0, 0.25);
        Ok(rv)
    }

    /// A call with a non-finite argument is ignored.
    pub fn set_params(&mut self, rt60_sec: f32, damp_hz: f32, wet_mix: f32) {
        if !(rt60_sec.is_finite() && damp_hz.is_finite() && wet_mix.is_finite()) {
            return;
        }
        let rt60 = rt60_sec.clamp(0.1, 20.0);
        self.rt60 = rt60;
        self.damp_hz = damp_hz.clamp(200.0, 20_000.0);
        for i in 0..FDN_CHANNELS {
            let delay_sec = (self.lengths[i] as f32) / (self.fs as f32);
            self.feedback[i] = libm::powf(10.0, -3.0 * delay_sec / rt60).clamp(0.0, 0.995);
        }
        // A line of mean length is damped as by a one-pole low-pass at `damp_hz`. Every line's
        // shelf takes that response, scaled in dB by its length, at DC, `damp_hz` and Nyquist.
        let fc = f64::from(damp_hz).clamp(200.0, self.fs * 0.45);
        let wc = 2.0 * core::f64::consts::PI * fc / self.fs;
        let pole = libm::exp(-wc);
        let power_fc = (1.0 - pole) * (1.0 - pole) / (1.0 - 2.0 * pole * libm::cos(wc) + pole * pole);
        let gain_ny = (1.0 - pole) / (1.0 + pole);
        let mean_len = self.lengths.iter().sum::<usize>() as f64 / FDN_CHANNELS as f64;
        for (coef, &len) in self.damp.iter_mut().zip(&self.lengths) {
            let r = len as f64 / mean_len;
            let (power, ny) = (libm::pow(power_fc, r), libm::pow(gain_ny, r));
            let k = libm::tan(0.5 * wc) * libm::sqrt((power - ny * ny).max(0.0) / (1.0 - power));
            let p = (1.0 - k) / (1.0 + k);
            let (dc, top) = (1.0 - p, ny * (1.0 + p));
            *coef = [(0.5 * (dc + top)) as f32, (0.5 * (dc - top)) as f32, p as f32];
        }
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
        for idx in 0..n {
            let in_l = flush_denormal(left[idx]);
            let in_r = flush_denormal(right[idx]);

            let mut taps = [0.0f32; FDN_CHANNELS];
            for ch in 0..FDN_CHANNELS {
                // Offsets and positions stay inside the workspace (see `try_prepare`).
                let raw = self
                    .workspace
                    .get(self.offsets[ch] + self.pos[ch])
                    .copied()
                    .unwrap_or(0.0);
                let [b0, b1, p] = self.damp[ch];
                let filtered = flush_denormal(raw * b0 + self.damp_state[ch]);
                self.damp_state[ch] = flush_denormal(raw * b1 + filtered * p);
                taps[ch] = filtered * self.feedback[ch];
            }

            let mut mixed = taps;
            hadamard8_in_place(&mut mixed);

            for ch in 0..FDN_CHANNELS {
                let inj = if ch % 2 == 0 { in_l * 0.5 } else { in_r * 0.5 };
                if let Some(slot) = self.workspace.get_mut(self.offsets[ch] + self.pos[ch]) {
                    *slot = flush_denormal(mixed[ch] + inj);
                }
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

impl FdnReverb<'_> {
    pub const PARAMS: &'static [Param] = &[
        Param::new("decay", "s", 0.1, 20.0, 1.8),
        Param::new("damping", "Hz", 200.0, 20_000.0, 6500.0),
        Param::new("wet", "", 0.0, 1.0, 0.25),
    ];
}

impl DspModule for FdnReverb<'_> {
    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.process_in_place(left, right);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }

    fn params(&self) -> &'static [Param] {
        Self::PARAMS
    }

    fn get(&self, index: usize) -> f32 {
        [self.rt60, self.damp_hz, self.wet].get(index).copied().unwrap_or(0.0)
    }

    fn set(&mut self, index: usize, value: f32) {
        match index {
            0 => self.set_params(value, self.damp_hz, self.wet),
            1 => self.set_params(self.rt60, value, self.wet),
            2 => self.set_params(self.rt60, self.damp_hz, value),
            _ => {}
        }
    }
}
