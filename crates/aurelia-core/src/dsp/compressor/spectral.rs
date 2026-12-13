// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Time-frequency WOLA engine for the three-band compressor (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Canonical tight Gabor frame with 75% overlap ($H = N / 4$) and periodic square-root Hann
//! analysis and synthesis windows $w[r] = \sin(\pi r / N) / \sqrt{2}$, satisfying exact NOLA
//! ($\sum_{m=0}^{3} w[r + m H]^2 \equiv 1$) without window division, with **Frame-Indexed (FI)**
//! phase convention and exact streaming latency of $N$ samples.
//!
//! Also provides [`PseudoMrTables`] for bidirectional frequency-axis sidechain smoothing over
//! clean tight WOLA synthesis, calibrated in $O(1)$ per bin via $E(a) = (N / 4)(1 - a)/(1 + a)$.

use core::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

use fearless_simd::Level;
use rtconv_simd::fft::{FftEngine, FftSize};

use super::controls::Granularity;
use super::spectral_simd::{
    simd_accum_complex_power, simd_apply_band_gains, simd_apply_high_diff_gain, simd_window_copy, simd_wola_accum,
};
use crate::simd::detect_level;

const PERIODS: f64 = 8.0;
const HALF_WIDTH: f64 = 1.259_921_049_894_873_2;

/// Power-of-two rate multiplier (`1` at <= 48 kHz, `2` at <= 96 kHz, `4` at <= 192 kHz+).
#[inline]
pub(super) fn rate_scale(fs: f64) -> usize {
    (libm::ceil(fs / 48_000.0) as usize).clamp(1, 4).next_power_of_two()
}

/// Active frame length `N` for `(fs, granularity)`, capped at `16384`.
#[inline]
pub(super) fn frame_len(fs: f64, gran: Granularity) -> usize {
    (gran.base_len() * rate_scale(fs)).min(16_384)
}

/// Worst-case long-lane frame length at `fs` (`Granularity::G4096`).
#[inline]
pub(super) fn max_frame_len(fs: f64) -> usize {
    frame_len(fs, Granularity::G4096)
}

const SIZES_1X: &[FftSize] = &[
    FftSize::N128,
    FftSize::N256,
    FftSize::N512,
    FftSize::N1024,
    FftSize::N2048,
    FftSize::N4096,
];
const SIZES_2X: &[FftSize] = &[
    FftSize::N256,
    FftSize::N512,
    FftSize::N1024,
    FftSize::N2048,
    FftSize::N4096,
    FftSize::N8192,
];
const SIZES_4X: &[FftSize] = &[
    FftSize::N512,
    FftSize::N1024,
    FftSize::N2048,
    FftSize::N4096,
    FftSize::N8192,
    FftSize::N16384,
];

/// Every [`FftSize`] needed by all 4 granularities and Dual-Resolution mode at `fs`.
pub(super) fn fft_sizes(fs: f64) -> &'static [FftSize] {
    match rate_scale(fs) {
        1 => SIZES_1X,
        2 => SIZES_2X,
        _ => SIZES_4X,
    }
}

/// `f32` words needed by a [`WolaLane`] of maximum frame length `max_n`.
pub(super) fn lane_workspace_len(max_n: usize) -> usize {
    let max_bins = max_n / 2 + 1;
    let scratch = FftSize::from_len(max_n).map_or(max_n, FftSize::scratch_len);
    6 * max_n + 8 * max_bins + scratch
}

/// Extra `f32` words needed by [`PseudoMrTables`] on the long lane.
pub(super) fn pseudo_mr_workspace_len(max_n: usize) -> usize {
    4 * (max_n / 2 + 1)
}

pub(super) fn take<'a>(memory: &mut &'a mut [f32], len: usize) -> &'a mut [f32] {
    let (head, rest) = core::mem::take(memory).split_at_mut(len);
    *memory = rest;
    head
}

/// One stereo tight-frame WOLA processor supporting runtime reconfiguration of `n <= max_n`.
pub(super) struct WolaLane<'a> {
    level: Level,
    fs: f64,
    max_n: usize,
    size: FftSize,
    n: usize,
    hop: usize,
    bins: usize,
    hist_pos: usize,
    ola_pos: usize,
    hop_pos: usize,
    history: &'a mut [f32],
    ola: &'a mut [f32],
    window: &'a mut [f32],
    time: &'a mut [f32],
    scale: &'a mut [f32],
    low_w: &'a mut [f32],
    high_w: &'a mut [f32],
    spectrum: &'a mut [f32],
    power: &'a mut [f32],
    scratch: &'a mut [f32],
}

impl<'a> WolaLane<'a> {
    pub(super) fn prepare(fs: f64, max_n: usize, initial_n: usize, memory: &mut &'a mut [f32]) -> Option<Self> {
        let max_bins = max_n / 2 + 1;
        let max_size = FftSize::from_len(max_n).ok()?;
        let init_size = FftSize::from_len(initial_n).ok()?;
        let scratch_len = max_size.scratch_len();
        if memory.len() < lane_workspace_len(max_n) || initial_n > max_n {
            return None;
        }
        let mut lane = Self {
            level: detect_level(),
            fs,
            max_n,
            size: init_size,
            n: initial_n,
            hop: initial_n / 4,
            bins: initial_n / 2 + 1,
            hist_pos: 0,
            ola_pos: 0,
            hop_pos: 0,
            history: take(memory, 2 * max_n),
            ola: take(memory, 2 * max_n),
            window: take(memory, max_n),
            time: take(memory, max_n),
            scale: take(memory, max_bins),
            low_w: take(memory, max_bins),
            high_w: take(memory, max_bins),
            spectrum: take(memory, 4 * max_bins),
            power: take(memory, max_bins),
            scratch: take(memory, scratch_len),
        };
        lane.reconfigure(initial_n);
        Some(lane)
    }

    #[inline]
    pub(super) fn n(&self) -> usize {
        self.n
    }

    #[inline]
    pub(super) fn hop(&self) -> usize {
        self.hop
    }

    #[inline]
    pub(super) fn fs(&self) -> f64 {
        self.fs
    }

    /// Reconfigures active frame size `n <= max_n` with zero allocation and resets ring buffers.
    pub(super) fn reconfigure(&mut self, n: usize) {
        let clamped = n.min(self.max_n);
        if let Ok(size) = FftSize::from_len(clamped) {
            self.size = size;
            self.n = clamped;
            self.hop = clamped / 4;
            self.bins = clamped / 2 + 1;
            self.design_window();
            self.reset();
        }
    }

    fn design_window(&mut self) {
        let (n, bins) = (self.n, self.bins);
        if let Some(win) = self.window.get_mut(..n) {
            for (r, w) in win.iter_mut().enumerate() {
                *w = (libm::sin(PI * r as f64 / n as f64) * FRAC_1_SQRT_2) as f32;
            }
        }
        let w2 = 0.25 * n as f64;
        if let Some(sc) = self.scale.get_mut(..bins) {
            for (k, s) in sc.iter_mut().enumerate() {
                let sides = if k == 0 || k == n / 2 { 1.0 } else { 2.0 };
                *s = (sides / (n as f64 * w2)) as f32;
            }
        }
    }

    /// Computes partition-of-unity crossover masks `low_w` and `high_w` (`mid_w = 1 - low_w - high_w`).
    pub(super) fn set_crossovers(&mut self, [first, second]: [f32; 2]) {
        let bin_hz = self.fs / self.n as f64;
        let below = |hz: f64, at: f64| {
            let ratio = HALF_WIDTH.max((at + 2.0 * bin_hz) / at);
            if hz <= at / ratio {
                1.0
            } else if hz >= at * ratio {
                0.0
            } else {
                let x = libm::log(hz * ratio / at) / (2.0 * libm::log(ratio));
                0.5 + 0.5 * libm::cos(PI * x)
            }
        };
        let bins = self.bins;
        if let (Some(lw), Some(hw)) = (self.low_w.get_mut(..bins), self.high_w.get_mut(..bins)) {
            for (k, (low, high)) in lw.iter_mut().zip(hw.iter_mut()).enumerate() {
                let hz = k as f64 * bin_hz;
                *low = below(hz, f64::from(first)) as f32;
                *high = (1.0 - below(hz, f64::from(second))) as f32;
            }
        }
    }

    pub(super) fn reset(&mut self) {
        self.history.fill(0.0);
        self.ola.fill(0.0);
        self.hist_pos = 0;
        self.ola_pos = 0;
        self.hop_pos = 0;
    }

    pub(super) fn copy_from(&mut self, other: &WolaLane<'_>) {
        self.size = other.size;
        self.n = other.n;
        self.hop = other.hop;
        self.bins = other.bins;
        self.hist_pos = other.hist_pos;
        self.ola_pos = other.ola_pos;
        self.hop_pos = other.hop_pos;
        for (dst, src) in [
            (&mut *self.history, &*other.history),
            (&mut *self.ola, &*other.ola),
            (&mut *self.window, &*other.window),
            (&mut *self.scale, &*other.scale),
            (&mut *self.low_w, &*other.low_w),
            (&mut *self.high_w, &*other.high_w),
        ] {
            let len = dst.len().min(src.len());
            dst[..len].copy_from_slice(&src[..len]);
        }
    }

    /// Exchanges one stereo sample with the WOLA ring buffers. Returns `true` when `hop` samples
    /// have arrived and a transform frame must run before the next sample.
    #[inline]
    pub(super) fn exchange(&mut self, left: &mut f32, right: &mut f32) -> bool {
        let n = self.n;
        if let Some(slot) = self.history.get_mut(self.hist_pos) {
            *slot = *left;
        }
        if let Some(slot) = self.history.get_mut(n + self.hist_pos) {
            *slot = *right;
        }
        self.hist_pos += 1;
        if self.hist_pos >= n {
            self.hist_pos = 0;
        }

        let (mut out_l, mut out_r) = (0.0, 0.0);
        if let Some(slot) = self.ola.get_mut(self.ola_pos) {
            out_l = *slot;
            *slot = 0.0;
        }
        if let Some(slot) = self.ola.get_mut(n + self.ola_pos) {
            out_r = *slot;
            *slot = 0.0;
        }
        (*left, *right) = (out_l, out_r);
        self.ola_pos += 1;
        if self.ola_pos >= n {
            self.ola_pos = 0;
        }

        self.hop_pos += 1;
        let ready = self.hop_pos >= self.hop;
        if ready {
            self.hop_pos = 0;
        }
        ready
    }

    /// Runs windowed forward RFFT for both channels into `self.spectrum`.
    pub(super) fn analyze(&mut self, fft: &dyn FftEngine) {
        let (n, bins, level) = (self.n, self.bins, self.level);
        debug_assert!(fft.scratch_len_f32(self.size) <= self.scratch.len());
        let (Some(win), Some(time)) = (self.window.get(..n), self.time.get_mut(..n)) else {
            return;
        };
        for channel in 0..2 {
            let history = self.history.get(channel * n..(channel + 1) * n).unwrap_or(&[]);
            let (newer, older) = history.split_at_checked(self.hist_pos).unwrap_or((history, &[]));
            simd_window_copy(level, time, older, newer, win);
            let spectrum = self.spectrum.get_mut(2 * channel * bins..2 * (channel + 1) * bins);
            let Some((re, im)) = spectrum.and_then(|s| s.split_at_mut_checked(bins)) else {
                continue;
            };
            if fft.rfft_forward(self.size, time, re, im, self.scratch).is_err() {
                re.fill(0.0);
                im.fill(0.0);
            }
        }
    }

    /// Accumulates AES17 stereo band powers directly from the tight-frame spectrum.
    pub(super) fn measure_tight_bands(&mut self) -> [f32; 3] {
        let (bins, level) = (self.bins, self.level);
        let Some(power) = self.power.get_mut(..bins) else {
            return [0.0; 3];
        };
        power.fill(0.0);
        for channel in 0..2 {
            let spectrum = self.spectrum.get(2 * channel * bins..2 * (channel + 1) * bins);
            let Some((re, im)) = spectrum.and_then(|s| s.split_at_checked(bins)) else {
                continue;
            };
            simd_accum_complex_power(level, power, re, im);
        }
        self.integrate_bands(self.scale.get(..bins).unwrap_or(&[]))
    }

    /// Accumulates AES17 stereo band powers using bidirectional pseudo-MR frequency smoothing.
    pub(super) fn measure_pseudo_mr_bands(&mut self, pmr: &mut PseudoMrTables<'_>) -> [f32; 3] {
        let bins = self.bins;
        let (Some(power), Some(smoothing), Some(buf)) = (
            self.power.get_mut(..bins),
            pmr.smoothing.get(..bins),
            pmr.smoothed.get_mut(..2 * bins),
        ) else {
            return [0.0; 3];
        };
        power.fill(0.0);
        let (s_re, s_im) = buf.split_at_mut(bins);
        for channel in 0..2 {
            let spectrum = self.spectrum.get(2 * channel * bins..2 * (channel + 1) * bins);
            let Some((re, im)) = spectrum.and_then(|s| s.split_at_checked(bins)) else {
                continue;
            };
            for (smoothed, spec) in [(s_re as &mut [f32], re), (s_im as &mut [f32], im)] {
                let mut y = spec.first().copied().unwrap_or(0.0);
                let mut sign = 1.0f32;
                for ((out, &a), &s) in smoothed.iter_mut().zip(smoothing.iter()).zip(spec.iter()) {
                    y = sign * s * (1.0 - a) + a * y;
                    *out = y;
                    sign = -sign;
                }
                for (out, &a) in smoothed.iter_mut().zip(smoothing.iter()).rev() {
                    y = *out * (1.0 - a) + a * y;
                    *out = y;
                }
                for (p, &v) in power.iter_mut().zip(smoothed.iter()) {
                    *p += v * v;
                }
            }
        }
        self.integrate_bands(pmr.pseudo_scale.get(..bins).unwrap_or(&[]))
    }

    /// Measures only the high band AES17 stereo power (used by the short lane in Dual-Res).
    pub(super) fn measure_high_band(&mut self) -> f32 {
        let (bins, level) = (self.bins, self.level);
        let Some(power) = self.power.get_mut(..bins) else {
            return 0.0;
        };
        power.fill(0.0);
        for channel in 0..2 {
            let spectrum = self.spectrum.get(2 * channel * bins..2 * (channel + 1) * bins);
            let Some((re, im)) = spectrum.and_then(|s| s.split_at_checked(bins)) else {
                continue;
            };
            simd_accum_complex_power(level, power, re, im);
        }
        let mut high = 0.0f32;
        if let (Some(sc), Some(hw)) = (self.scale.get(..bins), self.high_w.get(..bins)) {
            for ((&p, &s), &h) in power.iter().zip(sc.iter()).zip(hw.iter()) {
                high += h * p * s;
            }
        }
        high
    }

    fn integrate_bands(&self, scale: &[f32]) -> [f32; 3] {
        let bins = self.bins;
        let mut band = [0.0f32; 3];
        if let (Some(power), Some(lw), Some(hw)) =
            (self.power.get(..bins), self.low_w.get(..bins), self.high_w.get(..bins))
        {
            for ((&p, &s), (&low, &high)) in power.iter().zip(scale.iter()).zip(lw.iter().zip(hw.iter())) {
                let ps = p * s;
                band[0] += low * ps;
                band[1] += (1.0 - low - high) * ps;
                band[2] += high * ps;
            }
        }
        band
    }

    /// Applies 3-band linear gains `[low_g, mid_g, high_g]`, runs inverse RFFT, and overlap-adds.
    pub(super) fn synthesize_bands(&mut self, fft: &dyn FftEngine, gains: [f32; 3]) {
        let (n, bins, level) = (self.n, self.bins, self.level);
        let (Some(lw), Some(hw), Some(win), Some(time)) = (
            self.low_w.get(..bins),
            self.high_w.get(..bins),
            self.window.get(..n),
            self.time.get_mut(..n),
        ) else {
            return;
        };
        for channel in 0..2 {
            let spectrum = self.spectrum.get_mut(2 * channel * bins..2 * (channel + 1) * bins);
            let Some((re, im)) = spectrum.and_then(|s| s.split_at_mut_checked(bins)) else {
                continue;
            };
            simd_apply_band_gains(level, re, im, lw, hw, gains[0], gains[1], gains[2]);
            if fft.rfft_inverse(self.size, re, im, time, self.scratch).is_err() {
                time.fill(0.0);
            }
            if let Some(ola) = self.ola.get_mut(channel * n..(channel + 1) * n)
                && let Some((ola_head, ola_tail)) = ola.split_at_mut_checked(self.ola_pos)
            {
                simd_wola_accum(level, ola_tail, ola_head, time, win);
            }
        }
    }

    /// Applies high-band differential gain `diff_g = g_high - 1.0`, runs inverse RFFT, and OLA-adds.
    pub(super) fn synthesize_high_diff(&mut self, fft: &dyn FftEngine, diff_g: f32) {
        let (n, bins, level) = (self.n, self.bins, self.level);
        let (Some(hw), Some(win), Some(time)) = (self.high_w.get(..bins), self.window.get(..n), self.time.get_mut(..n))
        else {
            return;
        };
        for channel in 0..2 {
            let spectrum = self.spectrum.get_mut(2 * channel * bins..2 * (channel + 1) * bins);
            let Some((re, im)) = spectrum.and_then(|s| s.split_at_mut_checked(bins)) else {
                continue;
            };
            simd_apply_high_diff_gain(level, re, im, hw, diff_g);
            if fft.rfft_inverse(self.size, re, im, time, self.scratch).is_err() {
                time.fill(0.0);
            }
            if let Some(ola) = self.ola.get_mut(channel * n..(channel + 1) * n)
                && let Some((ola_head, ola_tail)) = ola.split_at_mut_checked(self.ola_pos)
            {
                simd_wola_accum(level, ola_tail, ola_head, time, win);
            }
        }
    }
}

/// Workspace tables for bidirectional pseudo-multiresolution frequency smoothing.
pub(super) struct PseudoMrTables<'a> {
    smoothing: &'a mut [f32],
    pseudo_scale: &'a mut [f32],
    smoothed: &'a mut [f32],
}

impl<'a> PseudoMrTables<'a> {
    pub(super) fn prepare(max_n: usize, memory: &mut &'a mut [f32]) -> Option<Self> {
        let max_bins = max_n / 2 + 1;
        if memory.len() < pseudo_mr_workspace_len(max_n) {
            return None;
        }
        Some(Self {
            smoothing: take(memory, max_bins),
            pseudo_scale: take(memory, max_bins),
            smoothed: take(memory, 2 * max_bins),
        })
    }

    /// Calibrates per-bin frequency smoothing `a[k]` and exact closed-form AES17 scale in $O(N)$.
    pub(super) fn design(&mut self, fs: f64, n: usize, hop: usize, time_constant_ms: f32) {
        let bins = n / 2 + 1;
        let min_len = (2.0 * hop as f64).min(n as f64);
        let tc_len = (f64::from(time_constant_ms) * 1e-3 * fs).clamp(min_len, n as f64);
        if let (Some(sm), Some(ps)) = (self.smoothing.get_mut(..bins), self.pseudo_scale.get_mut(..bins)) {
            for (k, (a_out, s_out)) in sm.iter_mut().zip(ps.iter_mut()).enumerate() {
                let hz = (k as f64 * fs / n as f64).max(1.0);
                let length = (PERIODS * fs / hz).max(tc_len).clamp(min_len, n as f64);
                let a = if length >= n as f64 {
                    0.0
                } else {
                    let c = 2.0 - libm::cos(TAU * 0.25 * length / n as f64);
                    (c - libm::sqrt((c * c - 1.0).max(0.0))).clamp(0.0, 0.999)
                };
                let energy = (0.25 * n as f64) * (1.0 - a) / (1.0 + a);
                let sides = if k == 0 || k == n / 2 { 1.0 } else { 2.0 };
                *a_out = a as f32;
                *s_out = (sides / (n as f64 * energy)) as f32;
            }
        }
    }

    pub(super) fn copy_from(&mut self, other: &PseudoMrTables<'_>) {
        for (dst, src) in [
            (&mut *self.smoothing, &*other.smoothing),
            (&mut *self.pseudo_scale, &*other.pseudo_scale),
        ] {
            let len = dst.len().min(src.len());
            dst[..len].copy_from_slice(&src[..len]);
        }
    }
}
