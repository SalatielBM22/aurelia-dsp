// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Dual-resolution parallel WOLA multiband stage (`TransformMode::SpectralDualRes`).
//!
//! Inspired by invertible Non-Stationary Gabor Transforms (Holighaus, Dörfler, Velasco & Grill,
//! *IEEE TASLP* 2013, `arXiv:1210.0084`): combines a long tight WOLA frame ($N_{\text{long}} = N$,
//! $H_{\text{long}} = N / 4$) for fine frequency selectivity on the low and mid bands with a
//! parallel short tight WOLA frame ($N_{\text{short}} = N / 4$, $H_{\text{short}} = N / 16$) for
//! $4\times$ finer temporal resolution on high-frequency transients.
//!
//! Exact unity-gain invertibility ($> 130\text{ dB}$ SNR in `f32`) is achieved via complementary
//! residual synthesis:
//! - Long WOLA applies $G_{\text{long}}[k] = w_L[k] g_L + w_M[k] g_M + w_H[k] \cdot 1$, passing
//!   high frequencies untouched at latency $N$.
//! - Short WOLA measures high-band power at $4\times$ hop rate and synthesizes only the
//!   differential correction $\Delta G_{\text{short}}[m] = w_H[m] (g_H - 1)$ at latency $N / 4$.
//! - A stereo delay line of exact length $\Delta = N - N / 4 = 3 N / 4$ aligns the short branch
//!   sample-for-sample with the long branch before summing:
//!   $$y[n] = y_{\text{long}}[n] + y_{\text{short}}[n - 3 N / 4].$$

use rtconv_simd::fft::FftEngine;

use super::ballistics::{Ballistics, BandStates, CompressorBand, step_band};
use super::spectral::{WolaLane, lane_workspace_len, take};

/// Extra `f32` words needed by [`DualRes`] for a long-lane maximum frame length `max_n`.
pub(super) fn workspace_len(max_n: usize) -> usize {
    let max_short = max_n / 4;
    let max_delay = 3 * max_n / 4;
    lane_workspace_len(max_short) + 2 * max_delay
}

/// Short-window WOLA lane plus exact stereo alignment delay line for `SpectralDualRes`.
pub(super) struct DualRes<'a> {
    short: WolaLane<'a>,
    delay: &'a mut [f32],
    max_delay: usize,
    delay_len: usize,
    delay_pos: usize,
}

impl<'a> DualRes<'a> {
    pub(super) fn prepare(fs: f64, max_n: usize, initial_n: usize, memory: &mut &'a mut [f32]) -> Option<Self> {
        let max_short = max_n / 4;
        let max_delay = 3 * max_n / 4;
        if memory.len() < workspace_len(max_n) || initial_n > max_n {
            return None;
        }
        let short = WolaLane::prepare(fs, max_short, initial_n / 4, memory)?;
        let delay = take(memory, 2 * max_delay);
        Some(Self {
            short,
            delay,
            max_delay,
            delay_len: 3 * initial_n / 4,
            delay_pos: 0,
        })
    }

    #[inline]
    pub(super) fn short_hop(&self) -> usize {
        self.short.hop()
    }

    /// Reconfigures short lane to `n_long / 4` and alignment delay to `3 * n_long / 4`.
    pub(super) fn reconfigure(&mut self, n_long: usize) {
        self.short.reconfigure(n_long / 4);
        self.delay_len = (3 * n_long / 4).min(self.max_delay);
        self.delay.fill(0.0);
        self.delay_pos = 0;
    }

    pub(super) fn set_crossovers(&mut self, crossovers: [f32; 2]) {
        self.short.set_crossovers(crossovers);
    }

    pub(super) fn reset(&mut self) {
        self.short.reset();
        self.delay.fill(0.0);
        self.delay_pos = 0;
    }

    pub(super) fn copy_from(&mut self, other: &DualRes<'_>) {
        self.short.copy_from(&other.short);
        self.delay_len = other.delay_len;
        self.delay_pos = other.delay_pos;
        let len = self.delay.len().min(other.delay.len());
        self.delay[..len].copy_from_slice(&other.delay[..len]);
    }

    /// Processes a stereo block through parallel long + delayed short WOLA frames.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn process_block(
        &mut self,
        long: &mut WolaLane<'_>,
        fft: &dyn FftEngine,
        bands: &[CompressorBand; 3],
        long_how: Ballistics,
        short_how: Ballistics,
        states: &mut BandStates,
        left: &mut [f32],
        right: &mut [f32],
    ) {
        let dlen = self.delay_len;
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (in_l, in_r) = (*l, *r);

            // Long branch (N, H = N/4, latency = N): low and mid compression, high passes at 1.0.
            let (mut long_l, mut long_r) = (in_l, in_r);
            if long.exchange(&mut long_l, &mut long_r) {
                long.analyze(fft);
                let p = long.measure_tight_bands();
                let g_low = step_band(&bands[0], p[0], &mut states.power[0], &mut states.gain[0], long_how);
                let g_mid = step_band(&bands[1], p[1], &mut states.power[1], &mut states.gain[1], long_how);
                long.synthesize_bands(fft, [g_low, g_mid, 1.0]);
            }

            // Short branch (N/4, H = N/16, latency = N/4): high-band differential gain at 4x rate.
            let (mut short_l, mut short_r) = (in_l, in_r);
            if self.short.exchange(&mut short_l, &mut short_r) {
                self.short.analyze(fft);
                let p_high = self.short.measure_high_band();
                let g_high = step_band(&bands[2], p_high, &mut states.power[2], &mut states.gain[2], short_how);
                self.short.synthesize_high_diff(fft, g_high - 1.0);
            }

            // Exact 3N/4 stereo delay line aligning short branch to latency N.
            let mut del_l = short_l;
            let mut del_r = short_r;
            if dlen > 0 {
                if let Some(slot) = self.delay.get_mut(self.delay_pos) {
                    del_l = *slot;
                    *slot = short_l;
                }
                if let Some(slot) = self.delay.get_mut(dlen + self.delay_pos) {
                    del_r = *slot;
                    *slot = short_r;
                }
                self.delay_pos += 1;
                if self.delay_pos >= dlen {
                    self.delay_pos = 0;
                }
            }

            *l = long_l + del_l;
            *r = long_r + del_r;
        }
    }
}
