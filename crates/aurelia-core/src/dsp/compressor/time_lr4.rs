// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-latency 3-band Linkwitz-Riley 4th-order (`LR4`, 24 dB/oct) crossover bank with mandatory
//! 2nd-order All-Pass (`AP2`) phase alignment on the low band, computed entirely in `f64` via
//! [`RbjBiquadStereo`].
//!
//! Algebraic identity at every frequency $\omega \in [0, \pi]$:
//! $$H_{\text{LR4,LP}}(z; f_2) + H_{\text{LR4,HP}}(z; f_2) \equiv H_{\text{AP2}}(z; f_2, Q = 1/\sqrt{2})$$
//! Passing `low_raw = LR4_LP(f1)` through `AP2(f2)` aligns all three bands so that at unity gain
//! (`1:1`, `0 dB` makeup):
//! $$\text{low} + \text{mid} + \text{high} = H_{\text{AP2}}(z; f_2) \cdot H_{\text{AP2}}(z; f_1) \cdot X(z),$$
//! giving a strictly unit-magnitude (`0.000 dB`) all-pass sum from DC to Nyquist across 44.1–192 kHz.

use core::f64::consts::FRAC_1_SQRT_2;

use crate::dsp::eq::{EqMode, RbjBiquadStereo};

/// Parallel 3-band LR4 + AP2 stereo crossover network running in `f64`.
#[derive(Clone, Copy)]
pub(super) struct TimeLr4Bank {
    low_lp: [RbjBiquadStereo; 2],
    low_ap: RbjBiquadStereo,
    mid_high_hp: [RbjBiquadStereo; 2],
    mid_lp: [RbjBiquadStereo; 2],
    high_hp: [RbjBiquadStereo; 2],
}

impl TimeLr4Bank {
    pub(super) fn new(fs: f64, low_hz: f32, high_hz: f32) -> Self {
        let mut bank = Self {
            low_lp: [RbjBiquadStereo::default(); 2],
            low_ap: RbjBiquadStereo::default(),
            mid_high_hp: [RbjBiquadStereo::default(); 2],
            mid_lp: [RbjBiquadStereo::default(); 2],
            high_hp: [RbjBiquadStereo::default(); 2],
        };
        bank.set_crossovers(fs, low_hz, high_hz);
        bank
    }

    /// Updates all 9 `f64` biquad sections for `(low_hz, high_hz)` while preserving filter state
    /// so smoothed crossover drags stay click-free.
    pub(super) fn set_crossovers(&mut self, fs: f64, low_hz: f32, high_hz: f32) {
        let f1 = f64::from(low_hz);
        let f2 = f64::from(high_hz);
        for bq in &mut self.low_lp {
            bq.set_params(fs, EqMode::Lowpass, f1, FRAC_1_SQRT_2, 0.0);
        }
        self.low_ap.set_params(fs, EqMode::Allpass, f2, FRAC_1_SQRT_2, 0.0);
        for bq in &mut self.mid_high_hp {
            bq.set_params(fs, EqMode::Highpass, f1, FRAC_1_SQRT_2, 0.0);
        }
        for bq in &mut self.mid_lp {
            bq.set_params(fs, EqMode::Lowpass, f2, FRAC_1_SQRT_2, 0.0);
        }
        for bq in &mut self.high_hp {
            bq.set_params(fs, EqMode::Highpass, f2, FRAC_1_SQRT_2, 0.0);
        }
    }

    pub(super) fn reset(&mut self) {
        for bq in &mut self.low_lp {
            bq.reset();
        }
        self.low_ap.reset();
        for bq in &mut self.mid_high_hp {
            bq.reset();
        }
        for bq in &mut self.mid_lp {
            bq.reset();
        }
        for bq in &mut self.high_hp {
            bq.reset();
        }
    }

    /// Splits one stereo sample `(xl, xr)` in full `f64` precision into `[[low_l, low_r], [mid_l, mid_r], [high_l, high_r]]`.
    #[inline]
    pub(super) fn split_sample(&mut self, xl: f32, xr: f32) -> [[f32; 2]; 3] {
        let (x0_l, x0_r) = (f64::from(xl), f64::from(xr));

        // Low branch: LR4_LP(f1) -> AP2(f2).
        let (l1, r1) = self.low_lp[0].process_sample_f64(x0_l, x0_r);
        let (l2, r2) = self.low_lp[1].process_sample_f64(l1, r1);
        let (low_l, low_r) = self.low_ap.process_sample_f64(l2, r2);

        // Mid+High branch: LR4_HP(f1) -> parallel LR4_LP(f2) and LR4_HP(f2).
        let (mh1_l, mh1_r) = self.mid_high_hp[0].process_sample_f64(x0_l, x0_r);
        let (mh_l, mh_r) = self.mid_high_hp[1].process_sample_f64(mh1_l, mh1_r);

        let (m1_l, m1_r) = self.mid_lp[0].process_sample_f64(mh_l, mh_r);
        let (mid_l, mid_r) = self.mid_lp[1].process_sample_f64(m1_l, m1_r);

        let (h1_l, h1_r) = self.high_hp[0].process_sample_f64(mh_l, mh_r);
        let (high_l, high_r) = self.high_hp[1].process_sample_f64(h1_l, h1_r);

        [
            [low_l as f32, low_r as f32],
            [mid_l as f32, mid_r as f32],
            [high_l as f32, high_r as f32],
        ]
    }

    /// Evaluates the exact complex frequency response `(re, im)` of `[low, mid, high]` at `f_hz`.
    pub(super) fn band_responses_at(&self, fs: f64, f_hz: f64) -> [(f64, f64); 3] {
        let cmul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        let low_lp = cmul(
            self.low_lp[0].response_at(fs, f_hz),
            self.low_lp[1].response_at(fs, f_hz),
        );
        let low = cmul(low_lp, self.low_ap.response_at(fs, f_hz));
        let mh = cmul(
            self.mid_high_hp[0].response_at(fs, f_hz),
            self.mid_high_hp[1].response_at(fs, f_hz),
        );
        let mid_lp = cmul(
            self.mid_lp[0].response_at(fs, f_hz),
            self.mid_lp[1].response_at(fs, f_hz),
        );
        let high_hp = cmul(
            self.high_hp[0].response_at(fs, f_hz),
            self.high_hp[1].response_at(fs, f_hz),
        );
        [low, cmul(mh, mid_lp), cmul(mh, high_hp)]
    }
}
