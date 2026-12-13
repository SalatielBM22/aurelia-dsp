// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: Jatin Chowdhury / Chowdhury DSP (chowdsp_utils TPT/SVF topology, BSD-3-Clause)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zavalishin TPT state-variable filter, stereo.

use core::f64::consts::PI;

use super::{EqMode, all_finite};
use crate::simd::flush_denormal;

#[derive(Clone, Copy, Debug)]
pub struct TptSvfStereo {
    mode: EqMode,
    a1: f32,
    a2: f32,
    a3: f32,
    m0: f32,
    m1: f32,
    m2: f32,
    ic1eq_l: f32,
    ic2eq_l: f32,
    ic1eq_r: f32,
    ic2eq_r: f32,
}

impl Default for TptSvfStereo {
    fn default() -> Self {
        Self {
            mode: EqMode::Bypass,
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            m0: 1.0,
            m1: 0.0,
            m2: 0.0,
            ic1eq_l: 0.0,
            ic2eq_l: 0.0,
            ic1eq_r: 0.0,
            ic2eq_r: 0.0,
        }
    }
}

impl TptSvfStereo {
    /// A call with a non-finite argument is ignored.
    pub fn set_params(&mut self, fs: f64, mode: EqMode, freq_hz: f64, q: f64, gain_db: f64) {
        if mode != EqMode::Bypass && !all_finite(&[fs, freq_hz, q, gain_db]) {
            return;
        }
        self.mode = mode;
        if mode == EqMode::Bypass {
            self.m0 = 1.0;
            self.m1 = 0.0;
            self.m2 = 0.0;
            return;
        }
        let fs = fs.max(8_000.0);
        let fc = freq_hz.clamp(10.0, fs * 0.49);
        let q = q.clamp(0.1, 24.0);
        let a_amp = libm::pow(10.0, gain_db / 40.0);

        let g0 = libm::tan(PI * fc / fs);
        if mode == EqMode::Allpass1 {
            // One TPT one-pole, H = 2 LP - 1; only `a1` (= g / (1 + g)) is used.
            self.a1 = (g0 / (1.0 + g0)) as f32;
            return;
        }
        let (g, k, m0, m1, m2) = match mode {
            EqMode::Lowpass => (g0, 1.0 / q, 0.0, 0.0, 1.0),
            EqMode::Highpass => (g0, 1.0 / q, 1.0, -1.0 / q, -1.0),
            EqMode::BandpassSkirt => (g0, 1.0 / q, 0.0, 1.0, 0.0),
            EqMode::BandpassPeak => (g0, 1.0 / q, 0.0, 1.0 / q, 0.0),
            EqMode::Notch => (g0, 1.0 / q, 1.0, -1.0 / q, 0.0),
            EqMode::Allpass => (g0, 1.0 / q, 1.0, -2.0 / q, 0.0),
            EqMode::Peak => {
                let k = 1.0 / (q * a_amp);
                (g0, k, 1.0, k * (a_amp * a_amp - 1.0), 0.0)
            }
            EqMode::LowShelf => {
                let g = g0 / libm::sqrt(a_amp);
                let k = 1.0 / q;
                (g, k, 1.0, k * (a_amp - 1.0), a_amp * a_amp - 1.0)
            }
            EqMode::HighShelf => {
                let g = g0 * libm::sqrt(a_amp);
                let k = 1.0 / q;
                (g, k, a_amp * a_amp, k * (1.0 - a_amp) * a_amp, 1.0 - a_amp * a_amp)
            }
            EqMode::TiltShelf => {
                let g = g0 * libm::sqrt(a_amp);
                let k = 1.0 / q;
                let inv = 1.0 / a_amp;
                (g, k, a_amp, k * (1.0 - a_amp), inv * (1.0 - a_amp * a_amp))
            }
            EqMode::Allpass1 | EqMode::Bypass => (0.0, 1.0, 1.0, 0.0, 0.0),
        };

        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        self.a1 = a1 as f32;
        self.a2 = a2 as f32;
        self.a3 = a3 as f32;
        self.m0 = m0 as f32;
        self.m1 = m1 as f32;
        self.m2 = m2 as f32;
    }

    pub fn reset(&mut self) {
        self.ic1eq_l = 0.0;
        self.ic2eq_l = 0.0;
        self.ic1eq_r = 0.0;
        self.ic2eq_r = 0.0;
    }

    #[inline]
    pub fn process_sample(&mut self, xl: f32, xr: f32) -> (f32, f32) {
        if self.mode == EqMode::Bypass {
            return (xl, xr);
        }
        if self.mode == EqMode::Allpass1 {
            let one_pole = |x: f32, g: f32, state: &mut f32| {
                let v = (x - *state) * g;
                let lp = v + *state;
                *state = flush_denormal(lp + v);
                2.0 * lp - x
            };
            return (
                one_pole(xl, self.a1, &mut self.ic1eq_l),
                one_pole(xr, self.a1, &mut self.ic1eq_r),
            );
        }
        let v3_l = xl - self.ic2eq_l;
        let v1_l = self.a1 * self.ic1eq_l + self.a2 * v3_l;
        let v2_l = self.ic2eq_l + self.a2 * self.ic1eq_l + self.a3 * v3_l;
        self.ic1eq_l = flush_denormal(2.0 * v1_l - self.ic1eq_l);
        self.ic2eq_l = flush_denormal(2.0 * v2_l - self.ic2eq_l);
        let yl = self.m0 * xl + self.m1 * v1_l + self.m2 * v2_l;

        let v3_r = xr - self.ic2eq_r;
        let v1_r = self.a1 * self.ic1eq_r + self.a2 * v3_r;
        let v2_r = self.ic2eq_r + self.a2 * self.ic1eq_r + self.a3 * v3_r;
        self.ic1eq_r = flush_denormal(2.0 * v1_r - self.ic1eq_r);
        self.ic2eq_r = flush_denormal(2.0 * v2_r - self.ic2eq_r);
        let yr = self.m0 * xr + self.m1 * v1_r + self.m2 * v2_r;
        (yl, yr)
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.mode == EqMode::Bypass {
            return;
        }
        let n = left.len().min(right.len());
        for i in 0..n {
            let (yl, yr) = self.process_sample(left[i], right[i]);
            left[i] = yl;
            right[i] = yr;
        }
    }
}
