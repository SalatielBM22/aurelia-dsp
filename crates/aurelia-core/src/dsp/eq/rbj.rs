// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: Robert Bristow-Johnson (Audio EQ Cookbook biquad formulas, public domain)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! RBJ cookbook biquad, stereo, in `f64`.

use core::f64::consts::PI;

use super::{EqMode, all_finite, matched};
use crate::simd::flush_denormal_f64;

#[derive(Clone, Copy, Debug)]
pub struct RbjBiquadStereo {
    pub(super) mode: EqMode,
    // f64: in f32 a 20 Hz bell at 192 kHz lands 4 dB off target with noise at -35 dB.
    pub(super) b0: f64,
    pub(super) b1: f64,
    pub(super) b2: f64,
    pub(super) a1: f64,
    pub(super) a2: f64,
    pub(super) s1_l: f64,
    pub(super) s2_l: f64,
    pub(super) s1_r: f64,
    pub(super) s2_r: f64,
}

impl Default for RbjBiquadStereo {
    fn default() -> Self {
        Self {
            mode: EqMode::Bypass,
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            s1_l: 0.0,
            s2_l: 0.0,
            s1_r: 0.0,
            s2_r: 0.0,
        }
    }
}

impl RbjBiquadStereo {
    /// A call with a non-finite argument is ignored.
    pub fn set_params(&mut self, fs: f64, mode: EqMode, freq_hz: f64, q: f64, gain_db: f64) {
        if mode != EqMode::Bypass && !all_finite(&[fs, freq_hz, q, gain_db]) {
            return;
        }
        self.mode = mode;
        if mode == EqMode::Bypass {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let fs = fs.max(8_000.0);
        let fc = freq_hz.clamp(10.0, fs * 0.49);
        let q = q.clamp(0.1, 24.0);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);
        let a_amp = libm::pow(10.0, gain_db / 40.0);

        let (b0, b1, b2, a0, a1, a2) = match mode {
            EqMode::Lowpass => (
                (1.0 - cos_w0) * 0.5,
                1.0 - cos_w0,
                (1.0 - cos_w0) * 0.5,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            EqMode::Highpass => (
                (1.0 + cos_w0) * 0.5,
                -(1.0 + cos_w0),
                (1.0 + cos_w0) * 0.5,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            EqMode::BandpassSkirt => (
                sin_w0 * 0.5,
                0.0,
                -sin_w0 * 0.5,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            EqMode::BandpassPeak => (alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha),
            EqMode::Notch => (1.0, -2.0 * cos_w0, 1.0, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha),
            EqMode::Allpass => (
                1.0 - alpha,
                -2.0 * cos_w0,
                1.0 + alpha,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            EqMode::Allpass1 => {
                let t = libm::tan(PI * fc / fs);
                let c = (t - 1.0) / (t + 1.0);
                (c, 1.0, 0.0, 1.0, c, 0.0)
            }
            EqMode::Peak => (
                1.0 + alpha * a_amp,
                -2.0 * cos_w0,
                1.0 - alpha * a_amp,
                1.0 + alpha / a_amp,
                -2.0 * cos_w0,
                1.0 - alpha / a_amp,
            ),
            EqMode::LowShelf => {
                let two_sqrt_a_alpha = 2.0 * libm::sqrt(a_amp) * alpha;
                (
                    a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha),
                    2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0),
                    a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha),
                    (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha,
                    -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0),
                    (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha,
                )
            }
            EqMode::HighShelf => {
                let two_sqrt_a_alpha = 2.0 * libm::sqrt(a_amp) * alpha;
                (
                    a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha),
                    -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0),
                    a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha),
                    (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha,
                    2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0),
                    (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha,
                )
            }
            EqMode::TiltShelf => {
                let two_sqrt_a_alpha = 2.0 * libm::sqrt(a_amp) * alpha;
                let inv_a = 1.0 / a_amp;
                (
                    inv_a * a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha),
                    inv_a * (-2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)),
                    inv_a * a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha),
                    (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha,
                    2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0),
                    (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha,
                )
            }
            EqMode::Bypass => (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        };

        let inv_a0 = 1.0 / a0;
        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b2 * inv_a0;
        self.a1 = a1 * inv_a0;
        self.a2 = a2 * inv_a0;
    }

    /// [`Self::set_params`] with the analog-matched design for bells and shelves.
    pub fn set_matched(&mut self, fs: f64, mode: EqMode, freq_hz: f64, q: f64, gain_db: f64) {
        if mode != EqMode::Bypass && !all_finite(&[fs, freq_hz, q, gain_db]) {
            return;
        }
        let fs_c = fs.max(8_000.0);
        let w0 = 2.0 * PI * freq_hz.clamp(10.0, fs_c * 0.49) / fs_c;
        let Some([b0, b1, b2, a1, a2]) = matched::design(mode, w0, q.clamp(0.1, 24.0), gain_db) else {
            self.set_params(fs, mode, freq_hz, q, gain_db);
            return;
        };
        self.mode = mode;
        (self.b0, self.b1, self.b2, self.a1, self.a2) = (b0, b1, b2, a1, a2);
    }

    pub fn response_at(&self, fs: f64, f_hz: f64) -> (f64, f64) {
        if self.mode == EqMode::Bypass {
            return (1.0, 0.0);
        }
        let w = 2.0 * PI * (f_hz / fs);
        let c1 = libm::cos(w);
        let s1 = -libm::sin(w);
        let c2 = c1 * c1 - s1 * s1;
        let s2 = 2.0 * c1 * s1;

        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = self.b1 * s1 + self.b2 * s2;
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = self.a1 * s1 + self.a2 * s2;
        let d2 = (dr * dr + di * di).max(1e-24);
        ((nr * dr + ni * di) / d2, (ni * dr - nr * di) / d2)
    }

    pub fn mag_squared_at(&self, fs: f64, f_hz: f64) -> f64 {
        let (re, im) = self.response_at(fs, f_hz);
        re * re + im * im
    }

    pub fn reset(&mut self) {
        self.s1_l = 0.0;
        self.s2_l = 0.0;
        self.s1_r = 0.0;
        self.s2_r = 0.0;
    }

    #[inline]
    pub fn process_sample_f64(&mut self, xl: f64, xr: f64) -> (f64, f64) {
        if self.mode == EqMode::Bypass {
            return (xl, xr);
        }
        let yl = flush_denormal_f64(self.b0 * xl + self.s1_l);
        self.s1_l = flush_denormal_f64(self.b1 * xl - self.a1 * yl + self.s2_l);
        self.s2_l = flush_denormal_f64(self.b2 * xl - self.a2 * yl);

        let yr = flush_denormal_f64(self.b0 * xr + self.s1_r);
        self.s1_r = flush_denormal_f64(self.b1 * xr - self.a1 * yr + self.s2_r);
        self.s2_r = flush_denormal_f64(self.b2 * xr - self.a2 * yr);
        (yl, yr)
    }

    #[inline]
    pub fn process_sample(&mut self, xl: f32, xr: f32) -> (f32, f32) {
        let (yl, yr) = self.process_sample_f64(f64::from(xl), f64::from(xr));
        (yl as f32, yr as f32)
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
