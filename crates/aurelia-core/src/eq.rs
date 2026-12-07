// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: Jatin Chowdhury / Chowdhury DSP (chowdsp_utils TPT/SVF topology, BSD-3-Clause)
// SPDX-FileCopyrightText: 2016-2026 Dan Casarin / KFR (Butterworth Nth-order SOS pole placement, GPL-2.0-or-later)
// SPDX-FileCopyrightText: Robert Bristow-Johnson (Audio EQ Cookbook biquad formulas, public domain)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! **AureliaEq** Parametric & Crossover IIR Engine (`#![no_std]`, zero-alloc, `#![forbid(unsafe_code)]`).

use core::f64::consts::PI;

mod glide;

use crate::matched;
use crate::module::{DspModule, Param};
use crate::simd::{flush_denormal, flush_denormal_f64};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqMode {
    Bypass,
    Lowpass,
    Highpass,
    BandpassSkirt,
    BandpassPeak,
    Notch,
    Allpass,
    Allpass1,
    Peak,
    LowShelf,
    HighShelf,
    TiltShelf,
}

pub type SvfMode = EqMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterFamily {
    Butterworth,
    LinkwitzRiley,
    Bessel,
    /// `Peak`, `LowShelf` and `HighShelf` follow their analog curve up to Nyquist instead of the
    /// bilinear-transform (RBJ) one. Other modes behave as with `Butterworth`.
    Matched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum FilterOrder {
    Order2 = 2,
    Order4 = 4,
    Order6 = 6,
    Order8 = 8,
    Order10 = 10,
    Order12 = 12,
}

impl FilterOrder {
    #[inline]
    pub const fn sos_count(self) -> usize {
        (self as usize) / 2
    }

    #[inline]
    pub fn butterworth_q(self, k: usize) -> f64 {
        let n = self as usize as f64;
        let angle = ((2 * k + 1) as f64) * PI / (2.0 * n);
        0.5 / libm::cos(angle)
    }

    #[inline]
    pub fn bessel_section(self, k: usize) -> (f64, f64) {
        match self {
            Self::Order2 => (1.27201965, 0.57735027),
            Self::Order4 => match k {
                0 => (1.43017156, 0.52193458),
                _ => (1.60335752, 0.80553828),
            },
            _ => match k {
                0 => (1.60391913, 0.51031782),
                1 => (1.68916827, 0.61119455),
                _ => (1.90470761, 1.02331396),
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EqBand {
    pub enabled: bool,
    pub mode: EqMode,
    pub family: FilterFamily,
    pub freq_hz: f64,
    pub q: f64,
    pub gain_db: f64,
    pub order: FilterOrder,
}

impl Default for EqBand {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: EqMode::Peak,
            family: FilterFamily::Butterworth,
            freq_hz: 1000.0,
            q: core::f64::consts::FRAC_1_SQRT_2,
            gain_db: 0.0,
            order: FilterOrder::Order2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RbjBiquadStereo {
    mode: EqMode,
    // f64: in f32 a 20 Hz bell at 192 kHz lands 4 dB off target with noise at -35 dB.
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    s1_l: f64,
    s2_l: f64,
    s1_r: f64,
    s2_r: f64,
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

/// A NaN survives `clamp`, so parameter sets carrying one are refused as a whole.
fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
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
    pub fn process_sample(&mut self, xl: f32, xr: f32) -> (f32, f32) {
        if self.mode == EqMode::Bypass {
            return (xl, xr);
        }
        let (xl, xr) = (f64::from(xl), f64::from(xr));
        let yl = flush_denormal_f64(self.b0 * xl + self.s1_l);
        self.s1_l = flush_denormal_f64(self.b1 * xl - self.a1 * yl + self.s2_l);
        self.s2_l = flush_denormal_f64(self.b2 * xl - self.a2 * yl);

        let yr = flush_denormal_f64(self.b0 * xr + self.s1_r);
        self.s1_r = flush_denormal_f64(self.b1 * xr - self.a1 * yr + self.s2_r);
        self.s2_r = flush_denormal_f64(self.b2 * xr - self.a2 * yr);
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
                (
                    g,
                    k,
                    a_amp * a_amp,
                    k * (1.0 - a_amp) * a_amp,
                    1.0 - a_amp * a_amp,
                )
            }
            EqMode::TiltShelf => {
                let g = g0 * libm::sqrt(a_amp);
                let k = 1.0 / q;
                let inv = 1.0 / a_amp;
                (
                    g,
                    k,
                    a_amp,
                    k * (1.0 - a_amp),
                    inv * (1.0 - a_amp * a_amp),
                )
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

pub const MAX_EQ_BANDS: usize = 64;

#[derive(Clone, Copy)]
pub struct ParametricEqBank {
    bands: [RbjBiquadStereo; MAX_EQ_BANDS],
    active_bands: usize,
    glide: glide::Glide,
}

impl Default for ParametricEqBank {
    fn default() -> Self {
        Self::new()
    }
}

impl ParametricEqBank {
    pub const fn new() -> Self {
        Self {
            bands: [RbjBiquadStereo {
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
            }; MAX_EQ_BANDS],
            active_bands: 0,
            glide: glide::Glide::REST,
        }
    }

    pub fn set_band(
        &mut self,
        index: usize,
        fs: f64,
        mode: EqMode,
        freq_hz: f64,
        q: f64,
        gain_db: f64,
    ) {
        if index < MAX_EQ_BANDS {
            self.finish_glide();
            self.bands[index].set_params(fs, mode, freq_hz, q, gain_db);
            if mode != EqMode::Bypass && index + 1 > self.active_bands {
                self.active_bands = index + 1;
            }
        }
    }

    pub fn configure_bands(&mut self, fs: f64, eq_bands: &[EqBand]) -> usize {
        if !fs.is_finite() {
            return self.active_bands;
        }
        self.finish_glide();
        let mut idx = 0usize;
        for b in eq_bands {
            if !b.enabled || b.mode == EqMode::Bypass || !all_finite(&[b.freq_hz, b.q, b.gain_db]) {
                continue;
            }
            match b.mode {
                EqMode::Lowpass | EqMode::Highpass => match b.family {
                    FilterFamily::Butterworth | FilterFamily::Matched => {
                        let sections = b.order.sos_count();
                        for k in 0..sections {
                            if idx >= MAX_EQ_BANDS {
                                break;
                            }
                            let q_k = if sections == 1 {
                                b.q
                            } else {
                                b.order.butterworth_q(k)
                            };
                            self.bands[idx].set_params(fs, b.mode, b.freq_hz, q_k, 0.0);
                            idx += 1;
                        }
                    }
                    FilterFamily::LinkwitzRiley => {
                        let half_order = match b.order {
                            FilterOrder::Order2 | FilterOrder::Order4 => FilterOrder::Order2,
                            FilterOrder::Order6 | FilterOrder::Order8 => FilterOrder::Order4,
                            FilterOrder::Order10 | FilterOrder::Order12 => FilterOrder::Order6,
                        };
                        let half_sos = half_order.sos_count();
                        for _pass in 0..2 {
                            for k in 0..half_sos {
                                if idx >= MAX_EQ_BANDS {
                                    break;
                                }
                                let q_k = half_order.butterworth_q(k);
                                self.bands[idx].set_params(fs, b.mode, b.freq_hz, q_k, 0.0);
                                idx += 1;
                            }
                        }
                    }
                    FilterFamily::Bessel => {
                        let bessel_ord = match b.order {
                            FilterOrder::Order2 => FilterOrder::Order2,
                            FilterOrder::Order4 => FilterOrder::Order4,
                            _ => FilterOrder::Order6,
                        };
                        let sections = bessel_ord.sos_count();
                        // Prewarp once at the cutoff, then place every section relative to it;
                        // warping each section on its own moves the -3 dB point near Nyquist.
                        let fs_c = fs.max(8_000.0);
                        let warped = libm::tan(PI * b.freq_hz.clamp(10.0, fs_c * 0.49) / fs_c);
                        for k in 0..sections {
                            if idx >= MAX_EQ_BANDS {
                                break;
                            }
                            let (f_scale, q_k) = bessel_ord.bessel_section(k);
                            let warped_k = if b.mode == EqMode::Lowpass {
                                warped * f_scale
                            } else {
                                warped / f_scale
                            };
                            let fc_k = libm::atan(warped_k) * fs_c / PI;
                            self.bands[idx].set_params(fs, b.mode, fc_k, q_k, 0.0);
                            idx += 1;
                        }
                    }
                },
                _ => {
                    if idx < MAX_EQ_BANDS {
                        let section = &mut self.bands[idx];
                        if b.family == FilterFamily::Matched {
                            section.set_matched(fs, b.mode, b.freq_hz, b.q, b.gain_db);
                        } else {
                            section.set_params(fs, b.mode, b.freq_hz, b.q, b.gain_db);
                        }
                        idx += 1;
                    }
                }
            }
        }
        for s in &mut self.bands[idx..MAX_EQ_BANDS] {
            s.set_params(fs, EqMode::Bypass, 1000.0, 0.707, 0.0);
        }
        self.active_bands = idx;
        idx
    }

    /// Takes over the filters of a bank designed elsewhere (off the audio thread) and keeps the
    /// signal history, so that a band can be moved while audio runs.
    pub fn copy_coefficients_from(&mut self, design: &ParametricEqBank) {
        for (i, (mine, new)) in self.bands.iter_mut().zip(&design.bands).enumerate() {
            (mine.mode, mine.b0, mine.b1, mine.b2, mine.a1, mine.a2) =
                (new.mode, new.b0, new.b1, new.b2, new.a1, new.a2);
            // A section that was not running holds history from some earlier use.
            if i >= self.active_bands {
                mine.reset();
            }
        }
        self.active_bands = design.active_bands;
        self.glide.stop();
    }

    pub fn combined_response_at(&self, fs: f64, f_hz: f64) -> (f64, f64) {
        let mut re = 1.0f64;
        let mut im = 0.0f64;
        for s in &self.bands[..self.active_bands] {
            let (sr, si) = s.response_at(fs, f_hz);
            let nr = re * sr - im * si;
            let ni = re * si + im * sr;
            re = nr;
            im = ni;
        }
        (re, im)
    }

    pub fn combined_magnitude_at(&self, fs: f64, f_hz: f64) -> f64 {
        let (re, im) = self.combined_response_at(fs, f_hz);
        libm::sqrt((re * re + im * im).max(0.0))
    }

    #[inline]
    pub const fn active_sections(&self) -> usize {
        self.active_bands
    }

    pub fn reset(&mut self) {
        self.finish_glide();
        for b in &mut self.bands {
            b.reset();
        }
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        for b in &mut self.bands[..self.active_bands] {
            b.process_in_place(left, right);
        }
    }
}

impl ParametricEqBank {
    /// The bank has no scalar controls: it takes whole designs.
    pub const PARAMS: &'static [Param] = &[];
}

impl DspModule for ParametricEqBank {
    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.process_in_place(left, right);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

/// Saturating Q1.31 Direct Form I biquad. Coefficients share one binary point, chosen so the
/// largest fits in `i32` (the role of CMSIS-DSP `postShift`). Outputs are fed back as Q1.63 (the
/// CMSIS-DSP "32x64" form): feeding back rounded Q1.31 left zero-input limit cycles at -89 dBFS
/// for 20 Hz sections. The accumulator is `i128`.
#[derive(Clone, Copy, Default)]
pub struct BiquadQ31 {
    b0: i32,
    b1: i32,
    b2: i32,
    a1: i32,
    a2: i32,
    frac_bits: u32,
    x1: i32,
    x2: i32,
    y1: i64,
    y2: i64,
}

impl BiquadQ31 {
    pub fn from_f64_coeffs(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        let largest = [b0, b1, b2, a1, a2]
            .iter()
            .fold(0.0f64, |m, &v| m.max(libm::fabs(v)));
        let mut frac_bits = 30u32;
        while frac_bits > 0 && largest * (1u64 << frac_bits) as f64 > i32::MAX as f64 {
            frac_bits -= 1;
        }
        let quantize = |v: f64| -> i32 {
            (libm::round(v * (1u64 << frac_bits) as f64) as i64)
                .clamp(i32::MIN as i64, i32::MAX as i64) as i32
        };
        Self {
            b0: quantize(b0),
            b1: quantize(b1),
            b2: quantize(b2),
            a1: quantize(-a1),
            a2: quantize(-a2),
            frac_bits,
            x1: 0,
            x2: 0,
            y1: 0,
            y2: 0,
        }
    }

    #[inline]
    pub fn process_sample(&mut self, x: i32) -> i32 {
        let forward = |c: i32, v: i32| i128::from(i64::from(c) * i64::from(v));
        // c * y with y in Q1.63, as two 32 x 32 products.
        let back = |c: i32, y: i64| {
            (i128::from(i64::from(c) * (y >> 32)) << 32) + i128::from(i64::from(c) * (y & 0xffff_ffff))
        };
        let numerator = forward(self.b0, x) + forward(self.b1, self.x1) + forward(self.b2, self.x2);
        let acc = (numerator << 32) + back(self.a1, self.y1) + back(self.a2, self.y2);
        let half = (1i128 << self.frac_bits) >> 1;
        let y = ((acc + half) >> self.frac_bits)
            .clamp(i128::from(i32::MIN) << 32, i128::from(i32::MAX) << 32) as i64;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        ((y + (1 << 31)) >> 32) as i32
    }
}
