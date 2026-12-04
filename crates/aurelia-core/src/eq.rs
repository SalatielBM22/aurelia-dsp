// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: Jatin Chowdhury / Chowdhury DSP (chowdsp_utils TPT/SVF topology, BSD-3-Clause)
// SPDX-FileCopyrightText: 2016-2026 Dan Casarin / KFR (Butterworth Nth-order SOS cascade concept, GPL-2.0-or-later)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! FabFilter Pro-Q style Parametric EQ Engine (`#![no_std]`, zero-alloc, `#![forbid(unsafe_code)]`).
//!
//! - **Zavalishin TPT/SVF** (Cytomic / `chowdsp_utils`): unconditionally stable under real-time modulation.
//! - **Up to 12th-order (72 dB/oct) Minimum-Phase IIR** (`Order2`..=`Order12`) realized as cascaded
//!   Butterworth Second-Order Sections (SOS) via exact pole angles `theta_k = (2k+1) * pi / (2N)`.
//! - **Saturating Q1.31 Biquad** (`BiquadQ31`) for 32-bit fixed-point audio paths.

use core::f64::consts::PI;

use crate::simd::{flush_denormal, q31_add, q31_mul};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvfMode {
    Bypass,
    Lowpass,
    Highpass,
    Bandpass,
    Notch,
    Peak,
    LowShelf,
    HighShelf,
    Allpass,
}

/// Filter slope/order for LowCut / HighCut bands (up to 12th order = 72 dB/oct, 6 cascaded SOS).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum FilterOrder {
    Order2 = 2,   // 12 dB/oct (1 SOS)
    Order4 = 4,   // 24 dB/oct (2 SOS)
    Order6 = 6,   // 36 dB/oct (3 SOS)
    Order8 = 8,   // 48 dB/oct (4 SOS)
    Order10 = 10, // 60 dB/oct (5 SOS)
    Order12 = 12, // 72 dB/oct (6 SOS)
}

impl FilterOrder {
    #[inline]
    pub const fn sos_count(self) -> usize {
        (self as usize) / 2
    }

    /// Exact Butterworth Q factor for section `k` (`0..sos_count()`) of an even `N`-th order filter.
    #[inline]
    pub fn butterworth_q(self, k: usize) -> f64 {
        let n = self as usize as f64;
        let angle = ((2 * k + 1) as f64) * PI / (2.0 * n);
        0.5 / libm::cos(angle)
    }
}

/// High-level FabFilter Pro-Q style parametric band specification (shared by IIR and FIR designers).
#[derive(Clone, Copy, Debug)]
pub struct ProQBand {
    pub enabled: bool,
    pub mode: SvfMode,
    pub freq_hz: f64,
    pub q: f64,
    pub gain_db: f64,
    /// Used for `Lowpass` / `Highpass` (up to 12th order = 72 dB/oct). Ignored for 2nd-order Bell/Shelf.
    pub order: FilterOrder,
}

impl Default for ProQBand {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: SvfMode::Peak,
            freq_hz: 1000.0,
            q: 0.70710678,
            gain_db: 0.0,
            order: FilterOrder::Order2,
        }
    }
}

/// Stereo 2nd-order TPT / Zero-Delay-Feedback State Variable Filter (Cytomic / Zavalishin).
#[derive(Clone, Copy, Debug)]
pub struct TptSvfStereo {
    mode: SvfMode,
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
            mode: SvfMode::Bypass,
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
    /// Updates filter coefficients without clearing integrator states (glitch-free modulation).
    pub fn set_params(&mut self, fs: f64, mode: SvfMode, freq_hz: f64, q: f64, gain_db: f64) {
        self.mode = mode;
        if mode == SvfMode::Bypass {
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
        let (g, k, m0, m1, m2) = match mode {
            SvfMode::Lowpass => (g0, 1.0 / q, 0.0, 0.0, 1.0),
            SvfMode::Highpass => (g0, 1.0 / q, 1.0, -1.0 / q, -1.0),
            SvfMode::Bandpass => (g0, 1.0 / q, 0.0, 1.0, 0.0),
            SvfMode::Notch => (g0, 1.0 / q, 1.0, -1.0 / q, 0.0),
            SvfMode::Allpass => (g0, 1.0 / q, 1.0, -2.0 / q, 0.0),
            SvfMode::Peak => {
                let k = 1.0 / (q * a_amp);
                (g0, k, 1.0, k * (a_amp * a_amp - 1.0), 0.0)
            }
            SvfMode::LowShelf => {
                let g = g0 / libm::sqrt(a_amp);
                let k = 1.0 / q;
                (g, k, 1.0, k * (a_amp - 1.0), a_amp * a_amp - 1.0)
            }
            SvfMode::HighShelf => {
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
            SvfMode::Bypass => (0.0, 1.0, 1.0, 0.0, 0.0),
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

    /// Evaluates the exact squared magnitude `|H(e^{j*w})|^2` of this TPT/SVF section at frequency `f_hz`.
    /// Used by the Linear-Phase and Minimum-Phase FIR designers so FIR matches IIR magnitude exactly.
    pub fn mag_squared_at(&self, fs: f64, f_hz: f64) -> f64 {
        if self.mode == SvfMode::Bypass {
            return 1.0;
        }
        let w = 2.0 * PI * (f_hz / fs);
        let t = libm::tan((w * 0.5).clamp(0.0, PI * 0.4999));
        let a1 = self.a1 as f64;
        let a2 = self.a2 as f64;
        let a3 = self.a3 as f64;
        let m0 = self.m0 as f64;
        let m1 = self.m1 as f64;
        let m2 = self.m2 as f64;
        let _ = t;
        let g = a2 / a1.max(1e-12);
        let k = (1.0 / a1.max(1e-12) - 1.0 - g * g) / g.max(1e-12);
        let denom_0 = 1.0 + g * (g + k);
        let da1 = (2.0 * (g * g - 1.0)) / denom_0;
        let da2 = (1.0 - g * k + g * g) / denom_0;
        let b0 = m0 + m1 * a2 + m2 * a3;
        let b1 = m0 * da1 + 2.0 * m2 * a3;
        let b2 = m0 * da2 - m1 * a2 + m2 * a3;

        let c1 = libm::cos(w);
        let s1 = -libm::sin(w);
        let c2 = c1 * c1 - s1 * s1;
        let s2 = 2.0 * c1 * s1;

        let num_re = b0 + b1 * c1 + b2 * c2;
        let num_im = b1 * s1 + b2 * s2;
        let den_re = 1.0 + da1 * c1 + da2 * c2;
        let den_im = da1 * s1 + da2 * s2;
        let den2 = (den_re * den_re + den_im * den_im).max(1e-24);
        (num_re * num_re + num_im * num_im) / den2
    }

    pub fn reset(&mut self) {
        self.ic1eq_l = 0.0;
        self.ic2eq_l = 0.0;
        self.ic1eq_r = 0.0;
        self.ic2eq_r = 0.0;
    }

    #[inline]
    pub fn process_sample(&mut self, xl: f32, xr: f32) -> (f32, f32) {
        if self.mode == SvfMode::Bypass {
            return (xl, xr);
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
        if self.mode == SvfMode::Bypass {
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

/// Maximum number of cascaded 2nd-order TPT/SVF sections (64 sections = e.g. 24 bells + 6× 12th-order cuts).
pub const MAX_EQ_BANDS: usize = 64;

#[derive(Clone, Copy)]
pub struct ParametricEqBank {
    bands: [TptSvfStereo; MAX_EQ_BANDS],
    active_bands: usize,
}

impl Default for ParametricEqBank {
    fn default() -> Self {
        Self::new()
    }
}

impl ParametricEqBank {
    pub const fn new() -> Self {
        Self {
            bands: [TptSvfStereo {
                mode: SvfMode::Bypass,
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
            }; MAX_EQ_BANDS],
            active_bands: 0,
        }
    }

    pub fn set_band(
        &mut self,
        index: usize,
        fs: f64,
        mode: SvfMode,
        freq_hz: f64,
        q: f64,
        gain_db: f64,
    ) {
        if index < MAX_EQ_BANDS {
            self.bands[index].set_params(fs, mode, freq_hz, q, gain_db);
            if mode != SvfMode::Bypass && index + 1 > self.active_bands {
                self.active_bands = index + 1;
            }
        }
    }

    /// Compiles a slice of high-level [`ProQBand`]s (including up to 12th-order Butterworth LowCut/HighCut)
    /// into cascaded zero-latency TPT/SVF sections. Returns the total number of active SOS sections.
    pub fn configure_proq(&mut self, fs: f64, proq_bands: &[ProQBand]) -> usize {
        let mut idx = 0usize;
        for b in proq_bands {
            if !b.enabled || b.mode == SvfMode::Bypass {
                continue;
            }
            match b.mode {
                SvfMode::Lowpass | SvfMode::Highpass => {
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
                _ => {
                    if idx < MAX_EQ_BANDS {
                        self.bands[idx].set_params(fs, b.mode, b.freq_hz, b.q, b.gain_db);
                        idx += 1;
                    }
                }
            }
        }
        for s in &mut self.bands[idx..MAX_EQ_BANDS] {
            s.set_params(fs, SvfMode::Bypass, 1000.0, 0.707, 0.0);
        }
        self.active_bands = idx;
        idx
    }

    /// Evaluates the exact combined magnitude `|H(f)|` of all active SOS sections at `f_hz`.
    pub fn combined_magnitude_at(&self, fs: f64, f_hz: f64) -> f64 {
        let mut mag2 = 1.0f64;
        for s in &self.bands[..self.active_bands] {
            mag2 *= s.mag_squared_at(fs, f_hz);
        }
        libm::sqrt(mag2.max(0.0))
    }

    #[inline]
    pub const fn active_sections(&self) -> usize {
        self.active_bands
    }

    pub fn reset(&mut self) {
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

/// Saturating Q1.31 Direct-Form-I Biquad (`i32` state, `i64` accumulator, Q2.30 coeffs).
#[derive(Clone, Copy, Default)]
pub struct BiquadQ31 {
    b0: i32,
    b1: i32,
    b2: i32,
    a1: i32,
    a2: i32,
    x1: i32,
    x2: i32,
    y1: i32,
    y2: i32,
}

impl BiquadQ31 {
    pub fn from_f64_coeffs(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        let to_q30 = |v: f64| -> i32 {
            (libm::round(v * 1_073_741_824.0) as i64)
                .clamp(i32::MIN as i64, i32::MAX as i64) as i32
        };
        Self {
            b0: to_q30(b0),
            b1: to_q30(b1),
            b2: to_q30(b2),
            a1: to_q30(-a1),
            a2: to_q30(-a2),
            x1: 0,
            x2: 0,
            y1: 0,
            y2: 0,
        }
    }

    #[inline]
    pub fn process_sample(&mut self, x: i32) -> i32 {
        let mut acc: i64 = 0;
        acc += (self.b0 as i64) * (x as i64);
        acc += (self.b1 as i64) * (self.x1 as i64);
        acc += (self.b2 as i64) * (self.x2 as i64);
        acc += (self.a1 as i64) * (self.y1 as i64);
        acc += (self.a2 as i64) * (self.y2 as i64);
        let y = ((acc + (1i64 << 29)) >> 30).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        let _ = (q31_mul, q31_add);
        y
    }
}
