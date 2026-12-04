// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2016-2026 Dan Casarin / KFR (Kaiser & Blackman-Harris window design, GPL-2.0-or-later)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! FabFilter Pro-Q style Parametric EQ FIR Designer (Linear-Phase & Minimum-Phase)
//! with KFR-grade Kaiser (Bessel `I_0`) and 4-term Blackman-Harris windowing,
//! powered by `zldsp-fft::Rfft<f32>` (`#![forbid(unsafe_code)]`).

use core::f64::consts::PI;

use aurelia_core::eq::{ParametricEqBank, ProQBand};
use aurelia_core::simd::{detect_level, scale_in_place};
use zldsp_fft::Rfft;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProQPhaseMode {
    ZeroLatencyIir,
    MinimumPhaseFir,
    LinearPhaseFir,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FirWindow {
    Kaiser { beta: f64 },
    BlackmanHarris4,
}

impl FirWindow {
    pub fn kaiser_from_attenuation_db(atten_db: f64) -> Self {
        let a = atten_db.max(21.0);
        let beta = if a > 50.0 {
            0.1102 * (a - 8.7)
        } else {
            0.5842 * libm::pow(a - 21.0, 0.4) + 0.07886 * (a - 21.0)
        };
        Self::Kaiser { beta }
    }

    #[inline]
    pub fn eval(self, u: f64) -> f64 {
        let u = u.clamp(-1.0, 1.0);
        match self {
            Self::Kaiser { beta } => {
                let arg = beta * libm::sqrt((1.0 - u * u).max(0.0));
                bessel_i0(arg) / bessel_i0(beta)
            }
            Self::BlackmanHarris4 => {
                let phi = PI * (u + 1.0);
                0.35875
                    - 0.48829 * libm::cos(phi)
                    + 0.14128 * libm::cos(2.0 * phi)
                    - 0.01168 * libm::cos(3.0 * phi)
            }
        }
    }
}

fn bessel_i0(x: f64) -> f64 {
    let half_x = 0.5 * x;
    let half_x2 = half_x * half_x;
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    for k in 1..40 {
        let kf = k as f64;
        term *= half_x2 / (kf * kf);
        sum += term;
        if term < sum * 1e-16 {
            break;
        }
    }
    sum
}

pub fn design_proq_linear_phase_fir(
    fs: f64,
    bands: &[ProQBand],
    ir_len: usize,
    window: FirWindow,
) -> Vec<f32> {
    let ir_len = ir_len.clamp(65, 16383) | 1;
    let fft_len = (ir_len * 2).next_power_of_two().clamp(256, 32768);
    let order = fft_len.trailing_zeros() as usize;
    let bins = fft_len / 2 + 1;
    let level = detect_level();
    let mut rfft = Rfft::<f32>::with_level(order, level);
    let inv_scale = 2.0 / (fft_len as f32);

    let mut bank = ParametricEqBank::new();
    bank.configure_proq(fs, bands);

    let mut re = vec![0.0f32; bins];
    let im = vec![0.0f32; bins];
    for (k, r) in re.iter_mut().enumerate() {
        let f_hz = (k as f64) * fs / (fft_len as f64);
        *r = bank.combined_magnitude_at(fs, f_hz) as f32;
    }

    let mut raw = vec![0.0f32; fft_len];
    rfft.backward_soa(&re, &im, &mut raw);
    scale_in_place(level, &mut raw, inv_scale);

    let half = (ir_len - 1) / 2;
    let mut ir = vec![0.0f32; ir_len];
    ir[half] = raw[0];
    for k in 1..=half {
        let u = (k as f64) / (half as f64);
        let w = window.eval(u) as f32;
        let val = raw[k] * w;
        ir[half + k] = val;
        ir[half - k] = val;
    }
    ir
}

pub fn design_proq_minimum_phase_fir(
    fs: f64,
    bands: &[ProQBand],
    ir_len: usize,
    window: FirWindow,
) -> Vec<f32> {
    let ir_len = ir_len.clamp(64, 16384);
    let fft_len = (ir_len * 2).next_power_of_two().clamp(256, 32768);
    let order = fft_len.trailing_zeros() as usize;
    let bins = fft_len / 2 + 1;
    let level = detect_level();
    let mut rfft = Rfft::<f32>::with_level(order, level);
    let inv_scale = 2.0 / (fft_len as f32);

    let mut bank = ParametricEqBank::new();
    bank.configure_proq(fs, bands);

    let floor = 1e-6f64;
    let mut re = vec![0.0f32; bins];
    let mut im = vec![0.0f32; bins];
    for (k, r) in re.iter_mut().enumerate() {
        let f_hz = (k as f64) * fs / (fft_len as f64);
        let mag = bank.combined_magnitude_at(fs, f_hz).max(floor);
        *r = libm::log(mag) as f32;
    }

    let mut cep = vec![0.0f32; fft_len];
    rfft.backward_soa(&re, &im, &mut cep);
    scale_in_place(level, &mut cep, inv_scale);

    let half = fft_len / 2;
    for v in &mut cep[1..half] {
        *v *= 2.0;
    }
    for v in &mut cep[half + 1..fft_len] {
        *v = 0.0;
    }

    rfft.forward_soa(&cep, &mut re, &mut im);
    for k in 0..bins {
        let er = libm::expf(re[k]);
        let (s, c) = libm::sincosf(im[k]);
        re[k] = er * c;
        im[k] = er * s;
    }
    im[0] = 0.0;
    im[bins - 1] = 0.0;

    let mut ir = vec![0.0f32; fft_len];
    rfft.backward_soa(&re, &im, &mut ir);
    scale_in_place(level, &mut ir, inv_scale);
    ir.truncate(ir_len);

    let denom = (ir_len - 1).max(1) as f64;
    for (i, sample) in ir.iter_mut().enumerate() {
        let u = (i as f64) / denom;
        *sample *= window.eval(u) as f32;
    }
    ir
}
