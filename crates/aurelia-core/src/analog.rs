// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: Chris Johnson / Airwindows (soft saturation & bass shaping concepts, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation Analog Tube/Tape Saturator, Psychoacoustic Bass Enhancer, and
//! Bass-Safe M/S Stereo Widener (`#![no_std]`, `#![forbid(unsafe_code)]`).

use crate::eq::{SvfMode, TptSvfStereo};
use crate::simd::{db_to_lin, flush_denormal};

/// Asymmetric soft-clipping tube/tape saturator with integrated DC blocker.
#[derive(Clone, Copy)]
pub struct AnalogSaturator {
    drive: f32,
    inv_drive: f32,
    warmth: f32,
    dc_r: f32,
    dc_x1_l: f32,
    dc_y1_l: f32,
    dc_x1_r: f32,
    dc_y1_r: f32,
}

impl AnalogSaturator {
    pub fn new(fs: f64) -> Self {
        let mut s = Self {
            drive: 1.0,
            inv_drive: 1.0,
            warmth: 0.2,
            dc_r: 0.995,
            dc_x1_l: 0.0,
            dc_y1_l: 0.0,
            dc_x1_r: 0.0,
            dc_y1_r: 0.0,
        };
        s.set_sample_rate(fs);
        s
    }

    pub fn set_sample_rate(&mut self, fs: f64) {
        self.dc_r = (1.0 - (2.0 * core::f64::consts::PI * 10.0 / fs.max(8_000.0))).clamp(0.9, 0.9999)
            as f32;
    }

    /// Sets drive (`0..=12 dB`) and even-harmonic warmth (`0.0..=1.0`). NaN or infinity is ignored.
    pub fn set_params(&mut self, drive_db: f32, warmth: f32) {
        if !(drive_db.is_finite() && warmth.is_finite()) {
            return;
        }
        self.drive = db_to_lin(drive_db.clamp(0.0, 12.0));
        self.inv_drive = 1.0 / self.drive;
        self.warmth = warmth.clamp(0.0, 1.0);
    }

    pub fn reset(&mut self) {
        self.dc_x1_l = 0.0;
        self.dc_y1_l = 0.0;
        self.dc_x1_r = 0.0;
        self.dc_y1_r = 0.0;
    }

    #[inline]
    fn shape(&self, x: f32) -> f32 {
        let driven = x * self.drive;
        // Smooth asymmetric saturation: odd harmonics via tanh + even harmonics via x^2
        let odd = libm::tanhf(driven);
        let even = self.warmth * 0.15 * (driven * driven) / (1.0 + libm::fabsf(driven));
        (odd + even) * self.inv_drive
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let r = self.dc_r;
        for i in 0..n {
            let sl = self.shape(left[i]);
            let yl = flush_denormal(sl - self.dc_x1_l + r * self.dc_y1_l);
            self.dc_x1_l = sl;
            self.dc_y1_l = yl;
            left[i] = yl;

            let sr = self.shape(right[i]);
            let yr = flush_denormal(sr - self.dc_x1_r + r * self.dc_y1_r);
            self.dc_x1_r = sr;
            self.dc_y1_r = yr;
            right[i] = yr;
        }
    }
}

/// Bass-safe M/S Stereo Widener: keeps lows below `bass_mono_hz` phase-coherent/mono
/// while widening mids & highs via `width` (`0.0` = mono, `1.0` = unity, `2.0` = wide).
#[derive(Clone, Copy)]
pub struct StereoWidener {
    width: f32,
    bass_mono_hz: f64,
    // Two cascaded Butterworth sections per branch = Linkwitz-Riley 4: low + high is flat.
    low_svf: [TptSvfStereo; 2],
    high_svf: [TptSvfStereo; 2],
}

impl StereoWidener {
    pub fn new(fs: f64) -> Self {
        let mut w = Self {
            width: 1.0,
            bass_mono_hz: 120.0,
            low_svf: [TptSvfStereo::default(); 2],
            high_svf: [TptSvfStereo::default(); 2],
        };
        w.configure(fs, 1.0, 120.0);
        w
    }

    /// A call with a non-finite argument is ignored.
    pub fn configure(&mut self, fs: f64, width: f32, bass_mono_hz: f64) {
        if !(fs.is_finite() && width.is_finite() && bass_mono_hz.is_finite()) {
            return;
        }
        self.width = width.clamp(0.0, 2.0);
        self.bass_mono_hz = bass_mono_hz.clamp(40.0, 400.0);
        for (svf, mode) in self
            .low_svf
            .iter_mut()
            .map(|s| (s, SvfMode::Lowpass))
            .chain(self.high_svf.iter_mut().map(|s| (s, SvfMode::Highpass)))
        {
            svf.set_params(
                fs,
                mode,
                self.bass_mono_hz,
                core::f64::consts::FRAC_1_SQRT_2,
                0.0,
            );
        }
    }

    pub fn reset(&mut self) {
        for svf in self.low_svf.iter_mut().chain(&mut self.high_svf) {
            svf.reset();
        }
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let w = self.width;
        for i in 0..n {
            let xl = left[i];
            let xr = right[i];
            let (mut ll, mut lr) = (xl, xr);
            for svf in &mut self.low_svf {
                (ll, lr) = svf.process_sample(ll, lr);
            }
            let (mut hl, mut hr) = (xl, xr);
            for svf in &mut self.high_svf {
                (hl, hr) = svf.process_sample(hl, hr);
            }

            // Mono-sum low band for tight, phase-coherent bass
            let low_mid = (ll + lr) * 0.5;
            // M/S width on high band
            let mid = (hl + hr) * 0.5;
            let side = (hl - hr) * 0.5 * w;

            left[i] = low_mid + mid + side;
            right[i] = low_mid + mid - side;
        }
    }
}
