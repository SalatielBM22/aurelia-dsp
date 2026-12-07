// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: Chris Johnson / Airwindows (soft saturation & bass shaping concepts, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation Analog Tube/Tape Saturator, Psychoacoustic Bass Enhancer, and
//! Bass-Safe M/S Stereo Widener (`#![no_std]`, `#![forbid(unsafe_code)]`).

use crate::eq::{SvfMode, TptSvfStereo};
use crate::module::{DspModule, Param};
use crate::oversample::{self, Oversampler4};
use crate::simd::{db_to_lin, flush_denormal};

/// `tanh` as the ninth convergent of Lambert's continued fraction: within 7e-6 of it, and
/// without the call and branches of `libm`, so the oversampled samples vectorize.
#[inline]
fn tanh(x: f32) -> f32 {
    let x = x.clamp(-7.9, 7.9);
    let x2 = x * x;
    let p = x * (34_459_425.0 + x2 * (4_729_725.0 + x2 * (135_135.0 + x2 * (990.0 + x2))));
    let q = 34_459_425.0 + x2 * (16_216_200.0 + x2 * (945_945.0 + x2 * (13_860.0 + x2 * 45.0)));
    (p / q).clamp(-1.0, 1.0)
}

/// Asymmetric soft-clipping tube/tape saturator with integrated DC blocker. The waveshaper runs
/// 4x oversampled, which delays the signal by [`Self::LATENCY_SAMPLES`].
#[derive(Clone, Copy)]
pub struct AnalogSaturator {
    drive_db: f32,
    drive: f32,
    inv_drive: f32,
    warmth: f32,
    dc_r: f32,
    dc_x1_l: f32,
    dc_y1_l: f32,
    dc_x1_r: f32,
    dc_y1_r: f32,
    over_l: Oversampler4,
    over_r: Oversampler4,
}

impl AnalogSaturator {
    pub const LATENCY_SAMPLES: f32 = oversample::LATENCY_SAMPLES;

    pub fn new(fs: f64) -> Self {
        let mut s = Self {
            drive_db: 0.0,
            drive: 1.0,
            inv_drive: 1.0,
            warmth: 0.2,
            dc_r: 0.995,
            dc_x1_l: 0.0,
            dc_y1_l: 0.0,
            dc_x1_r: 0.0,
            dc_y1_r: 0.0,
            over_l: Oversampler4::new(),
            over_r: Oversampler4::new(),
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
        self.drive_db = drive_db.clamp(0.0, 12.0);
        self.drive = db_to_lin(self.drive_db);
        self.inv_drive = 1.0 / self.drive;
        self.warmth = warmth.clamp(0.0, 1.0);
    }

    pub fn reset(&mut self) {
        self.dc_x1_l = 0.0;
        self.dc_y1_l = 0.0;
        self.dc_x1_r = 0.0;
        self.dc_y1_r = 0.0;
        self.over_l.reset();
        self.over_r.reset();
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let r = self.dc_r;
        let (drive, inv_drive, even_gain) = (self.drive, self.inv_drive, self.warmth * 0.15);
        // Smooth asymmetric saturation: odd harmonics via tanh + even harmonics via x^2
        let shape = |block: &mut [f32; 4]| {
            for v in block {
                *v = tanh(*v) + even_gain * (*v * *v) / (1.0 + v.abs());
            }
        };
        for i in 0..n {
            let sl = self.over_l.process(flush_denormal(left[i] * drive), shape) * inv_drive;
            let yl = flush_denormal(sl - self.dc_x1_l + r * self.dc_y1_l);
            self.dc_x1_l = sl;
            self.dc_y1_l = yl;
            left[i] = yl;

            let sr = self.over_r.process(flush_denormal(right[i] * drive), shape) * inv_drive;
            let yr = flush_denormal(sr - self.dc_x1_r + r * self.dc_y1_r);
            self.dc_x1_r = sr;
            self.dc_y1_r = yr;
            right[i] = yr;
        }
    }
}

impl AnalogSaturator {
    pub const PARAMS: &'static [Param] = &[
        Param::new("drive", "dB", 0.0, 12.0, 0.0),
        Param::new("warmth", "", 0.0, 1.0, 0.2),
    ];
}

impl DspModule for AnalogSaturator {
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
        [self.drive_db, self.warmth].get(index).copied().unwrap_or(0.0)
    }

    fn set(&mut self, index: usize, value: f32) {
        match index {
            0 => self.set_params(value, self.warmth),
            1 => self.set_params(self.drive_db, value),
            _ => {}
        }
    }

    fn latency(&self) -> f32 {
        Self::LATENCY_SAMPLES
    }
}

/// Bass-safe M/S Stereo Widener: keeps lows below `bass_mono_hz` phase-coherent/mono
/// while widening mids & highs via `width` (`0.0` = mono, `1.0` = unity, `2.0` = wide).
#[derive(Clone, Copy)]
pub struct StereoWidener {
    fs: f64,
    width: f32,
    bass_mono_hz: f64,
    // Two cascaded Butterworth sections per branch = Linkwitz-Riley 4: low + high is flat.
    low_svf: [TptSvfStereo; 2],
    high_svf: [TptSvfStereo; 2],
}

impl StereoWidener {
    pub fn new(fs: f64) -> Self {
        let mut w = Self {
            fs,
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
        self.fs = fs;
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

impl StereoWidener {
    pub const PARAMS: &'static [Param] = &[
        Param::new("width", "", 0.0, 2.0, 1.0),
        Param::new("mono below", "Hz", 40.0, 400.0, 120.0),
    ];
}

impl DspModule for StereoWidener {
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
        [self.width, self.bass_mono_hz as f32].get(index).copied().unwrap_or(0.0)
    }

    fn set(&mut self, index: usize, value: f32) {
        match index {
            0 => self.configure(self.fs, value, self.bass_mono_hz),
            1 => self.configure(self.fs, self.width, f64::from(value)),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_rational_tanh_is_tanh() {
        for i in -30_000..=30_000 {
            let x = i as f32 * 0.001;
            let miss = libm::fabs(f64::from(super::tanh(x)) - libm::tanh(f64::from(x)));
            assert!(miss < 8e-6, "{x}: {miss:e}");
        }
    }
}
