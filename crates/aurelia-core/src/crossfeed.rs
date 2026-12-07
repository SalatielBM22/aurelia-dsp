// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2005-2009 Boris Mikhaylov (libbs2b, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation Bauer Stereophonic-to-Binaural (BS2B) Crossfeed (`#![no_std]`, `#![forbid(unsafe_code)]`).

use core::f64::consts::PI;

use crate::module::{DspModule, Param};
use crate::simd::{flush_denormal, flush_denormal_f64};

pub const BS2B_DEFAULT_CLEVEL: u32 = 700 | (45 << 16);
pub const BS2B_CMOY_CLEVEL: u32 = 700 | (60 << 16);
pub const BS2B_JMEIER_CLEVEL: u32 = 650 | (95 << 16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bs2bPreset {
    Default,
    Cmoy,
    JMeier,
    Custom { fcut_hz: u32, feed_tenths_db: u32 },
}

#[derive(Clone, Copy, Default)]
pub struct Bs2bCrossfeed {
    fs: f64,
    /// Present cutoff in Hz and feed in dB.
    setting: [f32; 2],
    a0_lo: f64,
    b1_lo: f64,
    a0_hi: f64,
    a1_hi: f64,
    b1_hi: f64,
    gain: f64,
    asis: [f64; 2],
    lo: [f64; 2],
    hi: [f64; 2],
}

impl Bs2bCrossfeed {
    pub fn new(fs: f64, preset: Bs2bPreset) -> Self {
        let mut s = Self::default();
        s.configure(fs, preset);
        s
    }

    pub fn configure(&mut self, fs: f64, preset: Bs2bPreset) {
        let flevel = match preset {
            Bs2bPreset::Default => BS2B_DEFAULT_CLEVEL,
            Bs2bPreset::Cmoy => BS2B_CMOY_CLEVEL,
            Bs2bPreset::JMeier => BS2B_JMEIER_CLEVEL,
            Bs2bPreset::Custom {
                fcut_hz,
                feed_tenths_db,
            } => (fcut_hz.clamp(300, 2000) & 0xffff) | ((feed_tenths_db.clamp(10, 150) & 0xffff) << 16),
        };
        let fcut = (flevel & 0xffff) as f64;
        let level = (((flevel >> 16) & 0xffff) as f64) / 10.0;
        self.fs = fs;
        self.setting = [fcut as f32, level as f32];
        self.design(fcut, level);
    }

    /// The libbs2b filters for a cutoff in Hz and a feed in dB.
    fn design(&mut self, fcut: f64, level: f64) {
        let gb_lo = level * -5.0 / 6.0 - 3.0;
        let gb_hi = level / 6.0 - 3.0;
        let g_lo = libm::pow(10.0, gb_lo / 20.0);
        let g_hi = 1.0 - libm::pow(10.0, gb_hi / 20.0);
        let fc_hi = fcut * libm::pow(2.0, (gb_lo - 20.0 * libm::log10(g_hi)) / 12.0);
        let sr = self.fs.max(8_000.0);
        let x_lo = libm::exp(-2.0 * PI * fcut / sr);
        let x_hi = libm::exp(-2.0 * PI * fc_hi / sr);
        self.b1_lo = x_lo;
        self.a0_lo = g_lo * (1.0 - x_lo);
        self.b1_hi = x_hi;
        self.a0_hi = 1.0 - g_hi * (1.0 - x_hi);
        self.a1_hi = -x_hi;
        self.gain = 1.0 / (1.0 - g_hi + g_lo);
    }

    pub fn reset(&mut self) {
        self.asis = [0.0; 2];
        self.lo = [0.0; 2];
        self.hi = [0.0; 2];
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        for i in 0..n {
            let l = f64::from(flush_denormal(left[i]));
            let r = f64::from(flush_denormal(right[i]));
            self.lo[0] = flush_denormal_f64(self.a0_lo * l + self.b1_lo * self.lo[0]);
            self.lo[1] = flush_denormal_f64(self.a0_lo * r + self.b1_lo * self.lo[1]);
            self.hi[0] = flush_denormal_f64(
                self.a0_hi * l + self.a1_hi * self.asis[0] + self.b1_hi * self.hi[0],
            );
            self.hi[1] = flush_denormal_f64(
                self.a0_hi * r + self.a1_hi * self.asis[1] + self.b1_hi * self.hi[1],
            );
            self.asis[0] = l;
            self.asis[1] = r;
            left[i] = ((self.hi[0] + self.lo[1]) * self.gain) as f32;
            right[i] = ((self.hi[1] + self.lo[0]) * self.gain) as f32;
        }
    }
}

impl Bs2bCrossfeed {
    /// libbs2b's presets are values of these two: default 700 Hz and 4.5 dB, Cmoy 700 Hz and
    /// 6 dB, Jan Meier 650 Hz and 9.5 dB.
    pub const PARAMS: &'static [Param] = &[
        Param::new("cutoff", "Hz", 300.0, 2000.0, 700.0),
        Param::new("feed", "dB", 1.0, 15.0, 4.5),
    ];
}

impl DspModule for Bs2bCrossfeed {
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
        self.setting.get(index).copied().unwrap_or(0.0)
    }

    fn set(&mut self, index: usize, value: f32) {
        if let Some(slot) = self.setting.get_mut(index) {
            *slot = value;
            let [cutoff, feed] = self.setting;
            self.design(f64::from(cutoff), f64::from(feed));
        }
    }
}
