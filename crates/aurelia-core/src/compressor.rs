// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Three-band upward and downward compressor (a "night mode").
//!
//! Gain computer and soft knee after Giannoulis, Massberg & Reiss, *Digital Dynamic Range
//! Compressor Design*, JAES 60(6), 2012, with attack and release smoothing the gain in dB. The
//! bands are split by first-order filters and their differences, so they add back up to the input
//! exactly. Levels are AES17 dBFS (a full-scale sine reads 0 dB), linked across the two channels.

use core::f64::consts::PI;

use crate::module::{DspModule, Param};
use crate::simd::flush_denormal;

/// Upper edges of the low and middle bands.
const CROSSOVER_HZ: [f64; 2] = [150.0, 4_000.0];
const KNEE_DB: f32 = 6.0;
/// The gain is worked out once in this many samples and ramped in between.
const CONTROL: u32 = 8;
/// Below this nothing is lifted, so that noise is not pulled up; the lift fades in over 10 dB.
const FLOOR_DB: f32 = -75.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressorBand {
    /// Above this level the band is turned down (`-60..=0` dB).
    pub threshold_db: f32,
    /// Downward ratio, `1` (off) to `20`.
    pub ratio: f32,
    /// Below this level the band is turned up (`-70..=0` dB).
    pub lift_below_db: f32,
    /// Upward ratio, `1` (off) to `10`.
    pub lift_ratio: f32,
    /// `-12..=12` dB.
    pub makeup_db: f32,
}

impl Default for CompressorBand {
    fn default() -> Self {
        Self { threshold_db: -24.0, ratio: 2.5, lift_below_db: -45.0, lift_ratio: 1.5, makeup_db: 0.0 }
    }
}

impl CompressorBand {
    /// Gain in dB the static curve asks for at `level_db`.
    #[inline]
    fn curve(&self, level_db: f32) -> f32 {
        // Distance past a threshold, rounded over the knee.
        let past = |over: f32| {
            if over <= -0.5 * KNEE_DB {
                0.0
            } else if over >= 0.5 * KNEE_DB {
                over
            } else {
                let x = over + 0.5 * KNEE_DB;
                x * x / (2.0 * KNEE_DB)
            }
        };
        let down = (1.0 / self.ratio - 1.0) * past(level_db - self.threshold_db);
        let fade_in = ((level_db - FLOOR_DB) * 0.1).clamp(0.0, 1.0);
        let up = (1.0 - 1.0 / self.lift_ratio) * past(self.lift_below_db - level_db) * fade_in;
        down + up
    }
}

#[derive(Clone, Copy)]
pub struct Compressor3 {
    fs: f64,
    bands: [CompressorBand; 3],
    split: [f32; 2],
    low: [[f32; 2]; 2],
    detector: f32,
    /// Attack and release in ms, as set.
    times_ms: [f32; 2],
    attack: f32,
    release: f32,
    power: [f32; 3],
    gain: [f32; 3],
    /// Linear gain being applied, and its change per sample towards the last one worked out.
    applied: [f32; 3],
    slope: [f32; 3],
    count: u32,
}

/// Coefficient of a one-pole smoother with time constant `ms`.
fn smoother(fs: f64, ms: f64) -> f32 {
    (1.0 - libm::exp(-1000.0 / (ms * fs))) as f32
}

impl Compressor3 {
    pub fn new(fs: f64) -> Self {
        let fs = fs.max(8_000.0);
        let split = CROSSOVER_HZ.map(|f| (1.0 - libm::exp(-2.0 * PI * f / fs)) as f32);
        Self {
            fs,
            bands: [CompressorBand::default(); 3],
            split,
            low: [[0.0; 2]; 2],
            detector: smoother(fs, 10.0),
            times_ms: [10.0, 150.0],
            attack: smoother(fs / f64::from(CONTROL), 10.0),
            release: smoother(fs / f64::from(CONTROL), 150.0),
            power: [0.0; 3],
            gain: [0.0; 3],
            applied: [1.0; 3],
            slope: [0.0; 3],
            count: 0,
        }
    }

    /// Band `0` is below 150 Hz, `1` up to 4 kHz, `2` above. An unknown index or a non-finite
    /// value is ignored.
    pub fn set_band(&mut self, index: usize, band: CompressorBand) {
        let values = [band.threshold_db, band.ratio, band.lift_below_db, band.lift_ratio, band.makeup_db];
        if let Some(slot) = self.bands.get_mut(index)
            && values.iter().all(|v| v.is_finite())
        {
            *slot = CompressorBand {
                threshold_db: band.threshold_db.clamp(-60.0, 0.0),
                ratio: band.ratio.clamp(1.0, 20.0),
                lift_below_db: band.lift_below_db.clamp(-70.0, 0.0),
                lift_ratio: band.lift_ratio.clamp(1.0, 10.0),
                makeup_db: band.makeup_db.clamp(-12.0, 12.0),
            };
        }
    }

    /// Attack `0.5..=500` ms, release `5..=5000` ms. A non-finite value is ignored.
    pub fn set_times(&mut self, attack_ms: f32, release_ms: f32) {
        if attack_ms.is_finite() && release_ms.is_finite() {
            let rate = self.fs / f64::from(CONTROL);
            self.times_ms = [attack_ms.clamp(0.5, 500.0), release_ms.clamp(5.0, 5000.0)];
            self.attack = smoother(rate, f64::from(self.times_ms[0]));
            self.release = smoother(rate, f64::from(self.times_ms[1]));
        }
    }

    /// Present gain of a band in dB, without makeup, for a meter.
    pub fn gain_db(&self, index: usize) -> f32 {
        self.gain.get(index).copied().unwrap_or(0.0)
    }

    pub fn reset(&mut self) {
        self.low = [[0.0; 2]; 2];
        self.power = [0.0; 3];
        self.gain = [0.0; 3];
        self.applied = [1.0; 3];
        self.slope = [0.0; 3];
        self.count = 0;
    }

    fn update_gains(&mut self) {
        for b in 0..3 {
            let target = self.bands[b].curve(10.0 * libm::log10f(self.power[b] + 1e-20));
            let gain = &mut self.gain[b];
            let coef = if target < *gain { self.attack } else { self.release };
            *gain = flush_denormal(*gain + coef * (target - *gain));
            // `expf` of dB * ln(10) / 20: a third of the cost of `powf`.
            let next = libm::expf((*gain + self.bands[b].makeup_db) * (core::f32::consts::LN_10 / 20.0));
            self.slope[b] = (next - self.applied[b]) * (1.0 / CONTROL as f32);
        }
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right) {
            let mut bands = [[0.0f32; 2]; 3];
            for (ch, x) in [flush_denormal(*l), flush_denormal(*r)].into_iter().enumerate() {
                for edge in 0..2 {
                    let state = &mut self.low[edge][ch];
                    *state = flush_denormal(*state + self.split[edge] * (x - *state));
                }
                let (low, mid_top) = (self.low[0][ch], self.low[1][ch]);
                bands[0][ch] = low;
                bands[1][ch] = mid_top - low;
                bands[2][ch] = x - mid_top;
            }
            for (power, &[bl, br]) in self.power.iter_mut().zip(&bands) {
                *power = flush_denormal(*power + self.detector * (bl * bl + br * br - *power));
            }
            if self.count == 0 {
                self.update_gains();
            }
            self.count = (self.count + 1) % CONTROL;
            let (mut out_l, mut out_r) = (0.0, 0.0);
            for (b, &[bl, br]) in bands.iter().enumerate() {
                self.applied[b] += self.slope[b];
                out_l += bl * self.applied[b];
                out_r += br * self.applied[b];
            }
            *l = out_l;
            *r = out_r;
        }
    }
}

/// The five controls of one band, in the order of [`Compressor3::PARAMS`].
const FIELDS: usize = 5;

impl Compressor3 {
    #[rustfmt::skip]
    pub const PARAMS: &'static [Param] = &[
        Param::new("low threshold", "dB", -60.0, 0.0, -24.0),
        Param::new("low ratio", ":1", 1.0, 20.0, 2.5),
        Param::new("low lift below", "dB", -70.0, 0.0, -45.0),
        Param::new("low lift ratio", ":1", 1.0, 10.0, 1.5),
        Param::new("low makeup", "dB", -12.0, 12.0, 0.0),
        Param::new("mid threshold", "dB", -60.0, 0.0, -24.0),
        Param::new("mid ratio", ":1", 1.0, 20.0, 2.5),
        Param::new("mid lift below", "dB", -70.0, 0.0, -45.0),
        Param::new("mid lift ratio", ":1", 1.0, 10.0, 1.5),
        Param::new("mid makeup", "dB", -12.0, 12.0, 0.0),
        Param::new("high threshold", "dB", -60.0, 0.0, -24.0),
        Param::new("high ratio", ":1", 1.0, 20.0, 2.5),
        Param::new("high lift below", "dB", -70.0, 0.0, -45.0),
        Param::new("high lift ratio", ":1", 1.0, 10.0, 1.5),
        Param::new("high makeup", "dB", -12.0, 12.0, 0.0),
        Param::stepped("attack", "ms", 0.5, 500.0, 10.0),
        Param::stepped("release", "ms", 5.0, 5000.0, 150.0),
    ];
}

fn fields(b: &CompressorBand) -> [f32; FIELDS] {
    [b.threshold_db, b.ratio, b.lift_below_db, b.lift_ratio, b.makeup_db]
}

impl DspModule for Compressor3 {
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
        match self.bands.get(index / FIELDS) {
            Some(band) => fields(band)[index % FIELDS],
            None => self.times_ms.get(index - 3 * FIELDS).copied().unwrap_or(0.0),
        }
    }

    fn set(&mut self, index: usize, value: f32) {
        if let Some(band) = self.bands.get(index / FIELDS) {
            let mut v = fields(band);
            v[index % FIELDS] = value;
            let [threshold_db, ratio, lift_below_db, lift_ratio, makeup_db] = v;
            let band = CompressorBand { threshold_db, ratio, lift_below_db, lift_ratio, makeup_db };
            self.set_band(index / FIELDS, band);
        } else if index == 3 * FIELDS {
            self.set_times(value, self.times_ms[1]);
        } else if index == 3 * FIELDS + 1 {
            self.set_times(self.times_ms[0], value);
        }
    }
}
