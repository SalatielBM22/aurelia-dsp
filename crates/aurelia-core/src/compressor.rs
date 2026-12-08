// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Three-band upward and downward compressor (a "night mode").
//!
//! Gain computer and soft knee after Giannoulis, Massberg & Reiss, *Digital Dynamic Range
//! Compressor Design*, JAES 60(6), 2012, with attack and release smoothing the gain in dB. Levels
//! are AES17 dBFS (a full-scale sine reads 0 dB), linked across the two channels.
//!
//! The bands can be split in either domain, and in both they add back up to the input:
//! - time: first-order filters and their differences; soft crossovers, no delay;
//! - frequency: pseudo multiresolution on an undersampled frame ([`spectral`]); crossovers two
//!   thirds of an octave wide, and a delay of 1280 samples at 48 kHz.

mod spectral;

use core::f64::consts::PI;

use spectral::Spectral;

use crate::module::{DspModule, Param};
use crate::simd::flush_denormal;

/// Default upper edges of the low and middle bands.
const CROSSOVER_HZ: [f32; 2] = [150.0, 4_000.0];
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

/// Where the signal is split into bands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitDomain {
    Time,
    Frequency,
}

/// `f32` words [`Compressor3::prepare`] needs at `fs`.
pub fn compressor_workspace_len(fs: f64) -> usize {
    spectral::workspace_len(fs.max(8_000.0))
}

/// Coefficient of a one-pole smoother with time constant `ms`.
fn smoother(rate: f64, ms: f64) -> f32 {
    (1.0 - libm::exp(-1000.0 / (ms * rate))) as f32
}

/// Smoothing of the level (10 ms) and of the gain, each at the rate it is updated.
#[derive(Clone, Copy)]
struct Ballistics {
    detector: f32,
    attack: f32,
    release: f32,
}

impl Ballistics {
    fn new(level_rate: f64, gain_rate: f64, [attack_ms, release_ms]: [f32; 2]) -> Self {
        Self {
            detector: smoother(level_rate, 10.0),
            attack: smoother(gain_rate, f64::from(attack_ms)),
            release: smoother(gain_rate, f64::from(release_ms)),
        }
    }
}

/// Moves a band's gain towards what its curve asks for at mean square `power`, and returns it,
/// makeup included, as a factor.
#[inline]
fn follow(band: &CompressorBand, power: f32, gain: &mut f32, how: Ballistics) -> f32 {
    let target = band.curve(10.0 * libm::log10f(power + 1e-20));
    let coef = if target < *gain { how.attack } else { how.release };
    *gain = flush_denormal(*gain + coef * (target - *gain));
    // `expf` of dB * ln(10) / 20: a third of the cost of `powf`.
    libm::expf((*gain + band.makeup_db) * (core::f32::consts::LN_10 / 20.0))
}

pub struct Compressor3<'a> {
    fs: f64,
    domain: SplitDomain,
    crossover_hz: [f32; 2],
    /// Time domain: coefficients and states of the two one-pole low-passes.
    split: [f32; 2],
    low: [[f32; 2]; 2],
    spectral: Spectral<'a>,
    /// The crossovers have moved since the spectral weights were worked out.
    retune: bool,
    bands: [CompressorBand; 3],
    /// Attack and release in ms, as set.
    times_ms: [f32; 2],
    /// For the time and for the frequency domain.
    ballistics: [Ballistics; 2],
    power: [f32; 3],
    gain: [f32; 3],
    /// Linear gain being applied, and its change per sample towards the last one worked out.
    applied: [f32; 3],
    slope: [f32; 3],
    count: u32,
}

impl<'a> Compressor3<'a> {
    /// Starts in the time domain. `None` if the workspace is shorter than
    /// [`compressor_workspace_len`].
    pub fn prepare(fs: f64, workspace: &'a mut [f32]) -> Option<Self> {
        let fs = fs.max(8_000.0);
        let spectral = Spectral::prepare(fs, workspace)?;
        let silent = Ballistics { detector: 0.0, attack: 0.0, release: 0.0 };
        let mut compressor = Self {
            fs,
            domain: SplitDomain::Time,
            crossover_hz: CROSSOVER_HZ,
            split: [0.0; 2],
            low: [[0.0; 2]; 2],
            spectral,
            retune: true,
            bands: [CompressorBand::default(); 3],
            times_ms: [10.0, 150.0],
            ballistics: [silent; 2],
            power: [0.0; 3],
            gain: [0.0; 3],
            applied: [1.0; 3],
            slope: [0.0; 3],
            count: 0,
        };
        compressor.set_crossovers(CROSSOVER_HZ[0], CROSSOVER_HZ[1]);
        compressor.set_times(10.0, 150.0);
        Some(compressor)
    }

    /// The domains differ in delay: [`Self::reset`] after changing it, or change it through the
    /// core's `set_param`, which fades around the switch.
    pub fn set_domain(&mut self, domain: SplitDomain) {
        self.domain = domain;
    }

    pub fn domain(&self) -> SplitDomain {
        self.domain
    }

    /// Where the low band ends (`40..=1000` Hz) and where the high one starts (`1000..=16000` Hz).
    /// A non-finite value is ignored. May be changed while audio runs.
    pub fn set_crossovers(&mut self, low_hz: f32, high_hz: f32) {
        if !(low_hz.is_finite() && high_hz.is_finite()) {
            return;
        }
        self.crossover_hz = [low_hz.clamp(40.0, 1_000.0), high_hz.clamp(1_000.0, 16_000.0)];
        let fs = self.fs;
        self.split = self.crossover_hz.map(|hz| (1.0 - libm::exp(-2.0 * PI * f64::from(hz) / fs)) as f32);
        // The spectral weights cost more: once per frame at most, when next needed.
        self.retune = true;
    }

    pub fn crossovers(&self) -> [f32; 2] {
        self.crossover_hz
    }

    /// Band `0` is below the first crossover, `1` between them, `2` above the second. An unknown
    /// index or a non-finite value is ignored.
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

    /// Attack `0.5..=500` ms, release `5..=5000` ms. A non-finite value is ignored. In the
    /// frequency domain nothing moves faster than a frame hop (5 ms at 48 kHz).
    pub fn set_times(&mut self, attack_ms: f32, release_ms: f32) {
        if attack_ms.is_finite() && release_ms.is_finite() {
            self.times_ms = [attack_ms.clamp(0.5, 500.0), release_ms.clamp(5.0, 5000.0)];
            let (fs, hop) = (self.fs, (spectral::frame_len(self.fs) / 8) as f64);
            self.ballistics = [
                Ballistics::new(fs, fs / f64::from(CONTROL), self.times_ms),
                Ballistics::new(fs / hop, fs / hop, self.times_ms),
            ];
        }
    }

    /// Present gain of a band in dB, without makeup, for a meter.
    pub fn gain_db(&self, index: usize) -> f32 {
        self.gain.get(index).copied().unwrap_or(0.0)
    }

    /// Delay of the present domain, in samples.
    pub fn latency_samples(&self) -> usize {
        match self.domain {
            SplitDomain::Time => 0,
            SplitDomain::Frequency => spectral::latency(self.fs),
        }
    }

    pub fn reset(&mut self) {
        self.low = [[0.0; 2]; 2];
        self.spectral.reset();
        self.power = [0.0; 3];
        self.gain = [0.0; 3];
        self.applied = [1.0; 3];
        self.slope = [0.0; 3];
        self.count = 0;
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        match self.domain {
            SplitDomain::Time => self.process_time(left, right),
            SplitDomain::Frequency => self.process_frequency(left, right),
        }
    }

    fn process_frequency(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right) {
            if !self.spectral.exchange(l, r) {
                continue;
            }
            if self.retune {
                self.spectral.set_crossovers(self.crossover_hz);
                self.retune = false;
            }
            let how = self.ballistics[1];
            let (bands, power, gain) = (&self.bands, &mut self.power, &mut self.gain);
            self.spectral.frame(|level| {
                core::array::from_fn(|b| {
                    power[b] = flush_denormal(power[b] + how.detector * (level[b] - power[b]));
                    follow(&bands[b], power[b], &mut gain[b], how)
                })
            });
        }
    }

    fn process_time(&mut self, left: &mut [f32], right: &mut [f32]) {
        let how = self.ballistics[0];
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
                *power = flush_denormal(*power + how.detector * (bl * bl + br * br - *power));
            }
            if self.count == 0 {
                for b in 0..3 {
                    let next = follow(&self.bands[b], self.power[b], &mut self.gain[b], how);
                    self.slope[b] = (next - self.applied[b]) * (1.0 / CONTROL as f32);
                }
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

impl Compressor3<'_> {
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
        Param::new("low crossover", "Hz", 40.0, 1000.0, CROSSOVER_HZ[0]),
        Param::new("high crossover", "Hz", 1000.0, 16_000.0, CROSSOVER_HZ[1]),
        // 0 splits in the time domain, 1 in the frequency domain.
        Param::restart("frequency domain", "", 0.0, 1.0, 0.0),
    ];
}

/// Positions in [`Compressor3::PARAMS`] after the three bands.
const ATTACK: usize = 3 * FIELDS;
const RELEASE: usize = ATTACK + 1;
const LOW_CROSSOVER: usize = ATTACK + 2;
const HIGH_CROSSOVER: usize = ATTACK + 3;
const FREQUENCY_DOMAIN: usize = ATTACK + 4;

fn fields(b: &CompressorBand) -> [f32; FIELDS] {
    [b.threshold_db, b.ratio, b.lift_below_db, b.lift_ratio, b.makeup_db]
}

impl DspModule for Compressor3<'_> {
    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.process_in_place(left, right);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }

    fn params(&self) -> &'static [Param] {
        Compressor3::PARAMS
    }

    fn latency(&self) -> f32 {
        self.latency_samples() as f32
    }

    fn get(&self, index: usize) -> f32 {
        let [low_hz, high_hz] = self.crossover_hz;
        match index {
            ATTACK => self.times_ms[0],
            RELEASE => self.times_ms[1],
            LOW_CROSSOVER => low_hz,
            HIGH_CROSSOVER => high_hz,
            FREQUENCY_DOMAIN => f32::from(u8::from(self.domain == SplitDomain::Frequency)),
            _ => self.bands.get(index / FIELDS).map_or(0.0, |band| fields(band)[index % FIELDS]),
        }
    }

    fn set(&mut self, index: usize, value: f32) {
        let [low_hz, high_hz] = self.crossover_hz;
        match index {
            ATTACK => self.set_times(value, self.times_ms[1]),
            RELEASE => self.set_times(self.times_ms[0], value),
            LOW_CROSSOVER => self.set_crossovers(value, high_hz),
            HIGH_CROSSOVER => self.set_crossovers(low_hz, value),
            FREQUENCY_DOMAIN => self.set_domain(if value >= 0.5 { SplitDomain::Frequency } else { SplitDomain::Time }),
            _ => {
                if let Some(band) = self.bands.get(index / FIELDS) {
                    let mut v = fields(band);
                    v[index % FIELDS] = value;
                    let [threshold_db, ratio, lift_below_db, lift_ratio, makeup_db] = v;
                    let band = CompressorBand { threshold_db, ratio, lift_below_db, lift_ratio, makeup_db };
                    self.set_band(index / FIELDS, band);
                }
            }
        }
    }
}
