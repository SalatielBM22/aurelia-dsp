// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Three-band upward and downward compressor (a "night mode").
//!
//! Gain computer and soft knee after Giannoulis, Massberg & Reiss, *Digital Dynamic Range
//! Compressor Design*, JAES 60(6), 2012, with attack and release smoothing the gain in dB. Levels
//! are AES17 dBFS (a full-scale sine reads 0 dB), linked across the two channels.
//!
//! The bands can be split in either domain, and in both they add back up to the input:
//! - time: first-order filters and their differences; soft crossovers;
//! - frequency: pseudo multiresolution on an undersampled frame ([`spectral`]); crossovers two
//!   thirds of an octave wide.
//!
//! Both delay the signal by the same 1280 samples at 48 kHz, the frame's, so that one can be
//! crossfaded into the other while audio plays.

mod controls;
mod spectral;

use core::f64::consts::PI;

use spectral::Spectral;

use crate::delay::Delay;
use crate::fade::smooth_step;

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

impl SplitDomain {
    fn other(self) -> Self {
        match self {
            Self::Time => Self::Frequency,
            Self::Frequency => Self::Time,
        }
    }
}

/// Delay of [`Compressor3`] at `fs`, in samples.
pub(crate) fn compressor_latency(fs: f64) -> usize {
    spectral::latency(fs.max(8_000.0))
}

/// `f32` words [`Compressor3::prepare`] needs at `fs`.
pub fn compressor_workspace_len(fs: f64) -> usize {
    let fs = fs.max(8_000.0);
    spectral::workspace_len(fs) + 2 * spectral::latency(fs)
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

/// The linear gain of a band at `gain` dB, makeup included.
#[inline]
fn factor(band: &CompressorBand, gain: f32) -> f32 {
    // `expf` of dB * ln(10) / 20: a third of the cost of `powf`.
    libm::expf((gain + band.makeup_db) * (core::f32::consts::LN_10 / 20.0))
}

/// Moves a band's gain towards what its curve asks for at mean square `power`, and returns it,
/// makeup included, as a factor.
#[inline]
fn follow(band: &CompressorBand, power: f32, gain: &mut f32, how: Ballistics) -> f32 {
    let target = band.curve(10.0 * libm::log10f(power + 1e-20));
    let coef = if target < *gain { how.attack } else { how.release };
    *gain = flush_denormal(*gain + coef * (target - *gain));
    factor(band, *gain)
}

/// What one domain's detector knows of each band.
#[derive(Clone, Copy, Default)]
struct Levels {
    power: [f32; 3],
    /// In dB, without makeup.
    gain: [f32; 3],
}

pub struct Compressor3<'a> {
    fs: f64,
    /// The domain asked for, the one heard, and the samples into a change between them.
    domain: SplitDomain,
    heard: SplitDomain,
    progress: usize,
    /// Nothing has been processed since the last reset.
    fresh: bool,
    fade: usize,
    crossover_hz: [f32; 2],
    /// Time domain: coefficients and states of the two one-pole low-passes, and the delay that
    /// matches the frame of the other domain.
    split: [f32; 2],
    low: [[f32; 2]; 2],
    delay: Delay<'a>,
    spectral: Spectral<'a>,
    /// The crossovers have moved since the spectral weights were worked out.
    retune: bool,
    bands: [CompressorBand; 3],
    /// Attack and release in ms, as set.
    times_ms: [f32; 2],
    /// For the time and for the frequency domain, as is `levels`.
    ballistics: [Ballistics; 2],
    levels: [Levels; 2],
    /// Time domain: linear gain being applied, and its change per sample towards the last one
    /// worked out.
    applied: [f32; 3],
    slope: [f32; 3],
    count: u32,
}

impl<'a> Compressor3<'a> {
    /// Starts in the time domain. `None` if the workspace is shorter than
    /// [`compressor_workspace_len`].
    pub fn prepare(fs: f64, workspace: &'a mut [f32]) -> Option<Self> {
        let fs = fs.max(8_000.0);
        if workspace.len() < compressor_workspace_len(fs) {
            return None;
        }
        let (frames, line) = workspace.split_at_mut(spectral::workspace_len(fs));
        let spectral = Spectral::prepare(fs, frames)?;
        let delay = Delay::new(&mut line[..2 * spectral::latency(fs)]);
        let silent = Ballistics { detector: 0.0, attack: 0.0, release: 0.0 };
        let mut compressor = Self {
            fs,
            domain: SplitDomain::Time,
            heard: SplitDomain::Time,
            progress: 0,
            fresh: true,
            fade: ((fs * 0.005) as usize).clamp(1, 3_840),
            crossover_hz: CROSSOVER_HZ,
            split: [0.0; 2],
            low: [[0.0; 2]; 2],
            delay,
            spectral,
            retune: true,
            bands: [CompressorBand::default(); 3],
            times_ms: [10.0, 150.0],
            ballistics: [silent; 2],
            levels: [Levels::default(); 2],
            applied: [1.0; 3],
            slope: [0.0; 3],
            count: 0,
        };
        compressor.set_crossovers(CROSSOVER_HZ[0], CROSSOVER_HZ[1]);
        compressor.set_times(10.0, 150.0);
        Some(compressor)
    }

    /// May be changed while audio plays: the new split runs unheard until it has filled up, then
    /// the two are crossfaded (about 37 ms in all, with no gap).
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
        self.levels[self.heard as usize].gain.get(index).copied().unwrap_or(0.0)
    }

    /// Delay in samples, the same in both domains.
    pub fn latency_samples(&self) -> usize {
        self.delay.len()
    }

    /// Becomes a copy of `other`, signal and all; both must be for the same sample rate.
    pub(crate) fn copy_from(&mut self, other: &Compressor3<'_>) {
        (self.domain, self.heard, self.progress, self.fresh) =
            (other.domain, other.heard, other.progress, other.fresh);
        (self.crossover_hz, self.split, self.low, self.retune) =
            (other.crossover_hz, other.split, other.low, other.retune);
        (self.bands, self.times_ms, self.ballistics, self.levels) =
            (other.bands, other.times_ms, other.ballistics, other.levels);
        (self.applied, self.slope, self.count) = (other.applied, other.slope, other.count);
        self.delay.copy_from(&other.delay);
        self.spectral.copy_from(&other.spectral);
    }

    pub fn reset(&mut self) {
        self.low = [[0.0; 2]; 2];
        self.delay.reset();
        self.spectral.reset();
        self.levels = [Levels::default(); 2];
        self.applied = [1.0; 3];
        self.slope = [0.0; 3];
        self.count = 0;
        self.heard = self.domain;
        self.progress = 0;
        self.fresh = true;
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        if core::mem::replace(&mut self.fresh, false) {
            // Nothing was playing yet: the domain chosen so far is taken at once.
            self.heard = self.domain;
        }
        let mut i = 0;
        while i < n && (self.domain != self.heard || self.progress > 0) {
            self.change_domain(&mut left[i..=i], &mut right[i..=i]);
            i += 1;
        }
        self.run(self.heard, &mut left[i..n], &mut right[i..n]);
    }

    fn run(&mut self, domain: SplitDomain, left: &mut [f32], right: &mut [f32]) {
        match domain {
            SplitDomain::Time => {
                self.process_time(left, right);
                self.delay.process(left, right);
            }
            SplitDomain::Frequency => self.process_frequency(left, right),
        }
    }

    /// One sample of a change of domain: the other split starts, fills up behind the one heard and
    /// takes over by a crossfade. Asked back before it has, it retreats the same way.
    fn change_domain(&mut self, left: &mut [f32], right: &mut [f32]) {
        let other = self.heard.other();
        let prime = self.latency_samples() + self.fade;
        if self.domain == other {
            if self.progress == 0 {
                self.start(other);
            }
            self.progress += 1;
        } else {
            self.progress = if self.progress > prime { self.progress - 1 } else { 0 };
        }
        if self.progress == 0 {
            return self.run(self.heard, left, right);
        }
        let (mut other_l, mut other_r) = ([left[0]], [right[0]]);
        self.run(self.heard, left, right);
        self.run(other, &mut other_l, &mut other_r);
        let share = smooth_step(self.progress.saturating_sub(prime) as f32 / self.fade as f32);
        left[0] += share * (other_l[0] - left[0]);
        right[0] += share * (other_r[0] - right[0]);
        if self.progress == prime + self.fade {
            self.heard = other;
            self.progress = 0;
        }
    }

    /// Readies a split that has not been running, with the levels of the one that has.
    fn start(&mut self, domain: SplitDomain) {
        self.levels[domain as usize] = self.levels[domain.other() as usize];
        match domain {
            SplitDomain::Time => {
                self.low = [[0.0; 2]; 2];
                self.delay.reset();
                self.count = 0;
                self.slope = [0.0; 3];
                let gain = self.levels[SplitDomain::Time as usize].gain;
                self.applied = core::array::from_fn(|b| factor(&self.bands[b], gain[b]));
            }
            SplitDomain::Frequency => self.spectral.reset(),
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
            let Levels { power, gain } = &mut self.levels[SplitDomain::Frequency as usize];
            let bands = &self.bands;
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
        let Levels { power: levels, gain } = &mut self.levels[SplitDomain::Time as usize];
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
            for (power, &[bl, br]) in levels.iter_mut().zip(&bands) {
                *power = flush_denormal(*power + how.detector * (bl * bl + br * br - *power));
            }
            if self.count == 0 {
                for b in 0..3 {
                    let next = follow(&self.bands[b], levels[b], &mut gain[b], how);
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
