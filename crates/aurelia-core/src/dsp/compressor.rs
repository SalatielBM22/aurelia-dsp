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
//! - frequency: pseudo multiresolution on an undersampled frame (`compressor/spectral.rs`); crossovers two
//!   thirds of an octave wide.
//!
//! The time domain adds no delay. The frequency domain delays by its frame: 1280 samples at 44.1
//! and 48 kHz, 2560 at 96 kHz, 5120 at 192 kHz. A change of domain is taken up by the chain, which
//! crossfades from a copy of the compressor as it was (see [`DspModule::pending`]).
//!
//! [`DspModule::pending`]: crate::DspModule::pending

mod controls;
mod spectral;

use core::f64::consts::PI;

use rtconv_simd::fft::{FftEngine, FftSize, MicroFft};
use spectral::Spectral;

use crate::AureliaError;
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
        Self {
            threshold_db: -24.0,
            ratio: 2.5,
            lift_below_db: -45.0,
            lift_ratio: 1.5,
            makeup_db: 0.0,
        }
    }
}

impl CompressorBand {
    /// Gain in dB the static curve asks for at a steady `level_db` (AES17 dBFS), before makeup:
    /// what the band settles to, and what a user interface draws. A 6 dB soft knee rounds both
    /// thresholds; the upward part fades in over the 10 dB above -75 dB.
    #[inline]
    pub fn static_gain_db(&self, level_db: f32) -> f32 {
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

/// `f32` words [`Compressor3::prepare`] needs at `fs`.
pub fn compressor_workspace_len(fs: f64) -> usize {
    spectral::workspace_len(crate::sizing_rate(fs))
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
    let target = band.static_gain_db(10.0 * libm::log10f(power + 1e-20));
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
    /// The domain in use and the one asked for.
    active: SplitDomain,
    wanted: SplitDomain,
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
    /// [`Self::try_prepare`], `None` on error.
    pub fn prepare(fs: f64, workspace: &'a mut [f32]) -> Option<Self> {
        Self::try_prepare(fs, workspace).ok()
    }

    /// Starts in the time domain.
    ///
    /// # Errors
    /// [`AureliaError::InvalidSampleRate`] for `fs` outside `8_000.0..=384_000.0`,
    /// [`AureliaError::WorkspaceTooSmall`] for a workspace shorter than [`compressor_workspace_len`].
    pub fn try_prepare(fs: f64, workspace: &'a mut [f32]) -> Result<Self, AureliaError> {
        let fs = crate::error::checked_sample_rate(fs)?;
        let (required, provided) = (compressor_workspace_len(fs), workspace.len());
        crate::error::check_workspace(required, provided)?;
        // Past the checks above it has nothing left to refuse.
        let spectral =
            Spectral::prepare(fs, workspace).ok_or(AureliaError::WorkspaceTooSmall { required, provided })?;
        let silent = Ballistics {
            detector: 0.0,
            attack: 0.0,
            release: 0.0,
        };
        let mut compressor = Self {
            fs,
            active: SplitDomain::Time,
            wanted: SplitDomain::Time,
            crossover_hz: CROSSOVER_HZ,
            split: [0.0; 2],
            low: [[0.0; 2]; 2],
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
        Ok(compressor)
    }

    /// The frequency domain delays by a frame, the time domain not at all, so a change is not
    /// made here: [`Self::process_in_place`] takes it up at once, and the chain crossfades to it.
    pub fn set_domain(&mut self, domain: SplitDomain) {
        self.wanted = domain;
    }

    /// The domain asked for.
    pub fn domain(&self) -> SplitDomain {
        self.wanted
    }

    /// Where the low band ends (`40..=1000` Hz) and where the high one starts (`1000..=16000` Hz).
    /// A non-finite value is ignored. May be changed while audio runs.
    pub fn set_crossovers(&mut self, low_hz: f32, high_hz: f32) {
        if !(low_hz.is_finite() && high_hz.is_finite()) {
            return;
        }
        self.crossover_hz = [low_hz.clamp(40.0, 1_000.0), high_hz.clamp(1_000.0, 16_000.0)];
        let fs = self.fs;
        self.split = self
            .crossover_hz
            .map(|hz| (1.0 - libm::exp(-2.0 * PI * f64::from(hz) / fs)) as f32);
        // The spectral weights cost more: once per frame at most, when next needed.
        self.retune = true;
    }

    pub fn crossovers(&self) -> [f32; 2] {
        self.crossover_hz
    }

    /// Band `0` is below the first crossover, `1` between them, `2` above the second. An unknown
    /// index or a non-finite value is ignored.
    pub fn set_band(&mut self, index: usize, band: CompressorBand) {
        let values = [
            band.threshold_db,
            band.ratio,
            band.lift_below_db,
            band.lift_ratio,
            band.makeup_db,
        ];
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
        self.levels[self.active as usize]
            .gain
            .get(index)
            .copied()
            .unwrap_or(0.0)
    }

    /// Delay of the domain in use, in samples: it follows [`Self::domain`] once the chain has
    /// processed a block.
    pub fn latency_samples(&self) -> usize {
        self.domain_latency(self.active)
    }

    /// Delay of the domain asked for, in samples.
    pub fn target_latency_samples(&self) -> usize {
        self.domain_latency(self.wanted)
    }

    fn domain_latency(&self, domain: SplitDomain) -> usize {
        match domain {
            SplitDomain::Time => 0,
            SplitDomain::Frequency => spectral::latency(self.fs),
        }
    }

    /// Becomes a copy of `other`, signal and all; both must be for the same sample rate.
    pub(crate) fn copy_from(&mut self, other: &Compressor3<'_>) {
        (self.active, self.wanted) = (other.active, other.wanted);
        (self.crossover_hz, self.split, self.low, self.retune) =
            (other.crossover_hz, other.split, other.low, other.retune);
        (self.bands, self.times_ms, self.ballistics, self.levels) =
            (other.bands, other.times_ms, other.ballistics, other.levels);
        (self.applied, self.slope, self.count) = (other.applied, other.slope, other.count);
        self.spectral.copy_from(&other.spectral);
    }

    pub fn reset(&mut self) {
        self.low = [[0.0; 2]; 2];
        self.spectral.reset();
        self.levels = [Levels::default(); 2];
        self.applied = [1.0; 3];
        self.slope = [0.0; 3];
        self.count = 0;
    }

    /// [`Self::process_in_place_with_fft`] with the portable scalar FFT, for use on its own.
    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.process_in_place_with_fft(&MicroFft, left, right);
    }

    /// Processes with `fft` for the frequency domain: an engine planned for
    /// [`Self::spectral_fft_size`] that needs at most `N` words of scratch.
    pub fn process_in_place_with_fft(&mut self, fft: &dyn FftEngine, left: &mut [f32], right: &mut [f32]) {
        self.take_up();
        self.run(fft, left, right);
    }

    /// The transform size the frequency domain uses at `fs`.
    pub fn spectral_fft_size(fs: f64) -> Option<FftSize> {
        spectral::fft_size(crate::valid_sample_rate(fs)?)
    }

    /// Processes in the domain in use, whatever has been asked for since.
    pub(crate) fn run(&mut self, fft: &dyn FftEngine, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let (left, right) = (&mut left[..n], &mut right[..n]);
        match self.active {
            SplitDomain::Time => self.process_time(left, right),
            SplitDomain::Frequency => self.process_frequency(fft, left, right),
        }
    }

    /// Takes up the domain asked for: its split starts empty, with the levels of the other one.
    fn take_up(&mut self) {
        if self.wanted == self.active {
            return;
        }
        self.active = self.wanted;
        self.levels[self.active as usize] = self.levels[self.active.other() as usize];
        match self.active {
            SplitDomain::Time => {
                self.low = [[0.0; 2]; 2];
                self.count = 0;
                self.slope = [0.0; 3];
                let gain = self.levels[SplitDomain::Time as usize].gain;
                self.applied = core::array::from_fn(|b| factor(&self.bands[b], gain[b]));
            }
            SplitDomain::Frequency => self.spectral.reset(),
        }
    }

    fn process_frequency(&mut self, fft: &dyn FftEngine, left: &mut [f32], right: &mut [f32]) {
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
            self.spectral.frame(fft, |level| {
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
