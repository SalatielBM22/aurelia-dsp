// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Virtual bass: harmonics that let a small loudspeaker suggest a note it cannot play.
//!
//! The ear assigns to the harmonics 2f, 3f, 4f, 5f the pitch of the missing f. The bass below the
//! cutoff is taken as mono and split in three bands, and each band is divided by its own peak,
//! which turns a tone into `cos x`. The Chebyshev polynomial `T_n(cos x) = cos nx` then gives
//! harmonic `n` exactly, in phase and free of aliasing, and multiplying by the peak again keeps
//! the balance the same at every level.
//!
//! Any such nonlinearity also makes sum and difference tones of two notes. The bands keep them
//! down for notes far apart: measured against the harmonics, -13 dB for 45 + 100 Hz, -7 dB for
//! 40 + 70 Hz, -3 to -5 dB for notes a fifth apart, and as loud as the harmonics for two notes
//! in one band.
//
// shortcut: removing intermodulation inside a band needs the pitch of each note (a phase vocoder
// or a tracker), which costs latency or CPU.

use core::f64::consts::FRAC_1_SQRT_2;

use crate::eq::{SvfMode, TptSvfStereo};
use crate::module::{DspModule, Param};
use crate::simd::db_to_lin;

/// The two crossovers between the three bands, as fractions of the cutoff.
const EDGES: [f64; 2] = [0.45, 0.7];
/// Sections of an eighth-order Linkwitz-Riley: a fourth-order Butterworth, twice.
const EIGHTH_Q: [f64; 4] = [0.541_196_1, 1.306_563, 0.541_196_1, 1.306_563];

/// Peak of the present and the previous half cycle: for a tone it is the amplitude, from the first
/// full half cycle on and without ripple.
#[derive(Clone, Copy, Default)]
struct Peak {
    running: f32,
    previous: f32,
    positive: bool,
}

impl Peak {
    fn push(&mut self, x: f32) -> f32 {
        let positive = x > 0.0;
        if positive != self.positive {
            (self.previous, self.running, self.positive) = (self.running, 0.0, positive);
        }
        self.running = self.running.max(x.abs());
        self.running.max(self.previous)
    }
}

/// `T2..T5` weighted, each less its value at zero: the peak changes at zero crossings, and there
/// the sum has to be zero for that not to be a step. (What this adds at 0 Hz is filtered out.)
#[inline]
fn chebyshev(u: f32, weight: &[f32; 4]) -> f32 {
    let s = u * u;
    weight[0] * 2.0 * s
        + weight[1] * u * (4.0 * s - 3.0)
        + weight[2] * 8.0 * s * (s - 1.0)
        + weight[3] * u * ((16.0 * s - 20.0) * s + 5.0)
}

type Fourth = [TptSvfStereo; 2];

#[inline]
fn fourth(filter: &mut Fourth, left: f32, right: f32) -> (f32, f32) {
    let (left, right) = filter[0].process_sample(left, right);
    filter[1].process_sample(left, right)
}

#[inline]
fn mono(sections: &mut [TptSvfStereo], x: f32) -> f32 {
    sections
        .iter_mut()
        .fold(x, |x, section| section.process_sample(x, 0.0).0)
}

#[derive(Clone, Copy)]
pub struct VirtualBass {
    fs: f64,
    /// Cutoff, harmonics, slope and removal as set, in the order of [`Self::PARAMS`].
    setting: [f32; 4],
    gain: f32,
    weight: [f32; 4],
    /// Linkwitz-Riley crossover of each channel at the cutoff: `low + high` is flat.
    low: Fourth,
    high: Fourth,
    /// Below and above each of the [`EDGES`].
    below: [[TptSvfStereo; 4]; 2],
    above: [[TptSvfStereo; 4]; 2],
    /// All-pass of the second crossover for the band that does not go through it: without it,
    /// the harmonics of a note near the first edge partly cancel.
    align: [TptSvfStereo; 2],
    peak: [Peak; 3],
    /// Keeps the harmonics above the cutoff and below five times it.
    floor: Fourth,
    ceiling: TptSvfStereo,
}

impl VirtualBass {
    pub const PARAMS: &'static [Param] = &[
        Param::new("cutoff", "Hz", 50.0, 250.0, 120.0),
        Param::new("harmonics", "dB", -24.0, 12.0, 0.0),
        Param::new("slope", "dB", 0.0, 18.0, 6.0),
        Param::new("remove bass", "", 0.0, 1.0, 0.0),
    ];

    pub fn new(fs: f64) -> Self {
        let mut bass = Self {
            fs,
            setting: [0.0; 4],
            gain: 1.0,
            weight: [0.0; 4],
            low: Fourth::default(),
            high: Fourth::default(),
            below: Default::default(),
            above: Default::default(),
            align: Default::default(),
            peak: [Peak::default(); 3],
            floor: Fourth::default(),
            ceiling: TptSvfStereo::default(),
        };
        bass.set_params(120.0, 0.0, 6.0, 0.0);
        bass
    }

    /// `cutoff_hz` is where the loudspeaker gives up (`50..=250`); `harmonics_db` their level
    /// against the bass they stand for; `slope_db` how much weaker each is than the one below;
    /// `remove` (`0..=1`) how much of the original bass to take away. NaN or infinity is ignored.
    pub fn set_params(&mut self, cutoff_hz: f32, harmonics_db: f32, slope_db: f32, remove: f32) {
        let asked = [cutoff_hz, harmonics_db, slope_db, remove];
        if !asked.iter().all(|v| v.is_finite()) {
            return;
        }
        let mut setting = asked;
        for (value, param) in setting.iter_mut().zip(Self::PARAMS) {
            *value = value.clamp(param.min, param.max);
        }
        let cutoff = setting[0];
        let retune = cutoff != self.setting[0];
        self.setting = setting;
        self.gain = db_to_lin(setting[1]);
        let step = db_to_lin(-setting[2]);
        let mut weight = 1.0;
        for slot in &mut self.weight {
            *slot = weight;
            weight *= step;
        }
        if retune {
            let fc = f64::from(cutoff);
            let crossover = [
                (&mut self.low, SvfMode::Lowpass),
                (&mut self.high, SvfMode::Highpass),
                (&mut self.floor, SvfMode::Highpass),
            ];
            for (filter, mode) in crossover {
                for section in filter {
                    section.set_params(self.fs, mode, fc, FRAC_1_SQRT_2, 0.0);
                }
            }
            for (edge, at) in EDGES.into_iter().enumerate() {
                for (i, q) in EIGHTH_Q.into_iter().enumerate() {
                    self.below[edge][i].set_params(self.fs, SvfMode::Lowpass, at * fc, q, 0.0);
                    self.above[edge][i].set_params(self.fs, SvfMode::Highpass, at * fc, q, 0.0);
                }
            }
            for (section, q) in self.align.iter_mut().zip(EIGHTH_Q) {
                section.set_params(self.fs, SvfMode::Allpass, EDGES[1] * fc, q, 0.0);
            }
            self.ceiling
                .set_params(self.fs, SvfMode::Lowpass, 5.0 * fc, FRAC_1_SQRT_2, 0.0);
        }
    }

    pub fn reset(&mut self) {
        let crossovers = [&mut self.low, &mut self.high, &mut self.floor].into_iter().flatten();
        let bands = self.below.iter_mut().chain(&mut self.above).flatten();
        let rest = self.align.iter_mut().chain([&mut self.ceiling]);
        crossovers.chain(bands).chain(rest).for_each(TptSvfStereo::reset);
        self.peak = [Peak::default(); 3];
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let keep = 1.0 - self.setting[3];
        for (l, r) in left.iter_mut().zip(right) {
            let (low_l, low_r) = fourth(&mut self.low, *l, *r);
            let (high_l, high_r) = fourth(&mut self.high, *l, *r);
            let bass = 0.5 * (low_l + low_r);
            let lowest = mono(&mut self.align, mono(&mut self.below[0], bass));
            let rest = mono(&mut self.above[0], bass);
            let bands = [lowest, mono(&mut self.below[1], rest), mono(&mut self.above[1], rest)];
            let mut made = 0.0;
            for (band, peak) in bands.into_iter().zip(&mut self.peak) {
                let amplitude = peak.push(band);
                if amplitude > 1e-9 {
                    made += amplitude * chebyshev(band / amplitude, &self.weight);
                }
            }
            let made = fourth(&mut self.floor, made, 0.0).0;
            let added = self.gain * self.ceiling.process_sample(made, 0.0).0;
            *l = high_l + keep * low_l + added;
            *r = high_r + keep * low_r + added;
        }
    }
}

impl DspModule for VirtualBass {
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
        let mut setting = self.setting;
        if let Some(slot) = setting.get_mut(index) {
            *slot = value;
            let [cutoff, harmonics, slope, remove] = setting;
            self.set_params(cutoff, harmonics, slope, remove);
        }
    }
}
