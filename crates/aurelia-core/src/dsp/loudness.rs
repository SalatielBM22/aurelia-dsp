// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2011 Jan Kokemüller (libebur128 K-weighting parameters, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! ITU-R BS.1770-5 stereo loudness (K-weighting, 400 ms blocks, both gates) and a slow automatic
//! leveler built on it.
//!
//! The standard tabulates the K-weighting only at 48 kHz; other rates are redesigned from the
//! analog parameters used by libebur128, which reproduce the table. Gated blocks are kept as a
//! histogram of 0.1 LU bins holding their exact energies, so memory does not grow with playing
//! time; only the place of the relative gate is rounded to a bin.

use core::f64::consts::PI;

use crate::simd::{db_to_lin, flush_denormal_f64};

const ABSOLUTE_GATE_LUFS: f64 = -70.0;
const BINS: usize = 800;
const BINS_PER_LU: f64 = 10.0;
/// 100 ms steps in the 3 s short-term window.
const SHORT_TERM: usize = 30;
/// 100 ms steps in a 400 ms block.
const MOMENTARY: usize = 4;

fn lufs(energy: f64) -> f64 {
    if energy > 0.0 {
        -0.691 + 10.0 * libm::log10(energy)
    } else {
        f64::NEG_INFINITY
    }
}

/// `[b0, b1, b2, a1, a2]` of the high shelf and the high-pass.
fn k_weighting(fs: f64) -> [[f64; 5]; 2] {
    let k = libm::tan(PI * 1_681.974_450_955_533 / fs);
    let q = 0.707_175_236_955_419_6;
    let vh = libm::pow(10.0, 3.999_843_853_973_347 / 20.0);
    let vb = libm::pow(vh, 0.499_666_774_154_541_6);
    let a0 = 1.0 + k / q + k * k;
    let shelf = [
        (vh + vb * k / q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / q + k * k) / a0,
    ];
    let k = libm::tan(PI * 38.135_470_876_024_44 / fs);
    let q = 0.500_327_037_323_877_3;
    let a0 = 1.0 + k / q + k * k;
    let highpass = [1.0, -2.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0];
    [shelf, highpass]
}

#[derive(Clone, Copy)]
pub struct LoudnessMeter {
    stages: [[f64; 5]; 2],
    /// Transposed direct form II states, per channel and stage.
    state: [[[f64; 2]; 2]; 2],
    step_len: u32,
    step_count: u32,
    step_energy: f64,
    /// Mean-square of the last steps, newest at `pos - 1`.
    steps: [f64; SHORT_TERM],
    pos: usize,
    filled: usize,
    gated_count: [u32; BINS],
    gated_energy: [f64; BINS],
}

impl LoudnessMeter {
    pub fn new(fs: f64) -> Self {
        let fs = fs.max(8_000.0);
        Self {
            stages: k_weighting(fs),
            state: [[[0.0; 2]; 2]; 2],
            step_len: libm::round(fs * 0.1) as u32,
            step_count: 0,
            step_energy: 0.0,
            steps: [0.0; SHORT_TERM],
            pos: 0,
            filled: 0,
            gated_count: [0; BINS],
            gated_energy: [0.0; BINS],
        }
    }

    /// Forgets everything measured so far.
    pub fn reset(&mut self) {
        self.state = [[[0.0; 2]; 2]; 2];
        (self.step_count, self.step_energy, self.pos, self.filled) = (0, 0.0, 0, 0);
        self.steps = [0.0; SHORT_TERM];
        self.gated_count = [0; BINS];
        self.gated_energy = [0.0; BINS];
    }

    pub fn process(&mut self, left: &[f32], right: &[f32]) {
        for (&l, &r) in left.iter().zip(right) {
            self.push(l, r);
        }
    }

    /// Adds one frame; `true` when it completes a 100 ms step.
    #[inline]
    fn push(&mut self, left: f32, right: f32) -> bool {
        for (ch, x) in [left, right].into_iter().enumerate() {
            let mut v = flush_denormal_f64(f64::from(x));
            for (c, s) in self.stages.iter().zip(&mut self.state[ch]) {
                let y = flush_denormal_f64(c[0] * v + s[0]);
                s[0] = flush_denormal_f64(c[1] * v - c[3] * y + s[1]);
                s[1] = flush_denormal_f64(c[2] * v - c[4] * y);
                v = y;
            }
            self.step_energy += v * v;
        }
        self.step_count += 1;
        if self.step_count < self.step_len {
            return false;
        }
        // Always below SHORT_TERM; `min` lets the compiler see it.
        let pos = self.pos.min(SHORT_TERM - 1);
        self.steps[pos] = self.step_energy / f64::from(self.step_len);
        self.pos = (pos + 1) % SHORT_TERM;
        self.filled = (self.filled + 1).min(SHORT_TERM);
        (self.step_count, self.step_energy) = (0, 0.0);
        if self.filled >= MOMENTARY {
            let energy = self.mean_of_last(MOMENTARY);
            let loudness = lufs(energy);
            if loudness >= ABSOLUTE_GATE_LUFS {
                let bin = (((loudness - ABSOLUTE_GATE_LUFS) * BINS_PER_LU) as usize).min(BINS - 1);
                self.gated_count[bin] = self.gated_count[bin].saturating_add(1);
                self.gated_energy[bin] += energy;
            }
        }
        true
    }

    fn mean_of_last(&self, count: usize) -> f64 {
        let sum: f64 = (1..=count)
            .map(|k| self.steps[(self.pos + SHORT_TERM - k) % SHORT_TERM])
            .sum();
        sum / count as f64
    }

    /// Loudness of the last 400 ms; minus infinity for silence or before 400 ms have been heard.
    pub fn momentary_lufs(&self) -> f32 {
        if self.filled < MOMENTARY {
            return f32::NEG_INFINITY;
        }
        lufs(self.mean_of_last(MOMENTARY)) as f32
    }

    /// Loudness of the last 3 s (of what there is, from 400 ms on).
    pub fn short_term_lufs(&self) -> f32 {
        if self.filled < MOMENTARY {
            return f32::NEG_INFINITY;
        }
        lufs(self.mean_of_last(self.filled)) as f32
    }

    /// Gated loudness since the last [`Self::reset`]. Walks the histogram: call it for a meter,
    /// not once per sample.
    pub fn integrated_lufs(&self) -> f32 {
        let mean_from = |first: usize| {
            let count: u64 = self.gated_count[first..].iter().map(|&c| u64::from(c)).sum();
            let energy: f64 = self.gated_energy[first..].iter().sum();
            if count == 0 { 0.0 } else { energy / count as f64 }
        };
        let relative_gate = lufs(mean_from(0)) - 10.0;
        let first = if relative_gate > ABSOLUTE_GATE_LUFS {
            (libm::round((relative_gate - ABSOLUTE_GATE_LUFS) * BINS_PER_LU) as usize).min(BINS - 1)
        } else {
            0
        };
        lufs(mean_from(first)) as f32
    }
}

/// Momentary loudness under which the leveler holds its gain, so that pauses are not pulled up.
const HOLD_BELOW_LUFS: f32 = -50.0;

/// Turns sources of different level into one loudness: follows the 3 s loudness of its input,
/// rising at 1 dB/s and falling at 6 dB/s. It does not limit; keep the limiter after it.
#[derive(Clone, Copy)]
pub struct Leveler {
    meter: LoudnessMeter,
    target_lufs: f32,
    max_boost_db: f32,
    wanted_db: f32,
    gain: f64,
    rise: f64,
    fall: f64,
    release: f64,
}

impl Leveler {
    pub fn new(fs: f64) -> Self {
        let fs = fs.max(8_000.0);
        let per_sample = |db_per_s: f64| libm::pow(10.0, db_per_s / (20.0 * fs));
        Self {
            meter: LoudnessMeter::new(fs),
            target_lufs: -16.0,
            max_boost_db: 12.0,
            wanted_db: 0.0,
            gain: 1.0,
            rise: per_sample(1.0),
            fall: per_sample(-6.0),
            // Switching off must be quick.
            release: per_sample(40.0),
        }
    }

    /// Target `-30..=-8` LUFS, boost cap `0..=20` dB. A non-finite value is ignored.
    pub fn set_params(&mut self, target_lufs: f32, max_boost_db: f32) {
        if target_lufs.is_finite() && max_boost_db.is_finite() {
            self.target_lufs = target_lufs.clamp(-30.0, -8.0);
            self.max_boost_db = max_boost_db.clamp(0.0, 20.0);
            self.wanted_db = self.wanted_db.min(self.max_boost_db);
        }
    }

    /// Loudness of the input, before the leveling gain. Runs whether leveling is on or not.
    pub fn meter(&self) -> &LoudnessMeter {
        &self.meter
    }

    /// Starts the measurement over; the gain stays where it is until there is something new.
    pub fn reset_meter(&mut self) {
        self.meter.reset();
    }

    pub fn gain_db(&self) -> f32 {
        20.0 * libm::log10(self.gain) as f32
    }

    pub fn reset(&mut self) {
        self.meter.reset();
        self.wanted_db = 0.0;
        self.gain = 1.0;
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32], enabled: bool) {
        let mut wanted = if enabled {
            f64::from(db_to_lin(self.wanted_db))
        } else {
            1.0
        };
        for (l, r) in left.iter_mut().zip(right) {
            if self.meter.push(*l, *r) && self.meter.momentary_lufs() > HOLD_BELOW_LUFS {
                self.wanted_db = (self.target_lufs - self.meter.short_term_lufs()).clamp(-24.0, self.max_boost_db);
                if enabled {
                    wanted = f64::from(db_to_lin(self.wanted_db));
                }
            }
            if self.gain != wanted {
                let (up, down) = if enabled {
                    (self.rise, self.fall)
                } else {
                    (self.release, 1.0 / self.release)
                };
                self.gain = if self.gain < wanted {
                    (self.gain * up).min(wanted)
                } else {
                    (self.gain * down).max(wanted)
                };
            }
            *l = (f64::from(*l) * self.gain) as f32;
            *r = (f64::from(*r) * self.gain) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ITU-R BS.1770-5, tables 1 and 2.
    #[test]
    fn the_48_khz_filters_are_the_tabulated_ones() {
        let table = [
            [
                1.535_124_859_586_97,
                -2.691_696_189_406_38,
                1.198_392_810_852_85,
                -1.690_659_293_182_41,
                0.732_480_774_215_85,
            ],
            [1.0, -2.0, 1.0, -1.990_047_454_833_98, 0.990_072_250_366_21],
        ];
        for (got, want) in k_weighting(48_000.0).iter().flatten().zip(table.iter().flatten()) {
            assert!(libm::fabs(got - want) < 1e-9, "{got} {want}");
        }
    }
}
