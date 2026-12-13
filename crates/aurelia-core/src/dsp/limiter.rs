// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2020 Shin Fukuse / bakuage & Bogware damp (ITU-R BS.1770 4x true-peak concept, MIT / AGPL-3.0-or-later)
// SPDX-FileCopyrightText: 2021 Geraint Luff / Signalsmith Audio Ltd. (PeakHold O(1) & BoxFilter lookahead smoothing, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation 4× True-Peak Lookahead Brickwall Limiter (`#![no_std]`, `#![forbid(unsafe_code)]`).
//! Detects with the ITU-R BS.1770-5 Annex 2 bank by default; a custom 4×12 bank may be supplied.
//!
//! The delay is the longest lookahead (5 ms, at most [`MAX_LOOKAHEAD`] samples) whatever the
//! lookahead set, which only says how long the gain takes to come down, and whether it limits or
//! not: neither changing it nor switching the limiter off moves the audio in time.

use crate::runtime::fade::smooth_step;
use crate::simd::{db_to_lin, flush_denormal};

pub const MAX_LOOKAHEAD: usize = 256;
/// Below this the gain ramp is too short next to the 12-sample interpolator to hold the ceiling.
const MIN_LOOKAHEAD: usize = 24;
/// Samples the gain must stay down for one detector window to leave the delay line.
const DETECTOR_SPAN: usize = 11;

/// ITU-R BS.1770-5 Annex 2 interpolator, verbatim (4 phases x 12 taps).
#[allow(clippy::excessive_precision)]
const BS1770_4X_POLYPHASE: [[f32; 12]; 4] = [
    [
        0.001_708_984_375_0,
        0.010_986_328_125_0,
        -0.019_653_320_312_5,
        0.033_203_125_000_0,
        -0.059_448_242_187_5,
        0.137_329_101_562_5,
        0.972_167_968_750_0,
        -0.102_294_921_875_0,
        0.047_607_421_875_0,
        -0.026_611_328_125_0,
        0.014_892_578_125_0,
        -0.008_300_781_250_0,
    ],
    [
        -0.029_174_804_687_5,
        0.029_296_875_000_0,
        -0.051_757_812_500_0,
        0.089_111_328_125_0,
        -0.166_503_906_250_0,
        0.465_087_890_625_0,
        0.779_785_156_250_0,
        -0.200_317_382_812_5,
        0.101_562_500_000_0,
        -0.058_227_539_062_5,
        0.033_081_054_687_5,
        -0.018_920_898_437_5,
    ],
    [
        -0.018_920_898_437_5,
        0.033_081_054_687_5,
        -0.058_227_539_062_5,
        0.101_562_500_000_0,
        -0.200_317_382_812_5,
        0.779_785_156_250_0,
        0.465_087_890_625_0,
        -0.166_503_906_250_0,
        0.089_111_328_125_0,
        -0.051_757_812_500_0,
        0.029_296_875_000_0,
        -0.029_174_804_687_5,
    ],
    [
        -0.008_300_781_250_0,
        0.014_892_578_125_0,
        -0.026_611_328_125_0,
        0.047_607_421_875_0,
        -0.102_294_921_875_0,
        0.972_167_968_750_0,
        0.137_329_101_562_5,
        -0.059_448_242_187_5,
        0.033_203_125_000_0,
        -0.019_653_320_312_5,
        0.010_986_328_125_0,
        0.001_708_984_375_0,
    ],
];

#[derive(Clone, Copy)]
struct TruePeakDetector4x {
    polyphase: [[f32; 12]; 4],
    hist: [f32; 12],
    pos: usize,
}

impl Default for TruePeakDetector4x {
    fn default() -> Self {
        Self {
            polyphase: BS1770_4X_POLYPHASE,
            hist: [0.0; 12],
            pos: 0,
        }
    }
}

impl TruePeakDetector4x {
    #[inline]
    fn set_polyphase(&mut self, polyphase: [[f32; 12]; 4]) {
        self.polyphase = polyphase;
        self.reset();
    }

    #[inline]
    fn reset(&mut self) {
        self.hist = [0.0; 12];
        self.pos = 0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        self.hist[self.pos] = x;
        let mut peak = libm::fabsf(x);
        for phase in &self.polyphase {
            let mut acc = 0.0f32;
            let mut idx = self.pos;
            for &coeff in phase {
                acc += self.hist[idx] * coeff;
                idx = if idx == 0 { 11 } else { idx - 1 };
            }
            let a = libm::fabsf(acc);
            if a > peak {
                peak = a;
            }
        }
        self.pos = if self.pos == 11 { 0 } else { self.pos + 1 };
        peak
    }
}

/// Maximum of the last `len` values in amortised constant time: a ring holding, oldest first,
/// only the values that can still become the maximum, so they never increase.
#[derive(Clone, Copy)]
struct PeakHold {
    value: [f32; MAX_LOOKAHEAD + 1],
    born: [u32; MAX_LOOKAHEAD + 1],
    head: usize,
    count: usize,
    now: u32,
    len: usize,
}

impl PeakHold {
    fn new(len: usize) -> Self {
        Self {
            value: [0.0; MAX_LOOKAHEAD + 1],
            born: [0; MAX_LOOKAHEAD + 1],
            head: 0,
            count: 0,
            now: 0,
            len: len.clamp(1, MAX_LOOKAHEAD + 1),
        }
    }

    fn reset(&mut self) {
        (self.head, self.count, self.now) = (0, 0, 0);
    }

    #[inline]
    fn slot(&self, i: usize) -> usize {
        let at = self.head + i;
        // Never past the ring; `min` lets the compiler see it.
        (if at > MAX_LOOKAHEAD {
            at - (MAX_LOOKAHEAD + 1)
        } else {
            at
        })
        .min(MAX_LOOKAHEAD)
    }

    #[inline]
    fn push_and_max(&mut self, v: f32) -> f32 {
        // One value enters per call, so at most one leaves the window.
        if self.count > 0 && self.now.wrapping_sub(self.born[self.slot(0)]) >= self.len as u32 {
            self.head = self.slot(1);
            self.count -= 1;
        }
        while self.count > 0 && self.value[self.slot(self.count - 1)] <= v {
            self.count -= 1;
        }
        let at = self.slot(self.count);
        self.value[at] = v;
        self.born[at] = self.now;
        self.count += 1;
        self.now = self.now.wrapping_add(1);
        self.value[self.slot(0)]
    }
}

pub struct TruePeakLimiter {
    fs: f64,
    ceiling_db: f32,
    ceiling_lin: f32,
    release_ms: f32,
    release_coef: f32,
    lookahead_samples: usize,
    /// Length of the delay line, set by the sample rate alone.
    delay_len: usize,
    enabled: bool,
    /// How much of the gain reduction is applied: from 0 (off) to `blend_len` (on).
    blend: usize,
    blend_len: usize,
    tp_l: TruePeakDetector4x,
    tp_r: TruePeakDetector4x,
    delay_l: [f32; MAX_LOOKAHEAD],
    delay_r: [f32; MAX_LOOKAHEAD],
    delay_pos: usize,
    peak_hold: PeakHold,
    env_gain: f32,
    ramp: [f32; MAX_LOOKAHEAD],
    ramp_pos: usize,
    ramp_len: usize,
    ramp_sum: f64,
    gain_reduction_db: f32,
}

impl TruePeakLimiter {
    pub fn new(fs: f64) -> Self {
        let mut lim = Self {
            fs: fs.max(8_000.0),
            ceiling_db: -1.0,
            ceiling_lin: db_to_lin(-1.0),
            release_ms: 50.0,
            release_coef: 0.999,
            lookahead_samples: MIN_LOOKAHEAD,
            delay_len: MIN_LOOKAHEAD,
            enabled: true,
            blend: 1,
            blend_len: 1,
            tp_l: TruePeakDetector4x::default(),
            tp_r: TruePeakDetector4x::default(),
            delay_l: [0.0; MAX_LOOKAHEAD],
            delay_r: [0.0; MAX_LOOKAHEAD],
            delay_pos: 0,
            peak_hold: PeakHold::new(MIN_LOOKAHEAD + 1),
            env_gain: 1.0,
            ramp: [1.0; MAX_LOOKAHEAD],
            ramp_pos: 0,
            ramp_len: MIN_LOOKAHEAD - (DETECTOR_SPAN - 1),
            ramp_sum: (MIN_LOOKAHEAD - (DETECTOR_SPAN - 1)) as f64,
            gain_reduction_db: 0.0,
        };
        lim.size_for_rate();
        lim.configure(lim.fs, -1.0, 50.0, 2.5);
        lim
    }

    fn size_for_rate(&mut self) {
        let fs = self.fs as f32;
        self.delay_len = (libm::roundf(5.0 * fs / 1000.0) as usize).clamp(MIN_LOOKAHEAD, MAX_LOOKAHEAD);
        // The 5 ms of the chain's other crossfades, bounded for a nonsense rate (5 ms at 768 kHz).
        self.blend_len = (libm::roundf(5.0 * fs / 1000.0) as usize).clamp(1, 3_840);
        self.blend = if self.enabled { self.blend_len } else { 0 };
        self.peak_hold = PeakHold::new(self.delay_len + 1);
        self.reset();
    }

    /// Whether the gain reduction is applied. The change is crossfaded over 5 ms, or made at once
    /// with `at_once`; the delay stays either way.
    pub fn set_enabled(&mut self, enabled: bool, at_once: bool) {
        self.enabled = enabled;
        if at_once {
            self.blend = if enabled { self.blend_len } else { 0 };
        }
    }

    /// Replaces the detector bank. It should be a linear-phase interpolator: a minimum-phase bank
    /// reshapes transients before measuring them and can under-read their true peak.
    pub fn set_polyphase_bank(&mut self, polyphase: [[f32; 12]; 4]) {
        self.tp_l.set_polyphase(polyphase);
        self.tp_r.set_polyphase(polyphase);
    }

    /// A call with any non-finite argument is ignored: a NaN ceiling would switch limiting off.
    ///
    /// All three may change while audio runs; for up to the lookahead after the ceiling is lowered,
    /// the output may still reach the old one. A new sample rate empties the delay line.
    pub fn configure(&mut self, fs: f64, ceiling_db: f32, release_ms: f32, lookahead_ms: f32) {
        if !(fs.is_finite() && [ceiling_db, release_ms, lookahead_ms].iter().all(|v| v.is_finite())) {
            return;
        }
        let rate_changed = self.fs != fs.max(8_000.0);
        self.fs = fs.max(8_000.0);
        self.ceiling_db = ceiling_db.clamp(-24.0, 0.0);
        self.ceiling_lin = db_to_lin(self.ceiling_db - 0.06);
        self.release_ms = release_ms.clamp(5.0, 2000.0);
        self.release_coef = libm::expf(-1000.0 / (self.release_ms * (self.fs as f32)));

        if rate_changed {
            self.size_for_rate();
        }
        // A new lookahead is taken up by the processing, between two attacks.
        self.lookahead_samples = (libm::roundf((lookahead_ms.clamp(0.5, 5.0) * (self.fs as f32)) / 1000.0) as usize)
            .clamp(MIN_LOOKAHEAD, self.delay_len);
    }

    pub fn set_sample_rate(&mut self, fs: f64) {
        let la_ms = (self.lookahead_samples as f32) * 1000.0 / (self.fs as f32);
        self.configure(fs, self.ceiling_db, self.release_ms, la_ms);
    }

    #[inline]
    pub const fn latency_samples(&self) -> usize {
        self.delay_len
    }

    #[inline]
    pub const fn gain_reduction_db(&self) -> f32 {
        self.gain_reduction_db
    }

    pub fn reset(&mut self) {
        self.tp_l.reset();
        self.tp_r.reset();
        self.delay_l = [0.0; MAX_LOOKAHEAD];
        self.delay_r = [0.0; MAX_LOOKAHEAD];
        self.delay_pos = 0;
        self.peak_hold.reset();
        self.env_gain = 1.0;
        self.ramp = [1.0; MAX_LOOKAHEAD];
        self.ramp_pos = 0;
        self.ramp_len = self.lookahead_samples - (DETECTOR_SPAN - 1);
        self.ramp_sum = self.ramp_len as f64;
        self.gain_reduction_db = 0.0;
        self.blend = if self.enabled { self.blend_len } else { 0 };
    }

    #[inline]
    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32], post_gain: f32) {
        let n = left.len().min(right.len());
        let delay = self.delay_len;
        let ceil = self.ceiling_lin;
        let wanted_ramp = self.lookahead_samples - (DETECTOR_SPAN - 1);
        let mut applied = 1.0f32;

        for i in 0..n {
            let xl = flush_denormal(left[i] * post_gain);
            let xr = flush_denormal(right[i] * post_gain);

            let tp = self.tp_l.process(xl).max(self.tp_r.process(xr));

            // Positions stay inside their rings; `min` lets the compiler see it.
            let at = self.delay_pos.min(MAX_LOOKAHEAD - 1);
            let dl = self.delay_l[at];
            let dr = self.delay_r[at];
            self.delay_l[at] = xl;
            self.delay_r[at] = xr;
            self.delay_pos = at + 1;
            if self.delay_pos >= delay {
                self.delay_pos = 0;
            }

            // Gain smoothing as in Signalsmith's limiter: hold the requirement over the whole
            // delay line, follow it down at once and back up with the release, then average. The
            // ramp finishes before the peak leaves the delay line.
            let window_peak = self.peak_hold.push_and_max(tp);
            let required_gain = if window_peak > ceil { ceil / window_peak } else { 1.0 };

            self.env_gain = if required_gain < self.env_gain {
                required_gain
            } else {
                required_gain + self.release_coef * (self.env_gain - required_gain)
            };

            // A new ramp length starts from the present gain, once no attack is under way: that gain
            // is then low enough for every peak still inside, and nothing steps.
            if self.ramp_len != wanted_ramp {
                let present = (self.ramp_sum / self.ramp_len as f64) as f32;
                if present <= self.env_gain {
                    self.ramp_len = wanted_ramp;
                    if let Some(ramp) = self.ramp.get_mut(..wanted_ramp) {
                        ramp.fill(present);
                    }
                    self.ramp_sum = f64::from(present) * wanted_ramp as f64;
                    self.ramp_pos = 0;
                }
            }
            // Exact in f64: every term is an f32 gain, so the running sum does not drift.
            let at = self.ramp_pos.min(MAX_LOOKAHEAD - 1);
            self.ramp_sum += f64::from(self.env_gain) - f64::from(self.ramp[at]);
            self.ramp[at] = self.env_gain;
            self.ramp_pos = at + 1;
            if self.ramp_pos >= self.ramp_len {
                self.ramp_pos = 0;
            }
            let gain = (self.ramp_sum / self.ramp_len as f64) as f32;

            if self.enabled {
                self.blend = (self.blend + 1).min(self.blend_len);
            } else {
                self.blend = self.blend.saturating_sub(1);
            }
            applied = if self.blend == self.blend_len {
                gain
            } else {
                1.0 + (gain - 1.0) * smooth_step(self.blend as f32 / self.blend_len as f32)
            };

            left[i] = flush_denormal(dl * applied);
            right[i] = flush_denormal(dr * applied);
        }

        self.gain_reduction_db = 20.0 * libm::log10f(applied.max(1e-6));
    }

    pub fn measure_true_peak_db(signal: &[f32]) -> f32 {
        Self::measure_true_peak_db_with(signal, &BS1770_4X_POLYPHASE)
    }

    pub fn measure_true_peak_db_with(signal: &[f32], polyphase: &[[f32; 12]; 4]) -> f32 {
        let mut det = TruePeakDetector4x::default();
        det.set_polyphase(*polyphase);
        let mut peak = 0.0f32;
        for &s in signal {
            let p = det.process(s);
            if p > peak {
                peak = p;
            }
        }
        for _ in 0..12 {
            let p = det.process(0.0);
            if p > peak {
                peak = p;
            }
        }
        20.0 * libm::log10f(peak.max(1e-18))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_peak_hold_matches_a_full_rescan() {
        for len in [1, 2, 25, 121, MAX_LOOKAHEAD + 1] {
            let mut hold = PeakHold::new(len);
            // Starts just short of wrapping its sample counter.
            hold.now = u32::MAX - 500;
            let mut history = [0.0f32; 4096];
            let mut state = 7u32;
            for i in 0..history.len() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                history[i] = match (i / 600) % 3 {
                    // Noise with repeats, a long fall that fills the ring, and a long rise.
                    0 => (state >> 29) as f32,
                    1 => 600.0 - (i % 600) as f32,
                    _ => (i % 600) as f32,
                };
                let expected = history[i.saturating_sub(len - 1)..=i]
                    .iter()
                    .fold(0.0f32, |m, &v| m.max(v));
                assert_eq!(hold.push_and_max(history[i]), expected, "len {len}, sample {i}");
            }
        }
    }
}
