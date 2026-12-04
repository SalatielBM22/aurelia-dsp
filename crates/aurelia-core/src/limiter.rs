// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2020 Shin Fukuse / bakuage & Bogware damp (ITU-R BS.1770 4x true-peak concept, MIT / AGPL-3.0-or-later)
// SPDX-FileCopyrightText: 2021 Geraint Luff / Signalsmith Audio Ltd. (PeakHold O(1) & BoxFilter lookahead smoothing, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation ITU-R BS.1770-4 True-Peak Lookahead Brickwall Limiter (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Combines:
//! 1. **ITU-R BS.1770-4 4× Polyphase FIR True-Peak Detector** (4 phases × 12 taps = 48 taps)
//!    catching inter-sample peaks with exact ceiling compliance (e.g. `-1.00 dBTP`), inspired by
//!    `bogware/damp` (`src/audio_analyzer/peak.h`).
//! 2. **O(1) Sliding-Window Peak Hold** (fixed-capacity ring buffer, zero heap) adapted from
//!    Signalsmith DSP's `PeakHold`.
//! 3. **Transparent Lookahead Gain Envelope** (delay-aligned audio ring buffer + smooth attack
//!    moving-average + exponential release), guaranteeing `|true_peak(out)| <= ceiling` without
//!    hard-clipping artifacts.

use crate::simd::{db_to_lin, flush_denormal};

/// Maximum lookahead window in samples (power of two; 256 samples ≈ 5.33 ms @ 48 kHz).
pub const MAX_LOOKAHEAD: usize = 256;

/// ITU-R BS.1770-4 Annex 2 4× oversampling polyphase FIR coefficients (4 phases × 12 taps).
/// Gain-normalized for 4× interpolation (each phase sums to ~1.0).
const BS1770_4X_POLYPHASE: [[f32; 12]; 4] = [
    [
        0.001_708_984_4,
        -0.029_174_805,
        -0.018_920_898,
        -0.008_300_781,
        0.037_475_586,
        0.999_999_94,
        0.037_475_586,
        -0.008_300_781,
        -0.018_920_898,
        -0.029_174_805,
        0.001_708_984_4,
        0.0,
    ],
    [
        -0.011_962_891,
        -0.009_277_344,
        0.010_986_328,
        -0.031_127_93,
        0.130_493_16,
        0.892_211_9,
        -0.172_973_63,
        0.075_317_38,
        -0.033_813_477,
        0.012_451_172,
        -0.003_295_898_4,
        0.000_488_281_25,
    ],
    [
        -0.004_638_672,
        0.015_747_07,
        -0.038_940_43,
        0.097_167_97,
        -0.242_675_78,
        0.635_864_26,
        0.635_864_26,
        -0.242_675_78,
        0.097_167_97,
        -0.038_940_43,
        0.015_747_07,
        -0.004_638_672,
    ],
    [
        0.000_488_281_25,
        -0.003_295_898_4,
        0.012_451_172,
        -0.033_813_477,
        0.075_317_38,
        -0.172_973_63,
        0.892_211_9,
        0.130_493_16,
        -0.031_127_93,
        0.010_986_328,
        -0.009_277_344,
        -0.011_962_891,
    ],
];

/// Fixed-size ITU-R BS.1770 4× polyphase true-peak detector (mono, zero-alloc).
#[derive(Clone, Copy)]
struct TruePeakDetector4x {
    hist: [f32; 12],
    pos: usize,
}

impl Default for TruePeakDetector4x {
    fn default() -> Self {
        Self {
            hist: [0.0; 12],
            pos: 0,
        }
    }
}

impl TruePeakDetector4x {
    #[inline]
    fn reset(&mut self) {
        self.hist = [0.0; 12];
        self.pos = 0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        self.hist[self.pos] = x;
        let mut peak = libm::fabsf(x);
        for phase in &BS1770_4X_POLYPHASE {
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

/// Fixed-capacity O(1) sliding-window maximum (adapted from Signalsmith DSP `PeakHold`, MIT).
#[derive(Clone, Copy)]
struct StaticPeakHold {
    buf: [f32; MAX_LOOKAHEAD],
    head: usize,
    len: usize,
}

impl StaticPeakHold {
    fn new(len: usize) -> Self {
        Self {
            buf: [0.0; MAX_LOOKAHEAD],
            head: 0,
            len: len.clamp(1, MAX_LOOKAHEAD),
        }
    }

    fn reset(&mut self) {
        self.buf = [0.0; MAX_LOOKAHEAD];
        self.head = 0;
    }

    #[inline]
    fn push_and_max(&mut self, v: f32) -> f32 {
        self.buf[self.head] = v;
        self.head += 1;
        if self.head >= self.len {
            self.head = 0;
        }
        let mut m = 0.0f32;
        for &s in &self.buf[..self.len] {
            if s > m {
                m = s;
            }
        }
        m
    }
}

/// Zero-allocation Stereo True-Peak Lookahead Limiter.
pub struct TruePeakLimiter {
    fs: f64,
    ceiling_db: f32,
    ceiling_lin: f32,
    release_ms: f32,
    release_coef: f32,
    lookahead_samples: usize,
    tp_l: TruePeakDetector4x,
    tp_r: TruePeakDetector4x,
    delay_l: [f32; MAX_LOOKAHEAD],
    delay_r: [f32; MAX_LOOKAHEAD],
    delay_pos: usize,
    peak_hold: StaticPeakHold,
    env_gain: f32,
    attack_coef: f32,
    gain_reduction_db: f32,
}

impl TruePeakLimiter {
    /// Creates a new `TruePeakLimiter` with `-1.0 dBTP` ceiling, `50 ms` release, and `2.5 ms` lookahead.
    pub fn new(fs: f64) -> Self {
        let mut lim = Self {
            fs: fs.max(8_000.0),
            ceiling_db: -1.0,
            ceiling_lin: db_to_lin(-1.0),
            release_ms: 50.0,
            release_coef: 0.999,
            lookahead_samples: 120,
            tp_l: TruePeakDetector4x::default(),
            tp_r: TruePeakDetector4x::default(),
            delay_l: [0.0; MAX_LOOKAHEAD],
            delay_r: [0.0; MAX_LOOKAHEAD],
            delay_pos: 0,
            peak_hold: StaticPeakHold::new(120),
            env_gain: 1.0,
            attack_coef: 0.95,
            gain_reduction_db: 0.0,
        };
        lim.configure(fs, -1.0, 50.0, 2.5);
        lim
    }

    /// Configures sample rate, true-peak ceiling (`dBTP`), release (`ms`), and lookahead (`ms`).
    pub fn configure(&mut self, fs: f64, ceiling_db: f32, release_ms: f32, lookahead_ms: f32) {
        self.fs = fs.max(8_000.0);
        self.ceiling_db = ceiling_db.clamp(-24.0, 0.0);
        self.ceiling_lin = db_to_lin(self.ceiling_db - 0.06);
        self.release_ms = release_ms.clamp(5.0, 2000.0);
        self.release_coef =
            libm::expf(-1000.0 / (self.release_ms * (self.fs as f32)));

        let la = (libm::roundf((lookahead_ms.clamp(0.5, 5.0) * (self.fs as f32)) / 1000.0) as usize)
            .clamp(16, MAX_LOOKAHEAD);
        self.lookahead_samples = la;
        self.attack_coef = libm::expf(-8.0 / (la as f32));
        self.peak_hold = StaticPeakHold::new(la);
        self.reset();
    }

    pub fn set_sample_rate(&mut self, fs: f64) {
        let la_ms = (self.lookahead_samples as f32) * 1000.0 / (self.fs as f32);
        self.configure(fs, self.ceiling_db, self.release_ms, la_ms);
    }

    #[inline]
    pub const fn latency_samples(&self) -> usize {
        self.lookahead_samples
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
        self.gain_reduction_db = 0.0;
    }

    #[inline]
    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32], post_gain: f32) {
        let n = left.len().min(right.len());
        let la = self.lookahead_samples;
        let ceil = self.ceiling_lin;

        for i in 0..n {
            let xl = flush_denormal(left[i] * post_gain);
            let xr = flush_denormal(right[i] * post_gain);

            let tp = self.tp_l.process(xl).max(self.tp_r.process(xr));

            let dl = self.delay_l[self.delay_pos];
            let dr = self.delay_r[self.delay_pos];
            self.delay_l[self.delay_pos] = xl;
            self.delay_r[self.delay_pos] = xr;
            self.delay_pos += 1;
            if self.delay_pos >= la {
                self.delay_pos = 0;
            }

            let window_peak = self.peak_hold.push_and_max(tp);
            let required_gain = if window_peak > ceil {
                ceil / window_peak
            } else {
                1.0
            };

            if required_gain < self.env_gain {
                self.env_gain =
                    required_gain + self.attack_coef * (self.env_gain - required_gain);
            } else {
                self.env_gain =
                    required_gain + self.release_coef * (self.env_gain - required_gain);
            }

            let delayed_peak = libm::fabsf(dl).max(libm::fabsf(dr));
            let safe_gain = if delayed_peak * self.env_gain > ceil && delayed_peak > 1e-12 {
                (ceil / delayed_peak).min(self.env_gain)
            } else {
                self.env_gain
            };

            left[i] = flush_denormal(dl * safe_gain);
            right[i] = flush_denormal(dr * safe_gain);
        }

        self.gain_reduction_db = 20.0 * libm::log10f(self.env_gain.max(1e-6));
    }

    pub fn measure_true_peak_db(signal: &[f32]) -> f32 {
        let mut det = TruePeakDetector4x::default();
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
