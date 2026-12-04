// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2020 Shin Fukuse / bakuage & Bogware damp (ITU-R BS.1770 4x true-peak concept, MIT / AGPL-3.0-or-later)
// SPDX-FileCopyrightText: 2021 Geraint Luff / Signalsmith Audio Ltd. (PeakHold O(1) & BoxFilter lookahead smoothing, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation 4× True-Peak Lookahead Brickwall Limiter (`#![no_std]`, `#![forbid(unsafe_code)]`).
//! Detects with the ITU-R BS.1770-5 Annex 2 bank by default; a custom 4×12 bank may be supplied.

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
        0.001_708_984_375_0, 0.010_986_328_125_0, -0.019_653_320_312_5, 0.033_203_125_000_0,
        -0.059_448_242_187_5, 0.137_329_101_562_5, 0.972_167_968_750_0, -0.102_294_921_875_0,
        0.047_607_421_875_0, -0.026_611_328_125_0, 0.014_892_578_125_0, -0.008_300_781_250_0,
    ],
    [
        -0.029_174_804_687_5, 0.029_296_875_000_0, -0.051_757_812_500_0, 0.089_111_328_125_0,
        -0.166_503_906_250_0, 0.465_087_890_625_0, 0.779_785_156_250_0, -0.200_317_382_812_5,
        0.101_562_500_000_0, -0.058_227_539_062_5, 0.033_081_054_687_5, -0.018_920_898_437_5,
    ],
    [
        -0.018_920_898_437_5, 0.033_081_054_687_5, -0.058_227_539_062_5, 0.101_562_500_000_0,
        -0.200_317_382_812_5, 0.779_785_156_250_0, 0.465_087_890_625_0, -0.166_503_906_250_0,
        0.089_111_328_125_0, -0.051_757_812_500_0, 0.029_296_875_000_0, -0.029_174_804_687_5,
    ],
    [
        -0.008_300_781_250_0, 0.014_892_578_125_0, -0.026_611_328_125_0, 0.047_607_421_875_0,
        -0.102_294_921_875_0, 0.972_167_968_750_0, 0.137_329_101_562_5, -0.059_448_242_187_5,
        0.033_203_125_000_0, -0.019_653_320_312_5, 0.010_986_328_125_0, 0.001_708_984_375_0,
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

#[derive(Clone, Copy)]
struct StaticPeakHold {
    buf: [f32; MAX_LOOKAHEAD + 1],
    head: usize,
    len: usize,
}

impl StaticPeakHold {
    fn new(len: usize) -> Self {
        Self {
            buf: [0.0; MAX_LOOKAHEAD + 1],
            head: 0,
            len: len.clamp(1, MAX_LOOKAHEAD + 1),
        }
    }

    fn reset(&mut self) {
        self.buf = [0.0; MAX_LOOKAHEAD + 1];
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
            tp_l: TruePeakDetector4x::default(),
            tp_r: TruePeakDetector4x::default(),
            delay_l: [0.0; MAX_LOOKAHEAD],
            delay_r: [0.0; MAX_LOOKAHEAD],
            delay_pos: 0,
            peak_hold: StaticPeakHold::new(MIN_LOOKAHEAD + 1),
            env_gain: 1.0,
            ramp: [1.0; MAX_LOOKAHEAD],
            ramp_pos: 0,
            ramp_len: MIN_LOOKAHEAD - (DETECTOR_SPAN - 1),
            ramp_sum: (MIN_LOOKAHEAD - (DETECTOR_SPAN - 1)) as f64,
            gain_reduction_db: 0.0,
        };
        lim.configure(lim.fs, -1.0, 50.0, 2.5);
        lim
    }

    /// Replaces the detector bank. It should be a linear-phase interpolator: a minimum-phase bank
    /// reshapes transients before measuring them and can under-read their true peak.
    pub fn set_polyphase_bank(&mut self, polyphase: [[f32; 12]; 4]) {
        self.tp_l.set_polyphase(polyphase);
        self.tp_r.set_polyphase(polyphase);
    }

    /// A call with any non-finite argument is ignored: a NaN ceiling would switch limiting off.
    pub fn configure(&mut self, fs: f64, ceiling_db: f32, release_ms: f32, lookahead_ms: f32) {
        if !(fs.is_finite() && [ceiling_db, release_ms, lookahead_ms].iter().all(|v| v.is_finite())) {
            return;
        }
        self.fs = fs.max(8_000.0);
        self.ceiling_db = ceiling_db.clamp(-24.0, 0.0);
        self.ceiling_lin = db_to_lin(self.ceiling_db - 0.06);
        self.release_ms = release_ms.clamp(5.0, 2000.0);
        self.release_coef = libm::expf(-1000.0 / (self.release_ms * (self.fs as f32)));

        let la = (libm::roundf((lookahead_ms.clamp(0.5, 5.0) * (self.fs as f32)) / 1000.0) as usize)
            .clamp(MIN_LOOKAHEAD, MAX_LOOKAHEAD);
        self.lookahead_samples = la;
        self.ramp_len = la - (DETECTOR_SPAN - 1);
        self.peak_hold = StaticPeakHold::new(la + 1);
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
        self.ramp = [1.0; MAX_LOOKAHEAD];
        self.ramp_pos = 0;
        self.ramp_sum = self.ramp_len as f64;
        self.gain_reduction_db = 0.0;
    }

    #[inline]
    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32], post_gain: f32) {
        let n = left.len().min(right.len());
        let la = self.lookahead_samples;
        let ceil = self.ceiling_lin;
        let mut gain = (self.ramp_sum / self.ramp_len as f64) as f32;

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

            // Gain smoothing as in Signalsmith's limiter: hold the requirement over the whole
            // lookahead, follow it down at once and back up with the release, then average. The
            // ramp finishes `DETECTOR_SPAN` samples before the peak leaves the delay line.
            let window_peak = self.peak_hold.push_and_max(tp);
            let required_gain = if window_peak > ceil {
                ceil / window_peak
            } else {
                1.0
            };

            self.env_gain = if required_gain < self.env_gain {
                required_gain
            } else {
                required_gain + self.release_coef * (self.env_gain - required_gain)
            };

            // Exact in f64: every term is an f32 gain, so the running sum does not drift.
            self.ramp_sum += f64::from(self.env_gain) - f64::from(self.ramp[self.ramp_pos]);
            self.ramp[self.ramp_pos] = self.env_gain;
            self.ramp_pos += 1;
            if self.ramp_pos >= self.ramp_len {
                self.ramp_pos = 0;
            }
            gain = (self.ramp_sum / self.ramp_len as f64) as f32;

            left[i] = flush_denormal(dl * gain);
            right[i] = flush_denormal(dr * gain);
        }

        self.gain_reduction_db = 20.0 * libm::log10f(gain.max(1e-6));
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
