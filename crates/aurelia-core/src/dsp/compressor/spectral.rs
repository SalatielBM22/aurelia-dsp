// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The frequency-domain split: pseudo multiresolution on an undersampled frame (the technique
//! JamesDSP's compander offers under that name; this is an independent implementation).
//!
//! One STFT frame of `n` samples every `n / 8`. For detection the spectrum is smoothed along
//! frequency, forwards and backwards, more the higher the bin. In time that is a window around the
//! middle of the frame which shortens as the frequency rises: the whole frame at the bottom, two
//! hops at the top (any shorter and samples would pass between frames unseen). The gains go on
//! the unsmoothed spectrum and only the middle two hops of each frame are resynthesized, so the
//! delay is half a frame and a hop, and with equal gains the output is the input, delayed.

use core::f64::consts::{PI, TAU};

use rtconv_simd::fft::{FftEngine, FftSize};

/// A detection window spans this many periods of its frequency.
const PERIODS: f64 = 8.0;
/// Half the width of a crossover: a third of an octave, and never less than two bins.
const HALF_WIDTH: f64 = 1.259_921;

pub(super) fn frame_len(fs: f64) -> usize {
    // The same resolution in hertz at every sample rate.
    2048 * (libm::ceil(fs / 48_000.0) as usize).clamp(1, 4).next_power_of_two()
}

/// Samples from input to output.
pub(super) fn latency(fs: f64) -> usize {
    let n = frame_len(fs);
    n / 2 + n / 8
}

fn size(n: usize) -> Option<FftSize> {
    FftSize::from_len(n).ok()
}

/// The transform the frames at `fs` need, for the host to plan.
pub(super) fn fft_size(fs: f64) -> Option<FftSize> {
    size(frame_len(fs))
}

pub(super) fn workspace_len(fs: f64) -> usize {
    let n = frame_len(fs);
    let (hop, bins) = (n / 8, n / 2 + 1);
    // Room for an engine that works in the caller's scratch (`N`); others need none.
    let scratch = size(n).map_or(0, FftSize::scratch_len);
    // History of two channels, window and time frame; synthesis window; per bin: smoothing, scale,
    // two weights, two complex spectra, a smoothed one and the power; overlap and output.
    4 * n + 2 * hop + 11 * bins + 4 * hop + scratch
}

pub(super) struct Spectral<'a> {
    size: FftSize,
    fs: f64,
    n: usize,
    hop: usize,
    bins: usize,
    /// Samples into the present hop, and the oldest sample of the history rings.
    pos: usize,
    oldest: usize,
    history: &'a mut [f32],
    window: &'a mut [f32],
    time: &'a mut [f32],
    synthesis: &'a mut [f32],
    smoothing: &'a mut [f32],
    scale: &'a mut [f32],
    low: &'a mut [f32],
    high: &'a mut [f32],
    spectrum: &'a mut [f32],
    smoothed: &'a mut [f32],
    power: &'a mut [f32],
    overlap: &'a mut [f32],
    output: &'a mut [f32],
    scratch: &'a mut [f32],
}

fn take<'a>(memory: &mut &'a mut [f32], len: usize) -> &'a mut [f32] {
    let (head, rest) = core::mem::take(memory).split_at_mut(len);
    *memory = rest;
    head
}

impl<'a> Spectral<'a> {
    pub(super) fn prepare(fs: f64, mut memory: &'a mut [f32]) -> Option<Self> {
        let n = frame_len(fs);
        let (hop, bins) = (n / 8, n / 2 + 1);
        let size = size(n)?;
        let scratch_len = size.scratch_len();
        if memory.len() < workspace_len(fs) {
            return None;
        }
        memory.fill(0.0);
        let m = &mut memory;
        let mut s = Self {
            size,
            fs,
            n,
            hop,
            bins,
            pos: 0,
            oldest: 0,
            history: take(m, 2 * n),
            window: take(m, n),
            time: take(m, n),
            synthesis: take(m, 2 * hop),
            smoothing: take(m, bins),
            scale: take(m, bins),
            low: take(m, bins),
            high: take(m, bins),
            spectrum: take(m, 4 * bins),
            smoothed: take(m, 2 * bins),
            power: take(m, bins),
            overlap: take(m, 2 * hop),
            output: take(m, 2 * hop),
            scratch: take(m, scratch_len),
        };
        s.design();
        Some(s)
    }

    /// The windows, and per bin how much to smooth and how to read the power back.
    fn design(&mut self) {
        let (n, hop) = (self.n, self.hop);
        for (i, w) in self.window.iter_mut().enumerate() {
            *w = (0.5 - 0.5 * libm::cos(TAU * i as f64 / n as f64)) as f32;
        }
        for (j, w) in self.synthesis.iter_mut().enumerate() {
            // Two of these a hop apart add to one, once the analysis window is divided out.
            let fade = 0.5 - 0.5 * libm::cos(PI * j as f64 / hop as f64);
            *w = (fade / f64::from(self.window[n / 2 - hop + j])) as f32;
        }
        // Borrowed for the table of cosines.
        for (i, c) in self.time.iter_mut().enumerate() {
            *c = libm::cos(TAU * i as f64 / n as f64) as f32;
        }
        // Bins share few distinct coefficients; unsmoothed, the energy is that of a Hann window.
        let mut known = (0.0f32, 0.375 * n as f64);
        for k in 0..self.bins {
            let hz = k as f64 * self.fs / n as f64;
            let length = (PERIODS * self.fs / hz.max(1.0)).clamp(2.0 * hop as f64, n as f64);
            // The one-pole whose taper in time is down to one half a quarter window from the
            // middle, where a Hann window of that length is.
            let a = if length >= n as f64 {
                0.0
            } else {
                let c = 2.0 - libm::cos(TAU * 0.25 * length / n as f64);
                c - libm::sqrt(c * c - 1.0)
            };
            let a = a as f32;
            // Energy of the window this bin really sees.
            if a != known.0 {
                let mut energy = 0.0f64;
                for (i, &w) in self.window.iter().enumerate() {
                    let from_middle = (i + n / 2) % n;
                    let taper = (1.0 - a) * (1.0 - a) / (1.0 + a * a - 2.0 * a * self.time[from_middle]);
                    energy += f64::from(w * taper) * f64::from(w * taper);
                }
                known = (a, energy);
            }
            let energy = known.1;
            let sides = if k == 0 || k == n / 2 { 1.0 } else { 2.0 };
            self.smoothing[k] = a;
            self.scale[k] = (sides / (n as f64 * energy)) as f32;
        }
    }

    /// Where the low band gives way to the middle one, and the middle one to the high.
    pub(super) fn set_crossovers(&mut self, [first, second]: [f32; 2]) {
        let bin_hz = self.fs / self.n as f64;
        // 1 well below `at`, 0 well above, a raised cosine on a logarithmic axis between.
        let below = |hz: f64, at: f64| {
            let ratio = HALF_WIDTH.max((at + 2.0 * bin_hz) / at);
            if hz <= at / ratio {
                1.0
            } else if hz >= at * ratio {
                0.0
            } else {
                let x = libm::log(hz * ratio / at) / (2.0 * libm::log(ratio));
                0.5 + 0.5 * libm::cos(PI * x)
            }
        };
        for (k, (low, high)) in self.low.iter_mut().zip(self.high.iter_mut()).enumerate() {
            let hz = k as f64 * bin_hz;
            *low = below(hz, f64::from(first)) as f32;
            *high = (1.0 - below(hz, f64::from(second))) as f32;
        }
    }

    /// Takes over the signal and the crossovers of `other`; the windows depend only on the rate.
    pub(super) fn copy_from(&mut self, other: &Spectral<'_>) {
        self.history.copy_from_slice(other.history);
        self.overlap.copy_from_slice(other.overlap);
        self.output.copy_from_slice(other.output);
        self.low.copy_from_slice(other.low);
        self.high.copy_from_slice(other.high);
        (self.pos, self.oldest) = (other.pos, other.oldest);
    }

    pub(super) fn reset(&mut self) {
        self.history.fill(0.0);
        self.overlap.fill(0.0);
        self.output.fill(0.0);
        self.pos = 0;
        self.oldest = 0;
    }

    /// Swaps one stereo sample for one of `latency` samples ago, processed. `true` when a hop is
    /// complete and [`Self::frame`] has to run before the next call.
    #[inline]
    pub(super) fn exchange(&mut self, left: &mut f32, right: &mut f32) -> bool {
        self.history[self.oldest] = *left;
        self.history[self.n + self.oldest] = *right;
        self.oldest = (self.oldest + 1) % self.n;
        *left = self.output[self.pos];
        *right = self.output[self.hop + self.pos];
        self.pos += 1;
        let complete = self.pos == self.hop;
        if complete {
            self.pos = 0;
        }
        complete
    }

    /// Analyses the last `n` samples, asks `gains` for a factor per band given the mean square of
    /// each (the two channels added), and makes the next hop of output. `fft` must need no more
    /// scratch than `N` words; an error leaves the hop silent rather than stale.
    pub(super) fn frame(&mut self, fft: &dyn FftEngine, gains: impl FnOnce([f32; 3]) -> [f32; 3]) {
        let (n, bins) = (self.n, self.bins);
        debug_assert!(fft.scratch_len_f32(self.size) <= self.scratch.len());
        self.power.fill(0.0);
        for channel in 0..2 {
            let history = &self.history[channel * n..(channel + 1) * n];
            let (newer, older) = history.split_at(self.oldest);
            for ((t, &x), &w) in self
                .time
                .iter_mut()
                .zip(older.iter().chain(newer))
                .zip(self.window.iter())
            {
                *t = x * w;
            }
            let (re, im) = self.spectrum[2 * channel * bins..2 * (channel + 1) * bins].split_at_mut(bins);
            // The sizes are the ones the workspace was made for.
            if fft.rfft_forward(self.size, self.time, re, im, self.scratch).is_err() {
                re.fill(0.0);
                im.fill(0.0);
            }
            let (s_re, s_im) = self.smoothed.split_at_mut(bins);
            for (smoothed, spectrum) in [(s_re, &*re), (s_im, &*im)] {
                // Alternating signs move the time origin to the middle of the frame.
                let sign = |k: usize| if k & 1 == 0 { 1.0 } else { -1.0 };
                let mut y = spectrum[0];
                for (k, (out, &a)) in smoothed.iter_mut().zip(self.smoothing.iter()).enumerate() {
                    y = sign(k) * spectrum[k] * (1.0 - a) + a * y;
                    *out = y;
                }
                for (out, &a) in smoothed.iter_mut().zip(self.smoothing.iter()).rev() {
                    y = *out * (1.0 - a) + a * y;
                    *out = y;
                }
                for (power, &v) in self.power.iter_mut().zip(smoothed.iter()) {
                    *power += v * v;
                }
            }
        }
        let mut band = [0.0f32; 3];
        for k in 0..bins {
            let power = self.power[k] * self.scale[k];
            let (low, high) = (self.low[k], self.high[k]);
            band[0] += low * power;
            band[1] += (1.0 - low - high) * power;
            band[2] += high * power;
        }
        let [low_gain, mid_gain, high_gain] = gains(band);
        for channel in 0..2 {
            let (re, im) = self.spectrum[2 * channel * bins..2 * (channel + 1) * bins].split_at_mut(bins);
            for k in 0..bins {
                let gain = mid_gain + self.low[k] * (low_gain - mid_gain) + self.high[k] * (high_gain - mid_gain);
                re[k] *= gain;
                im[k] *= gain;
            }
            if fft.rfft_inverse(self.size, re, im, self.time, self.scratch).is_err() {
                self.time.fill(0.0);
            }
            let middle = &self.time[n / 2 - self.hop..n / 2 + self.hop];
            let (rise, fall) = middle.split_at(self.hop);
            let at = channel * self.hop..(channel + 1) * self.hop;
            let (up, down) = self.synthesis.split_at(self.hop);
            for (((out, tail), (&a, &b)), (&u, &d)) in self.output[at.clone()]
                .iter_mut()
                .zip(self.overlap[at].iter_mut())
                .zip(rise.iter().zip(fall))
                .zip(up.iter().zip(down))
            {
                *out = *tail + a * u;
                *tail = b * d;
            }
        }
    }
}
