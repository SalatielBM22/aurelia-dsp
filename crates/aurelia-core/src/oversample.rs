// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! 4x oversampling around a memoryless nonlinearity: two linear-phase half-band stages with
//! Kaiser-windowed sinc taps (90 dB). Flat to 20 kHz at 48 kHz; the round trip delays the signal
//! by [`LATENCY_SAMPLES`] samples.
//!
//! shortcut: 4x without antiderivative antialiasing, so hard drive on loud highs still aliases
//! (see the README for the figures); 4x at every sample rate.

use core::f64::consts::PI;

pub(crate) const LATENCY_SAMPLES: f32 = 40.0;

/// Modified Bessel function of the first kind, order zero.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..32 {
        term *= (0.5 * x / f64::from(k)) * (0.5 * x / f64::from(k));
        sum += term;
    }
    sum
}

/// One 2x stage. `N` counts the taps off the centre (a multiple of 4); the others are zero and
/// the centre is one half.
#[derive(Clone, Copy)]
struct Halfband<const N: usize> {
    taps: [f32; N],
    /// Input history of the interpolator, written twice so that a window is always contiguous.
    up: [[f32; N]; 2],
    up_pos: usize,
    /// The same for the odd samples entering the decimator.
    odd: [[f32; N]; 2],
    odd_pos: usize,
    /// Delay of the even samples entering the decimator (the first `N / 2` slots are used).
    even: [f32; N],
    even_pos: usize,
}

/// Dot product in four lanes so that it vectorizes.
#[inline]
fn dot<const N: usize>(a: &[f32; N], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 4];
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for i in 0..4 {
            acc[i] += x[i] * y[i];
        }
    }
    (acc[0] + acc[2]) + (acc[1] + acc[3])
}

/// Appends `x` and returns the ring position after it, where the oldest sample sits.
#[inline]
fn push<const N: usize>(ring: &mut [[f32; N]; 2], pos: usize, x: f32) -> usize {
    ring[0][pos] = x;
    ring[1][pos] = x;
    (pos + 1) % N
}

impl<const N: usize> Halfband<N> {
    fn new() -> Self {
        let beta = 0.1102 * (90.0 - 8.7);
        // Offsets from the centre are the odd numbers -(N - 1), .., N - 1.
        let tap = |j: usize| {
            let n = (2 * j) as f64 - (N - 1) as f64;
            let r = n / (N - 1) as f64;
            let window = bessel_i0(beta * libm::sqrt(1.0 - r * r)) / bessel_i0(beta);
            0.5 * libm::sin(0.5 * PI * n) / (0.5 * PI * n) * window
        };
        let sum: f64 = (0..N).map(tap).sum();
        let mut taps = [0.0f32; N];
        for (j, t) in taps.iter_mut().enumerate() {
            // Normalized so that DC passes at exactly unity gain.
            *t = (tap(j) * 0.5 / sum) as f32;
        }
        Self {
            taps,
            up: [[0.0; N]; 2],
            up_pos: 0,
            odd: [[0.0; N]; 2],
            odd_pos: 0,
            even: [0.0; N],
            even_pos: 0,
        }
    }

    fn reset(&mut self) {
        self.up = [[0.0; N]; 2];
        self.odd = [[0.0; N]; 2];
        self.even = [0.0; N];
        (self.up_pos, self.odd_pos, self.even_pos) = (0, 0, 0);
    }

    /// One sample in, two out.
    #[inline]
    fn up(&mut self, x: f32) -> [f32; 2] {
        self.up_pos = push(&mut self.up, self.up_pos, x);
        let window = &self.up.as_flattened()[self.up_pos..self.up_pos + N];
        [2.0 * dot(&self.taps, window), window[N / 2]]
    }

    /// Two samples in, one out.
    #[inline]
    fn down(&mut self, even: f32, odd: f32) -> f32 {
        self.even[self.even_pos] = even;
        self.even_pos = (self.even_pos + 1) % (N / 2);
        let delayed = self.even[self.even_pos];
        self.odd_pos = push(&mut self.odd, self.odd_pos, odd);
        let window = &self.odd.as_flattened()[self.odd_pos..self.odd_pos + N];
        dot(&self.taps, window) + 0.5 * delayed
    }
}

/// One channel of the 4x path.
#[derive(Clone, Copy)]
pub(crate) struct Oversampler4 {
    a: Halfband<36>,
    b: Halfband<12>,
    /// The filters take 39.75 samples; one more at four times the rate makes the delay whole, so
    /// that a plain delay line can stand in for the saturator when it is off.
    late: f32,
}

impl Oversampler4 {
    pub(crate) fn new() -> Self {
        Self {
            a: Halfband::new(),
            b: Halfband::new(),
            late: 0.0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.a.reset();
        self.b.reset();
        self.late = 0.0;
    }

    /// Applies `f` at four times the sample rate, to the four samples of one input at once so
    /// that it can vectorize.
    #[inline]
    pub(crate) fn process(&mut self, x: f32, f: impl Fn(&mut [f32; 4])) -> f32 {
        let two = self.a.up(x);
        let mut four = [0.0; 4];
        for (v, out) in two.into_iter().zip(four.as_chunks_mut::<2>().0) {
            *out = self.b.up(v);
        }
        f(&mut four);
        let four = [core::mem::replace(&mut self.late, four[3]), four[0], four[1], four[2]];
        let two = [self.b.down(four[0], four[1]), self.b.down(four[2], four[3])];
        self.a.down(two[0], two[1])
    }
}
