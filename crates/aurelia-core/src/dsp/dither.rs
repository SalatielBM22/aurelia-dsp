// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2026 Henrik Enquist (CamillaDSP dither & noise shaping coefficients, GPL-3.0-or-later OR MPL-2.0)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation TPDF Dither and Psychoacoustic Noise Shaping (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Noise-shaping filter coefficients as in CamillaDSP (`src/filters/dither.rs`):
//! - Lipshitz, Vanderkooy & Wannamaker (1991), FIR
//! - Wannamaker F-weighted (1992), FIR
//! - Sebastian Gesemann (44.1 kHz & 48 kHz), **IIR**: 4 feed-forward + 4 feedback taps,
//!   the topology of SoX `dither.c` / `dither.h` (`flow_iir_4`)
//!
//! The quantizer runs in `f64`: at 24 bits an `f32` sum cannot hold the dither without bias.

use crate::simd::flush_denormal;

/// Supported psychoacoustic noise-shaping profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherProfile {
    /// Plain Triangular Probability Density Function (TPDF) without noise shaping.
    FlatTpdf,
    /// Lipshitz 5-tap minimally audible noise shaping (44.1 kHz).
    Lipshitz441,
    /// Wannamaker 9-tap F-weighted noise shaping (44.1 kHz).
    FWeighted441,
    /// Gesemann 8-tap noise shaping (44.1 kHz).
    Gesemann441,
    /// Gesemann 8-tap noise shaping (48 kHz).
    Gesemann48,
}

impl DitherProfile {
    /// The profile the core starts with at `fs`. Shapers are designed for one rate each; anywhere
    /// else they put the noise in the wrong band, so other rates get plain TPDF.
    pub fn for_sample_rate(fs: f64) -> Self {
        if libm::fabs(fs - 44_100.0) < 0.5 {
            Self::Gesemann441
        } else if libm::fabs(fs - 48_000.0) < 0.5 {
            Self::Gesemann48
        } else {
            Self::FlatTpdf
        }
    }
}

const LIPSHITZ_441: [f64; 5] = [2.033, -2.165, 1.959, -1.590, 0.6149];
const FWEIGHTED_441: [f64; 9] = [2.412, -3.370, 3.937, -4.174, 3.353, -2.205, 1.281, -0.569, 0.0847];
const GESEMANN_441: [f64; 8] = [2.2061, -0.4706, -0.2534, -0.6214, 1.0587, 0.0676, -0.6054, -0.2738];
const GESEMANN_48: [f64; 8] = [2.2374, -0.7339, -0.1251, -0.6033, 0.903, 0.0116, -0.5853, -0.2571];

const MAX_SHAPER_TAPS: usize = 9;

/// Deterministic zero-alloc xorshift64* PRNG for TPDF dither.
#[derive(Clone, Copy)]
struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed },
        }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
    }

    /// Returns a uniform float in `[-0.5, 0.5)`.
    #[inline]
    fn next_unit(&mut self) -> f32 {
        let u = (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0);
        u - 0.5
    }

    /// Returns TPDF noise in `[-1.0, 1.0)` (sum of two independent uniform samples).
    #[inline]
    fn next_tpdf(&mut self) -> f64 {
        f64::from(self.next_unit()) + f64::from(self.next_unit())
    }
}

/// Zero-allocation stereo TPDF dither + noise shaper for 16-bit or 24-bit quantization.
#[derive(Clone, Copy)]
pub struct StereoDither {
    profile: DitherProfile,
    scale_fact: f64,
    rng_l: Xorshift64,
    rng_r: Xorshift64,
    err_l: [f64; MAX_SHAPER_TAPS],
    err_r: [f64; MAX_SHAPER_TAPS],
    fb_l: [f64; MAX_SHAPER_TAPS],
    fb_r: [f64; MAX_SHAPER_TAPS],
    pos: usize,
}

impl StereoDither {
    /// Creates a new ditherer targeting `bits` resolution (e.g. `16` or `24`).
    pub fn new(bits: u32, profile: DitherProfile) -> Self {
        let bits = bits.clamp(8, 24);
        let scale_fact = (1u64 << (bits - 1)) as f64;
        Self {
            profile,
            scale_fact,
            rng_l: Xorshift64::new(0xA5A5_1234_5678_9ABC),
            rng_r: Xorshift64::new(0x5A5A_CBA9_8765_4321),
            err_l: [0.0; MAX_SHAPER_TAPS],
            err_r: [0.0; MAX_SHAPER_TAPS],
            fb_l: [0.0; MAX_SHAPER_TAPS],
            fb_r: [0.0; MAX_SHAPER_TAPS],
            pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.err_l = [0.0; MAX_SHAPER_TAPS];
        self.err_r = [0.0; MAX_SHAPER_TAPS];
        self.fb_l = [0.0; MAX_SHAPER_TAPS];
        self.fb_r = [0.0; MAX_SHAPER_TAPS];
        self.pos = 0;
    }

    /// `(feed-forward taps on past errors, feedback taps on past filter outputs)`.
    #[inline]
    fn coeffs(&self) -> (&'static [f64], &'static [f64]) {
        match self.profile {
            DitherProfile::FlatTpdf => (&[], &[]),
            DitherProfile::Lipshitz441 => (&LIPSHITZ_441, &[]),
            DitherProfile::FWeighted441 => (&FWEIGHTED_441, &[]),
            DitherProfile::Gesemann441 => GESEMANN_441.split_at(4),
            DitherProfile::Gesemann48 => GESEMANN_48.split_at(4),
        }
    }

    /// Applies noise-shaped TPDF dithering and quantization to stereo `f32` buffers in-place.
    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let (ff, fb) = self.coeffs();
        let sc = self.scale_fact;

        for i in 0..n {
            let mut sl = f64::from(flush_denormal(left[i])) * sc;
            let mut sr = f64::from(flush_denormal(right[i])) * sc;

            let (mut out_l, mut out_r) = (0.0f64, 0.0f64);
            for (taps, hist_l, hist_r, sign) in
                [(ff, &self.err_l, &self.err_r, 1.0), (fb, &self.fb_l, &self.fb_r, -1.0)]
            {
                let mut idx = self.pos;
                for &c in taps {
                    // Always below MAX_SHAPER_TAPS; `min` lets the compiler see it.
                    idx = (if idx == 0 { MAX_SHAPER_TAPS - 1 } else { idx - 1 }).min(MAX_SHAPER_TAPS - 1);
                    out_l += sign * c * hist_l[idx];
                    out_r += sign * c * hist_r[idx];
                }
            }
            sl -= out_l;
            sr -= out_r;

            let ql = libm::round(sl + self.rng_l.next_tpdf());
            let qr = libm::round(sr + self.rng_r.next_tpdf());

            let pos = self.pos.min(MAX_SHAPER_TAPS - 1);
            self.err_l[pos] = ql - sl;
            self.err_r[pos] = qr - sr;
            self.fb_l[pos] = out_l;
            self.fb_r[pos] = out_r;
            self.pos = (pos + 1) % MAX_SHAPER_TAPS;

            // Two's-complement range: the positive rail is one code short of full scale.
            left[i] = (ql.clamp(-sc, sc - 1.0) / sc) as f32;
            right[i] = (qr.clamp(-sc, sc - 1.0) / sc) as f32;
        }
    }
}
