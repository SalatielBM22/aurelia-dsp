// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2026 Henrik Enquist (CamillaDSP dither & noise shaping coefficients, GPL-3.0-or-later OR MPL-2.0)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation TPDF Dither and Psychoacoustic Noise Shaping (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Noise-shaping filter coefficients extracted from CamillaDSP (`src/filters/dither.rs`):
//! - Lipshitz, Vanderkooy & Wannamaker (1991)
//! - Wannamaker F-weighted (1992)
//! - Sebastian Gesemann (44.1 kHz & 48 kHz)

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

const LIPSHITZ_441: [f32; 5] = [2.033, -2.165, 1.959, -1.590, 0.6149];
const FWEIGHTED_441: [f32; 9] = [
    2.412, -3.370, 3.937, -4.174, 3.353, -2.205, 1.281, -0.569, 0.0847,
];
const GESEMANN_441: [f32; 8] = [
    2.2061, -0.4706, -0.2534, -0.6214, 1.0587, 0.0676, -0.6054, -0.2738,
];
const GESEMANN_48: [f32; 8] = [
    2.2374, -0.7339, -0.1251, -0.6033, 0.903, 0.0116, -0.5853, -0.2571,
];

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
    fn next_tpdf(&mut self) -> f32 {
        self.next_unit() + self.next_unit()
    }
}

/// Zero-allocation stereo TPDF dither + noise shaper for 16-bit or 24-bit quantization.
#[derive(Clone, Copy)]
pub struct StereoDither {
    profile: DitherProfile,
    scale_fact: f32,
    inv_scale: f32,
    rng_l: Xorshift64,
    rng_r: Xorshift64,
    err_l: [f32; MAX_SHAPER_TAPS],
    err_r: [f32; MAX_SHAPER_TAPS],
    pos: usize,
}

impl StereoDither {
    /// Creates a new ditherer targeting `bits` resolution (e.g. `16` or `24`).
    pub fn new(bits: u32, profile: DitherProfile) -> Self {
        let bits = bits.clamp(8, 24);
        let scale_fact = (1u64 << (bits - 1)) as f32;
        Self {
            profile,
            scale_fact,
            inv_scale: 1.0 / scale_fact,
            rng_l: Xorshift64::new(0xA5A5_1234_5678_9ABC),
            rng_r: Xorshift64::new(0x5A5A_CBA9_8765_4321),
            err_l: [0.0; MAX_SHAPER_TAPS],
            err_r: [0.0; MAX_SHAPER_TAPS],
            pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.err_l = [0.0; MAX_SHAPER_TAPS];
        self.err_r = [0.0; MAX_SHAPER_TAPS];
        self.pos = 0;
    }

    #[inline]
    fn coeffs(&self) -> &'static [f32] {
        match self.profile {
            DitherProfile::FlatTpdf => &[],
            DitherProfile::Lipshitz441 => &LIPSHITZ_441,
            DitherProfile::FWeighted441 => &FWEIGHTED_441,
            DitherProfile::Gesemann441 => &GESEMANN_441,
            DitherProfile::Gesemann48 => &GESEMANN_48,
        }
    }

    /// Applies noise-shaped TPDF dithering and quantization to stereo `f32` buffers in-place.
    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let coeffs = self.coeffs();
        let taps = coeffs.len();
        let sc = self.scale_fact;
        let inv = self.inv_scale;

        for i in 0..n {
            let mut sl = left[i] * sc;
            let mut sr = right[i] * sc;

            if taps > 0 {
                let mut fb_l = 0.0f32;
                let mut fb_r = 0.0f32;
                let mut idx = self.pos;
                for &c in coeffs {
                    idx = if idx == 0 { MAX_SHAPER_TAPS - 1 } else { idx - 1 };
                    fb_l += c * self.err_l[idx];
                    fb_r += c * self.err_r[idx];
                }
                sl -= fb_l;
                sr -= fb_r;
            }

            let ql = libm::roundf(sl + self.rng_l.next_tpdf());
            let qr = libm::roundf(sr + self.rng_r.next_tpdf());

            if taps > 0 {
                self.err_l[self.pos] = ql - sl;
                self.err_r[self.pos] = qr - sr;
                self.pos = (self.pos + 1) % MAX_SHAPER_TAPS;
            }

            left[i] = (ql * inv).clamp(-1.0, 1.0);
            right[i] = (qr * inv).clamp(-1.0, 1.0);
        }
    }
}
