// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Fixed-point biquad for targets without an FPU.

/// Saturating Q1.31 Direct Form I biquad. Coefficients share one binary point, chosen so the
/// largest fits in `i32` (the role of CMSIS-DSP `postShift`). Outputs are fed back as Q1.63 (the
/// CMSIS-DSP "32x64" form): feeding back rounded Q1.31 left zero-input limit cycles at -89 dBFS
/// for 20 Hz sections. The accumulator is `i128`.
#[derive(Clone, Copy, Default)]
pub struct BiquadQ31 {
    b0: i32,
    b1: i32,
    b2: i32,
    a1: i32,
    a2: i32,
    frac_bits: u32,
    x1: i32,
    x2: i32,
    y1: i64,
    y2: i64,
}

impl BiquadQ31 {
    pub fn from_f64_coeffs(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        let largest = [b0, b1, b2, a1, a2].iter().fold(0.0f64, |m, &v| m.max(libm::fabs(v)));
        let mut frac_bits = 30u32;
        while frac_bits > 0 && largest * (1u64 << frac_bits) as f64 > i32::MAX as f64 {
            frac_bits -= 1;
        }
        let quantize = |v: f64| -> i32 {
            (libm::round(v * (1u64 << frac_bits) as f64) as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32
        };
        Self {
            b0: quantize(b0),
            b1: quantize(b1),
            b2: quantize(b2),
            a1: quantize(-a1),
            a2: quantize(-a2),
            frac_bits,
            x1: 0,
            x2: 0,
            y1: 0,
            y2: 0,
        }
    }

    #[inline]
    pub fn process_sample(&mut self, x: i32) -> i32 {
        let forward = |c: i32, v: i32| i128::from(i64::from(c) * i64::from(v));
        // c * y with y in Q1.63, as two 32 x 32 products.
        let back = |c: i32, y: i64| {
            (i128::from(i64::from(c) * (y >> 32)) << 32) + i128::from(i64::from(c) * (y & 0xffff_ffff))
        };
        let numerator = forward(self.b0, x) + forward(self.b1, self.x1) + forward(self.b2, self.x2);
        let acc = (numerator << 32) + back(self.a1, self.y1) + back(self.a2, self.y2);
        let half = (1i128 << self.frac_bits) >> 1;
        let y = ((acc + half) >> self.frac_bits).clamp(i128::from(i32::MIN) << 32, i128::from(i32::MAX) << 32) as i64;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        ((y + (1 << 31)) >> 32) as i32
    }
}
