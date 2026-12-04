// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2021 Geraint Luff / Signalsmith Audio Ltd. (cheapEnergyCrossfade, MIT)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Safe `fearless_simd` kernels, IEEE-754 denormal guards, Q1.31 saturating arithmetic,
//! and energy-preserving crossfades (`#![no_std]`, zero-alloc, `#![forbid(unsafe_code)]`).

use fearless_simd::{Level, Simd, SimdBase, dispatch, f32x4};

/// Subnormal guard threshold (`2^-63`, approx -379 dBFS), matching `rtconv-simd`.
pub const DENORMAL_GUARD: f32 = 1.0842022e-19;

#[inline]
pub fn detect_level() -> Level {
    Level::try_detect().unwrap_or_else(Level::baseline)
}

#[inline]
pub fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || libm::fabsf(x) < DENORMAL_GUARD {
        0.0
    } else {
        x
    }
}

#[inline]
pub fn flush_denormal_f64(x: f64) -> f64 {
    if !x.is_finite() || libm::fabs(x) < DENORMAL_GUARD as f64 {
        0.0
    } else {
        x
    }
}

#[inline]
pub fn db_to_lin(db: f32) -> f32 {
    libm::powf(10.0, db * 0.05)
}

#[inline]
pub fn lin_to_db(x: f32) -> f32 {
    20.0 * libm::log10f(libm::fabsf(x).max(1e-18))
}

#[inline]
pub fn f32_to_q31(x: f32) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    let clamped = x.clamp(-1.0, 1.0);
    if clamped <= -1.0 {
        i32::MIN
    } else if clamped >= 1.0 {
        i32::MAX
    } else {
        let scaled = libm::round((clamped as f64) * 2_147_483_648.0) as i64;
        scaled.clamp(i32::MIN as i64, i32::MAX as i64) as i32
    }
}

#[inline]
pub fn q31_to_f32(x: i32) -> f32 {
    ((x as f64) * (1.0 / 2_147_483_648.0)) as f32
}

#[inline]
pub fn q31_mul(a: i32, b: i32) -> i32 {
    let prod = (a as i64) * (b as i64) + (1i64 << 30);
    (prod >> 31).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

#[inline]
pub fn q31_add(a: i32, b: i32) -> i32 {
    a.saturating_add(b)
}

#[inline]
pub fn cheap_energy_crossfade(x: f32) -> (f32, f32) {
    let x = x.clamp(0.0, 1.0);
    let x2 = 1.0 - x;
    let a = x * x2;
    let b = a * (1.0 + 1.4186 * a);
    let c = b + x;
    let d = b + x2;
    (c * c, d * d)
}

#[inline]
pub fn scale_in_place(level: Level, buf: &mut [f32], gain: f32) {
    dispatch!(level, simd => scale_impl(simd, buf, gain));
}

#[inline(always)]
fn scale_impl<S: Simd>(simd: S, buf: &mut [f32], gain: f32) {
    let g = <f32x4<S> as SimdBase<S>>::splat(simd, gain);
    let (chunks, rem) = buf.as_chunks_mut::<4>();
    for c in chunks {
        (f32x4::from_slice(simd, c) * g).store_slice(c);
    }
    for x in rem {
        *x *= gain;
    }
}

#[inline]
pub fn accumulate_in_place(level: Level, dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    dispatch!(level, simd => accum_impl(simd, &mut dst[..n], &src[..n]));
}

#[inline(always)]
fn accum_impl<S: Simd>(simd: S, dst: &mut [f32], src: &[f32]) {
    let n4 = (dst.len() / 4) * 4;
    let mut i = 0;
    while i < n4 {
        let vd = f32x4::from_slice(simd, &dst[i..i + 4]);
        let vs = f32x4::from_slice(simd, &src[i..i + 4]);
        (vd + vs).store_slice(&mut dst[i..i + 4]);
        i += 4;
    }
    while i < dst.len() {
        dst[i] += src[i];
        i += 1;
    }
}
