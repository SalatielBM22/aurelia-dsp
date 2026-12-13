// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Safe `fearless_simd` hot-loop kernels for the spectral WOLA compressor stages
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, zero bounds checks or panic edges inside loops).

use fearless_simd::{Level, Simd, SimdBase, dispatch, f32x4};

/// Copies split ring buffer `(older, newer)` multiplied by `win` into `dst`.
#[inline]
pub(super) fn simd_window_copy(level: Level, dst: &mut [f32], older: &[f32], newer: &[f32], win: &[f32]) {
    let split = older.len().min(dst.len()).min(win.len());
    let (dst_a, dst_b) = dst.split_at_mut(split);
    let (win_a, win_b) = win.split_at(split);
    dispatch!(level, simd => {
        mul_copy_impl(simd, dst_a, &older[..split], win_a);
        mul_copy_impl(simd, dst_b, newer, win_b);
    });
}

#[inline(always)]
fn mul_copy_impl<S: Simd>(simd: S, dst: &mut [f32], src: &[f32], win: &[f32]) {
    let n = dst.len().min(src.len()).min(win.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (sc, sr) = src[..n].as_chunks::<4>();
    let (wc, wr) = win[..n].as_chunks::<4>();
    for ((d, s), w) in dc.iter_mut().zip(sc.iter()).zip(wc.iter()) {
        (f32x4::from_slice(simd, s) * f32x4::from_slice(simd, w)).store_slice(d);
    }
    for ((d, &s), &w) in dr.iter_mut().zip(sr.iter()).zip(wr.iter()) {
        *d = s * w;
    }
}

/// Accumulates `power[k] += re[k]^2 + im[k]^2`.
#[inline]
pub(super) fn simd_accum_complex_power(level: Level, power: &mut [f32], re: &[f32], im: &[f32]) {
    dispatch!(level, simd => accum_power_impl(simd, power, re, im));
}

#[inline(always)]
fn accum_power_impl<S: Simd>(simd: S, power: &mut [f32], re: &[f32], im: &[f32]) {
    let n = power.len().min(re.len()).min(im.len());
    let (pc, pr) = power[..n].as_chunks_mut::<4>();
    let (rc, rr) = re[..n].as_chunks::<4>();
    let (ic, ir) = im[..n].as_chunks::<4>();
    for ((p, r), i) in pc.iter_mut().zip(rc.iter()).zip(ic.iter()) {
        let vr = f32x4::from_slice(simd, r);
        let vi = f32x4::from_slice(simd, i);
        let vp = f32x4::from_slice(simd, p);
        (vp + vr * vr + vi * vi).store_slice(p);
    }
    for ((p, &r), &i) in pr.iter_mut().zip(rr.iter()).zip(ir.iter()) {
        *p += r * r + i * i;
    }
}

/// Applies partition-of-unity 3-band gains to complex spectrum `(re, im)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn simd_apply_band_gains(
    level: Level,
    re: &mut [f32],
    im: &mut [f32],
    low_w: &[f32],
    high_w: &[f32],
    low_g: f32,
    mid_g: f32,
    high_g: f32,
) {
    dispatch!(level, simd => apply_band_gains_impl(simd, re, im, low_w, high_w, low_g, mid_g, high_g));
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn apply_band_gains_impl<S: Simd>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    low_w: &[f32],
    high_w: &[f32],
    low_g: f32,
    mid_g: f32,
    high_g: f32,
) {
    let n = re.len().min(im.len()).min(low_w.len()).min(high_w.len());
    let d_low = low_g - mid_g;
    let d_high = high_g - mid_g;
    let v_mid = <f32x4<S> as SimdBase<S>>::splat(simd, mid_g);
    let v_dl = <f32x4<S> as SimdBase<S>>::splat(simd, d_low);
    let v_dh = <f32x4<S> as SimdBase<S>>::splat(simd, d_high);
    let (rc, rr) = re[..n].as_chunks_mut::<4>();
    let (ic, ir) = im[..n].as_chunks_mut::<4>();
    let (lc, lr) = low_w[..n].as_chunks::<4>();
    let (hc, hr) = high_w[..n].as_chunks::<4>();
    for (((r, i), l), h) in rc.iter_mut().zip(ic.iter_mut()).zip(lc.iter()).zip(hc.iter()) {
        let g = v_mid + f32x4::from_slice(simd, l) * v_dl + f32x4::from_slice(simd, h) * v_dh;
        (f32x4::from_slice(simd, r) * g).store_slice(r);
        (f32x4::from_slice(simd, i) * g).store_slice(i);
    }
    for (((r, i), &l), &h) in rr.iter_mut().zip(ir.iter_mut()).zip(lr.iter()).zip(hr.iter()) {
        let g = mid_g + l * d_low + h * d_high;
        *r *= g;
        *i *= g;
    }
}

/// Applies high-band differential gain `high_w[k] * (g_high - 1.0)` for `SpectralDualRes`.
#[inline]
pub(super) fn simd_apply_high_diff_gain(level: Level, re: &mut [f32], im: &mut [f32], high_w: &[f32], diff_g: f32) {
    dispatch!(level, simd => apply_high_diff_impl(simd, re, im, high_w, diff_g));
}

#[inline(always)]
fn apply_high_diff_impl<S: Simd>(simd: S, re: &mut [f32], im: &mut [f32], high_w: &[f32], diff_g: f32) {
    let n = re.len().min(im.len()).min(high_w.len());
    let v_diff = <f32x4<S> as SimdBase<S>>::splat(simd, diff_g);
    let (rc, rr) = re[..n].as_chunks_mut::<4>();
    let (ic, ir) = im[..n].as_chunks_mut::<4>();
    let (hc, hr) = high_w[..n].as_chunks::<4>();
    for ((r, i), h) in rc.iter_mut().zip(ic.iter_mut()).zip(hc.iter()) {
        let g = f32x4::from_slice(simd, h) * v_diff;
        (f32x4::from_slice(simd, r) * g).store_slice(r);
        (f32x4::from_slice(simd, i) * g).store_slice(i);
    }
    for ((r, i), &h) in rr.iter_mut().zip(ir.iter_mut()).zip(hr.iter()) {
        let g = h * diff_g;
        *r *= g;
        *i *= g;
    }
}

/// Overlap-adds `time * win` into split ring slices `(ola_tail, ola_head)`.
#[inline]
pub(super) fn simd_wola_accum(level: Level, ola_tail: &mut [f32], ola_head: &mut [f32], time: &[f32], win: &[f32]) {
    let split = ola_tail.len().min(time.len()).min(win.len());
    let (time_a, time_b) = time.split_at(split);
    let (win_a, win_b) = win.split_at(split);
    dispatch!(level, simd => {
        wola_accum_impl(simd, &mut ola_tail[..split], time_a, win_a);
        wola_accum_impl(simd, ola_head, time_b, win_b);
    });
}

#[inline(always)]
fn wola_accum_impl<S: Simd>(simd: S, dst: &mut [f32], time: &[f32], win: &[f32]) {
    let n = dst.len().min(time.len()).min(win.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (tc, tr) = time[..n].as_chunks::<4>();
    let (wc, wr) = win[..n].as_chunks::<4>();
    for ((d, t), w) in dc.iter_mut().zip(tc.iter()).zip(wc.iter()) {
        let vd = f32x4::from_slice(simd, d);
        let vt = f32x4::from_slice(simd, t);
        let vw = f32x4::from_slice(simd, w);
        (vd + vt * vw).store_slice(d);
    }
    for ((d, &t), &w) in dr.iter_mut().zip(tr.iter()).zip(wr.iter()) {
        *d += t * w;
    }
}
