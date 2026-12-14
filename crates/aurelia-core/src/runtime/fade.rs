// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Ramps and crossfades of stereo blocks.

/// Longest stretch run at once while something is being crossfaded.
pub(crate) const CHUNK: usize = 64;

/// Shape of every slot crossfade: 0 to 1 with no slope at either end, so that it has no corners to
/// hear.
#[inline]
pub(crate) fn smooth_step(x: f32) -> f32 {
    x * x * (3.0 - 2.0 * x)
}

/// Half-cosine `C^1` envelope: 0 to 1 with zero derivative at both endpoints, used by Mute-Swap.
#[inline]
pub(crate) fn half_cosine(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    0.5 - 0.5 * libm::cosf(core::f32::consts::PI * t)
}

/// Applies `smooth_step(gain(i))`, 0 to 1 along the fade, to sample `i`.
pub(crate) fn ramp(left: &mut [f32], right: &mut [f32], gain: impl Fn(usize) -> f32) {
    for (i, (a, b)) in left.iter_mut().zip(right).enumerate() {
        let g = smooth_step(gain(i));
        *a *= g;
        *b *= g;
    }
}

/// Applies `half_cosine(gain(i))`, 0 to 1 along the fade, to sample `i`.
pub(crate) fn ramp_cosine(left: &mut [f32], right: &mut [f32], gain: impl Fn(usize) -> f32) {
    for (i, (a, b)) in left.iter_mut().zip(right).enumerate() {
        let g = half_cosine(gain(i));
        *a *= g;
        *b *= g;
    }
}

/// Mixes the block with `other`: `share(i)` 0 is all `other`, 1 all block.
pub(crate) fn crossfade(left: &mut [f32], right: &mut [f32], other: &[[f32; CHUNK]; 2], share: impl Fn(usize) -> f32) {
    for (i, ((a, b), (&oa, &ob))) in left
        .iter_mut()
        .zip(right)
        .zip(other[0].iter().zip(&other[1]))
        .enumerate()
    {
        let s = smooth_step(share(i));
        *a = oa + s * (*a - oa);
        *b = ob + s * (*b - ob);
    }
}

/// A copy of at most [`CHUNK`] samples.
pub(crate) fn copy(left: &[f32], right: &[f32]) -> [[f32; CHUNK]; 2] {
    let mut out = [[0.0; CHUNK]; 2];
    copy_into(&mut out, left, right);
    out
}

/// [`copy`] into `out`, without a temporary on the stack.
pub(crate) fn copy_into(out: &mut [[f32; CHUNK]; 2], left: &[f32], right: &[f32]) {
    for (to, from) in out.iter_mut().zip([left, right]) {
        to.iter_mut().zip(from).for_each(|(to, &from)| *to = from);
    }
}
