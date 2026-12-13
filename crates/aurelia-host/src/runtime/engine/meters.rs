// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Readings of the last block, shared with the control thread as atomics.

use std::sync::atomic::AtomicU32;

/// Readings of the last block. New readings may be added: build one with `Meters::default()`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Meters {
    pub limiter_gain_reduction_db: f32,
    /// Low, middle and high band, without makeup.
    pub compressor_gain_db: [f32; 3],
    pub leveler_gain_db: f32,
    /// Loudness of the input, ahead of the leveler; minus infinity for silence.
    pub momentary_lufs: f32,
    pub short_term_lufs: f32,
    pub integrated_lufs: f32,
    /// Peak of the left and right output over the last block, in dBFS after the limiter and the
    /// dither; minus infinity for silence.
    pub peak_db: [f32; 2],
}

pub(super) type SharedMeters = [AtomicU32; 10];

impl Meters {
    pub(super) fn to_array(self) -> [f32; 10] {
        let [a, b, c] = self.compressor_gain_db;
        let [peak_left, peak_right] = self.peak_db;
        [
            self.limiter_gain_reduction_db,
            a,
            b,
            c,
            self.leveler_gain_db,
            self.momentary_lufs,
            self.short_term_lufs,
            self.integrated_lufs,
            peak_left,
            peak_right,
        ]
    }

    pub(super) fn from_array(
        [
            gr,
            a,
            b,
            c,
            leveler,
            momentary,
            short_term,
            integrated,
            peak_left,
            peak_right,
        ]: [f32; 10],
    ) -> Self {
        Self {
            limiter_gain_reduction_db: gr,
            compressor_gain_db: [a, b, c],
            leveler_gain_db: leveler,
            momentary_lufs: momentary,
            short_term_lufs: short_term,
            integrated_lufs: integrated,
            peak_db: [peak_left, peak_right],
        }
    }
}
