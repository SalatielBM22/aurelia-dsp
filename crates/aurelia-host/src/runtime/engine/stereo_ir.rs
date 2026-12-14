// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A stereo impulse response, transformed and ready to play, backed by [`TimeLessNupcConvolver`].
//!
//! Identical left/right responses share one immutable `Arc<PreparedIr>` spectrum across both
//! channels — zero `unsafe`, zero `Owned`, and zero spare convolver duplication.

use std::sync::Arc;

use aurelia_core::AureliaError;
use rtconv_simd::ConvError;

use super::CONVOLVER_BLOCK;
use crate::convolver::{PreparedIr, TimeLessNupcConvolver};
use crate::{decode_wav_stereo, resample_ir};

pub(super) struct Pair {
    pub(super) left: TimeLessNupcConvolver,
    pub(super) right: TimeLessNupcConvolver,
    pub(super) scratch_l: Vec<f32>,
    pub(super) scratch_r: Vec<f32>,
    shared_bytes: usize,
}

/// Where the loudest tap of either response sits: what a linear-phase filter delays by.
fn main_delay(left: &[f32], right: &[f32]) -> usize {
    let peak = |ir: &[f32]| {
        ir.iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map_or((0, 0.0), |(i, v)| (i, v.abs()))
    };
    let (a, b) = (peak(left), peak(right));
    if a.1 >= b.1 { a.0 } else { b.0 }
}

/// A stereo impulse response, transformed and ready to play, with its own memory. Build it on any
/// thread but the audio one (it allocates and runs FFTs) and send it to the engine. It holds one
/// stereo convolver pair (`left`/`right`), sharing `Arc<PreparedIr>` when both channels are
/// identical.
pub struct StereoIr {
    pub(super) pairs: Pair,
    pub(super) warm_up: usize,
}

impl StereoIr {
    /// Fails on an empty or non-finite response.
    pub fn new(left: &[f32], right: &[f32]) -> Result<Self, ConvError> {
        let (prep_l, prep_r, shared_bytes) = if left == right {
            let prep = PreparedIr::new(left)?;
            let bytes = prep.memory_bytes();
            (Arc::clone(&prep), prep, bytes)
        } else {
            let prep_l = PreparedIr::new(left)?;
            let prep_r = PreparedIr::new(right)?;
            let bytes = prep_l.memory_bytes() + prep_r.memory_bytes();
            (prep_l, prep_r, bytes)
        };
        let pairs = Pair {
            left: TimeLessNupcConvolver::from_prepared(prep_l)?,
            right: TimeLessNupcConvolver::from_prepared(prep_r)?,
            scratch_l: vec![0.0; CONVOLVER_BLOCK],
            scratch_r: vec![0.0; CONVOLVER_BLOCK],
            shared_bytes,
        };
        Ok(Self {
            pairs,
            warm_up: main_delay(left, right),
        })
    }

    /// Approximate total heap memory owned by this `StereoIr` (shared spectra + runtime buffers +
    /// scratch, excluding `Rfft` twiddle tables), in bytes.
    pub fn memory_bytes(&self) -> usize {
        let p = &self.pairs;
        p.shared_bytes
            + p.left.runtime_memory_bytes()
            + p.right.runtime_memory_bytes()
            + (p.scratch_l.len() + p.scratch_r.len()) * size_of::<f32>()
    }

    /// A response from the bytes of a WAV file ([`decode_wav_stereo`]), resampled to `target_fs`,
    /// the engine's rate, when the file has another ([`resample_ir`]). Allocates and runs FFTs:
    /// call it off the audio thread.
    ///
    /// # Errors
    /// [`AureliaError::InvalidWav`] for a file that cannot be read,
    /// [`AureliaError::InvalidSampleRate`] for a rate outside 8–384 kHz in the file or in
    /// `target_fs`, [`AureliaError::InvalidIr`] for a response the convolver cannot take.
    pub fn from_wav_bytes(bytes: &[u8], target_fs: f64) -> Result<Self, AureliaError> {
        let (rate, left, right) = decode_wav_stereo(bytes)?;
        let left = resample_ir(&left, f64::from(rate), target_fs)?;
        let right = resample_ir(&right, f64::from(rate), target_fs)?;
        Self::new(&left, &right).map_err(|_| AureliaError::InvalidIr {
            reason: "the convolver refused it",
        })
    }
}
