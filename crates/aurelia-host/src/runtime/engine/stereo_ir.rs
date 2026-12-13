// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A stereo impulse response, transformed and ready to play, with its own memory.

use aurelia_core::{AureliaError, DEFAULT_HEAD_LEN, HybridNupcConvolver, SpareConvolvers, build_nupc_plan};
use aurelia_owned::{Borrower, Owned};
use rtconv_simd::ConvError;
use rtconv_simd::fft::{Backend as SimdBackend, FftSize};

use super::CONVOLVER_BLOCK;
use crate::{TimeLessFftBackend, decode_wav_stereo, resample_ir};

pub(super) struct Pair<'a> {
    pub(super) left: HybridNupcConvolver<'a, TimeLessFftBackend>,
    pub(super) right: HybridNupcConvolver<'a, TimeLessFftBackend>,
    /// The same responses again, for the convolver to be moved in the chain without dropping out.
    pub(super) spare_left: HybridNupcConvolver<'a, TimeLessFftBackend>,
    pub(super) spare_right: HybridNupcConvolver<'a, TimeLessFftBackend>,
    pub(super) scratch_l: &'a mut [f32],
    pub(super) scratch_r: &'a mut [f32],
}

/// The convolver pairs live in memory they own ([`Owned`]).
pub(super) struct Convolvers;
impl Borrower for Convolvers {
    type At<'a> = Pair<'a>;
}

/// The convolvers of a response that play as the spare: its second pair, or with `first` its first.
pub(super) fn spare_pair<'a>(pair: &'a mut Pair<'_>, first: bool) -> SpareConvolvers<'a> {
    if first {
        (&mut pair.left, &mut pair.right)
    } else {
        (&mut pair.spare_left, &mut pair.spare_right)
    }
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
/// thread but the audio one (it allocates and runs FFTs) and send it to the engine. It holds two
/// convolvers per channel, one of them in use only while the order of the chain changes.
pub struct StereoIr {
    pub(super) pairs: Owned<Convolvers>,
    pub(super) warm_up: usize,
}

impl StereoIr {
    /// Fails on an empty or non-finite response.
    pub fn new(left: &[f32], right: &[f32]) -> Result<Self, ConvError> {
        // Each convolver gets its own plans, for the transform sizes its partitions use; the
        // sizing asks them which sizes they support.
        let plans = |ir: &[f32]| -> Result<[TimeLessFftBackend; 2], ConvError> {
            if let Some(index) = ir.iter().position(|c| !c.is_finite()) {
                return Err(ConvError::NonFiniteCoefficient { index });
            }
            let mut sizes = Vec::new();
            if ir.len() > DEFAULT_HEAD_LEN {
                let plan = build_nupc_plan(ir.len(), DEFAULT_HEAD_LEN, CONVOLVER_BLOCK)?;
                sizes.extend(
                    plan.stages()
                        .iter()
                        .filter_map(|stage| FftSize::from_len(stage.fft_size).ok()),
                );
            }
            Ok([
                TimeLessFftBackend::for_sizes(&sizes),
                TimeLessFftBackend::for_sizes(&sizes),
            ])
        };
        let ([fft_left, spare_fft_left], [fft_right, spare_fft_right]) = (plans(left)?, plans(right)?);
        let size = |ir: &[f32], fft| {
            HybridNupcConvolver::memory_requirements(ir.len(), DEFAULT_HEAD_LEN, CONVOLVER_BLOCK, fft)
                .map(|req| req.total_f32)
        };
        let (a, b) = (size(left, &fft_left)?, size(right, &fft_right)?);
        let simd = SimdBackend::detect_or_baseline();
        Owned::try_new(2 * (a + b + CONVOLVER_BLOCK), |memory| {
            let (wa, rest) = memory.split_at_mut(a);
            let (wb, rest) = rest.split_at_mut(b);
            let (spare_a, rest) = rest.split_at_mut(a);
            let (spare_b, rest) = rest.split_at_mut(b);
            let (scratch_l, scratch_r) = rest.split_at_mut(CONVOLVER_BLOCK);
            let build = |ir, workspace, fft| {
                HybridNupcConvolver::prepare(ir, DEFAULT_HEAD_LEN, CONVOLVER_BLOCK, workspace, simd, fft)
            };
            Ok(Pair {
                left: build(left, wa, fft_left)?,
                right: build(right, wb, fft_right)?,
                spare_left: build(left, spare_a, spare_fft_left)?,
                spare_right: build(right, spare_b, spare_fft_right)?,
                scratch_l,
                scratch_r,
            })
        })
        .map(|pairs| Self {
            pairs,
            warm_up: main_delay(left, right),
        })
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
