// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `timeless-fft` backend implementing `rtconv_simd::fft::FftEngine` (`#![forbid(unsafe_code)]`).
//!
//! A `timeless_fft::Rfft` owns its tables and scratch and transforms through `&mut self`, while
//! the engine contract lends `&self`: each plan sits in a [`RefCell`], borrowed for one transform.
//! Plans are made up front, off the audio thread, for the sizes asked for; a transform of any other
//! size fails with `UnsupportedFftSize` instead of allocating.

use core::cell::RefCell;

use rtconv_simd::ConvError;
use rtconv_simd::fft::{FftEngine, FftSize};
use timeless_fft::{FftError, Rfft, detect_level};

/// Allocation-free `rtconv_simd::fft::FftEngine` powered by `timeless_fft::Rfft<f32>`.
pub struct TimeLessFftBackend {
    simd: bool,
    /// Indexed by `log2(N) - 6`: `N64` first, `N16384` last.
    plans: [Option<RefCell<Rfft<f32>>>; 9],
}

impl Default for TimeLessFftBackend {
    fn default() -> Self {
        Self::new()
    }
}

fn slot(size: FftSize) -> usize {
    size.log2() as usize - 6
}

impl TimeLessFftBackend {
    /// Plans every size, `N64` to `N16384`. Allocates: call it at setup.
    pub fn new() -> Self {
        Self::for_sizes(&FftSize::ALL)
    }

    /// Plans only `sizes`. Allocates: call it at setup.
    pub fn for_sizes(sizes: &[FftSize]) -> Self {
        let mut plans: [Option<RefCell<Rfft<f32>>>; 9] = Default::default();
        for &size in sizes {
            let plan = &mut plans[slot(size)];
            if plan.is_none() {
                // Orders 6..=14 are inside `1..=MAX_FFT_ORDER`, so this cannot fail.
                *plan = Rfft::try_new(size.log2() as usize).ok().map(RefCell::new);
            }
        }
        Self {
            simd: !detect_level().is_fallback(),
            plans,
        }
    }

    /// Plans one size. Allocates: call it at setup.
    pub fn single(size: FftSize) -> Self {
        Self::for_sizes(&[size])
    }

    fn plan(&self, size: FftSize) -> Result<core::cell::RefMut<'_, Rfft<f32>>, ConvError> {
        let plan = self.plans[slot(size)].as_ref();
        let plan = plan.ok_or(ConvError::UnsupportedFftSize { fft_size: size.len() })?;
        plan.try_borrow_mut().map_err(|_| ConvError::InvalidStateTransition)
    }
}

fn convert(error: FftError) -> ConvError {
    match error {
        FftError::LengthMismatch { expected, actual, .. } => ConvError::MismatchedBufferLength { expected, actual },
        _ => ConvError::InvalidStateTransition,
    }
}

impl FftEngine for TimeLessFftBackend {
    fn name(&self) -> &'static str {
        "timeless-fft"
    }

    fn is_simd_accelerated(&self) -> bool {
        self.simd
    }

    fn supports_size(&self, size: FftSize) -> bool {
        self.plans[slot(size)].is_some()
    }

    /// Each plan keeps its own (cache-coloured) scratch.
    fn scratch_len_f32(&self, _size: FftSize) -> usize {
        0
    }

    fn rfft_forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let (n, bins) = (size.len(), size.bins());
        let (Some(time_in), Some(re), Some(im)) = (time_in.get(..n), spec_re.get_mut(..bins), spec_im.get_mut(..bins))
        else {
            let actual = time_in.len().min(spec_re.len()).min(spec_im.len());
            return Err(ConvError::MismatchedBufferLength { expected: n, actual });
        };
        self.plan(size)?.try_forward_soa(time_in, re, im).map_err(convert)
    }

    /// `timeless-fft`'s inverse gives `N / 2` times the signal; the normalized call scales by the
    /// exact power of two `2 / N`, which is the `1 / N` contract here.
    fn rfft_inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let (n, bins) = (size.len(), size.bins());
        let (Some(re), Some(im), Some(out)) = (spec_re.get(..bins), spec_im.get(..bins), time_out.get_mut(..n)) else {
            let actual = spec_re.len().min(spec_im.len()).min(time_out.len());
            return Err(ConvError::MismatchedBufferLength { expected: n, actual });
        };
        self.plan(size)?
            .try_backward_soa_normalized(re, im, out)
            .map_err(convert)
    }
}
