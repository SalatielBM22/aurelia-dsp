// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `rtfft` backend implementing `rtconv_simd::fft::FftEngine` (`#![forbid(unsafe_code)]`).
//!
//! The staged transforms are deliberately not exposed: with them the partitioned convolver cost
//! 6 to 32 % more on the two core types of the test phone, with no consistent gain in peak time.

use rtconv_simd::ConvError;
use rtconv_simd::fft::{FftEngine, FftSize};
use rtfft::{Backend, FftError, RtFftPlan};

/// Allocation-free `rtconv_simd::fft::FftEngine` powered by `rtfft::RtFftPlan`.
#[derive(Clone, Copy, Debug)]
pub struct RtFftBackend {
    backend: Backend,
}

impl Default for RtFftBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl RtFftBackend {
    /// Detects the CPU and, on AVX2 hosts, times both kernels once per process.
    /// Call at setup, never while processing.
    pub fn new() -> Self {
        Self::with_backend(Backend::auto_tuned())
    }

    pub const fn with_backend(backend: Backend) -> Self {
        Self { backend }
    }

    #[inline]
    const fn plan(&self, size: FftSize) -> RtFftPlan {
        let size = match size {
            FftSize::N64 => rtfft::FftSize::N64,
            FftSize::N128 => rtfft::FftSize::N128,
            FftSize::N256 => rtfft::FftSize::N256,
            FftSize::N512 => rtfft::FftSize::N512,
            FftSize::N1024 => rtfft::FftSize::N1024,
            FftSize::N2048 => rtfft::FftSize::N2048,
            FftSize::N4096 => rtfft::FftSize::N4096,
            FftSize::N8192 => rtfft::FftSize::N8192,
            FftSize::N16384 => rtfft::FftSize::N16384,
        };
        RtFftPlan::with_backend(size, self.backend)
    }
}

const fn convert(error: FftError) -> ConvError {
    match error {
        FftError::UnsupportedSize { size } => ConvError::UnsupportedFftSize { fft_size: size },
        FftError::BackendUnavailable => ConvError::BackendUnavailable,
        FftError::BufferLenMismatch { expected, actual } => {
            ConvError::MismatchedBufferLength { expected, actual }
        }
        FftError::ScratchTooSmall { required, provided } => {
            ConvError::WorkspaceTooSmall { required, provided }
        }
        FftError::InvalidStep => ConvError::InvalidStateTransition,
    }
}

impl FftEngine for RtFftBackend {
    fn name(&self) -> &'static str {
        "rtfft"
    }

    fn is_simd_accelerated(&self) -> bool {
        self.backend.is_simd()
    }

    fn supports_size(&self, _size: FftSize) -> bool {
        true
    }

    fn scratch_len_f32(&self, size: FftSize) -> usize {
        self.plan(size).scratch_len()
    }

    fn rfft_forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.plan(size)
            .forward(time_in, spec_re, spec_im, scratch)
            .map_err(convert)
    }

    fn rfft_inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.plan(size)
            .inverse(spec_re, spec_im, time_out, scratch)
            .map_err(convert)
    }
}
