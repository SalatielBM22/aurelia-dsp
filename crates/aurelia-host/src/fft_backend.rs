// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `rtfft` backend implementing `rtconv_simd::FftBackend` (`#![forbid(unsafe_code)]`).

use rtconv_simd::{ConvError, FftBackend, FftSize};
use rtfft::{Backend, FftError, RtFftPlan};

/// Allocation-free `rtconv_simd::FftBackend` powered by `rtfft::RtFftPlan`.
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

impl FftBackend for RtFftBackend {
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

    fn supports_staged_fft(&self) -> bool {
        true
    }

    fn staged_forward_steps(&self, size: FftSize) -> usize {
        self.plan(size).forward_steps()
    }

    fn staged_inverse_steps(&self, size: FftSize) -> usize {
        self.plan(size).inverse_steps()
    }

    fn rfft_forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.plan(size)
            .forward_step(step, time_in, spec_re, spec_im)
            .map_err(convert)
    }

    fn rfft_inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.plan(size)
            .inverse_step(step, spec_re, spec_im, time_out)
            .map_err(convert)
    }
}
