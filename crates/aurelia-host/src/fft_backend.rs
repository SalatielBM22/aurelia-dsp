// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `zldsp-fft` backend implementing `rtconv_simd::FftBackend` (`#![forbid(unsafe_code)]`).

use std::cell::RefCell;

use aurelia_core::simd::{detect_level, scale_in_place};
use fearless_simd::Level;
use rtconv_simd::{ConvError, FftBackend, FftSize};
use zldsp_fft::Rfft;

/// Safe `rtconv_simd::FftBackend` powered by `zldsp-fft::Rfft<f32>`.
pub struct ZldspFftBackend {
    level: Level,
    plans: [RefCell<Option<Rfft<f32>>>; 9],
}

impl Default for ZldspFftBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ZldspFftBackend {
    pub fn new() -> Self {
        Self::with_level(detect_level())
    }

    pub fn with_level(level: Level) -> Self {
        Self {
            level,
            plans: [
                RefCell::new(None),
                RefCell::new(None),
                RefCell::new(None),
                RefCell::new(None),
                RefCell::new(None),
                RefCell::new(None),
                RefCell::new(None),
                RefCell::new(None),
                RefCell::new(None),
            ],
        }
    }

    #[inline]
    fn size_index(size: FftSize) -> (usize, usize) {
        let order = size.log2() as usize;
        (order - 6, order)
    }

    /// Pre-warms all FFT plans (`N64..=N16384`) off the audio thread so runtime stays zero-alloc.
    pub fn prewarm_all(&self) {
        for &sz in &FftSize::ALL {
            let (idx, order) = Self::size_index(sz);
            let mut slot = self.plans[idx].borrow_mut();
            if slot.is_none() {
                *slot = Some(Rfft::with_level(order, self.level));
            }
        }
    }
}

impl FftBackend for ZldspFftBackend {
    fn name(&self) -> &'static str {
        "zldsp-fft"
    }

    fn is_simd_accelerated(&self) -> bool {
        true
    }

    fn supports_size(&self, _size: FftSize) -> bool {
        true
    }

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
        let n = size.len();
        let bins = size.spectrum_bins();
        let (idx, order) = Self::size_index(size);
        let mut slot = self.plans[idx].borrow_mut();
        let plan = slot.get_or_insert_with(|| Rfft::with_level(order, self.level));
        plan.forward_soa(&time_in[..n], &mut spec_re[..bins], &mut spec_im[..bins]);
        spec_im[0] = 0.0;
        spec_im[bins - 1] = 0.0;
        Ok(())
    }

    fn rfft_inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let n = size.len();
        let bins = size.spectrum_bins();
        let (idx, order) = Self::size_index(size);
        let mut slot = self.plans[idx].borrow_mut();
        let plan = slot.get_or_insert_with(|| Rfft::with_level(order, self.level));
        plan.backward_soa(&spec_re[..bins], &spec_im[..bins], &mut time_out[..n]);
        scale_in_place(self.level, &mut time_out[..n], 2.0 / (n as f32));
        Ok(())
    }
}
