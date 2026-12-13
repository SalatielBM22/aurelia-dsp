// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Control enums ([`TransformMode`], [`Granularity`]), parameter table, and [`DspModule`] bridge.

use rtconv_simd::ConvError;
use rtconv_simd::fft::{FftEngine, FftSize};

use super::ballistics::DEFAULT_TIME_CONSTANT_MS;
use super::{CROSSOVER_HZ, Compressor3, CompressorBand};
use crate::module::{DspModule, Param};

/// Splitting transform for [`Compressor3`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TransformMode {
    /// Zero-latency 3-band LR4 (24 dB/oct) + AP2 phase-aligned crossover in `f64`.
    TimeLr4 = 0,
    /// Canonical tight Gabor frame WOLA (sqrt-Hann, 75% overlap, latency `N`).
    SpectralTightWola = 1,
    /// Pseudo-multiresolution bidirectional spectral sidechain over tight WOLA (latency `N`).
    SpectralPseudoMr = 2,
    /// Dual-resolution parallel WOLA (`N` low/mid + `N/4` high aligned by `3N/4`, latency `N`).
    SpectralDualRes = 3,
}

impl TransformMode {
    #[inline]
    pub const fn from_param(value: f32) -> Self {
        if value < 0.5 {
            Self::TimeLr4
        } else if value < 1.5 {
            Self::SpectralTightWola
        } else if value < 2.5 {
            Self::SpectralPseudoMr
        } else {
            Self::SpectralDualRes
        }
    }

    #[inline]
    pub const fn as_param(self) -> f32 {
        self as u8 as f32
    }

    #[inline]
    pub const fn is_spectral(self) -> bool {
        !matches!(self, Self::TimeLr4)
    }
}

/// Base frame granularity at 48 kHz (scaled proportionally at 96/192 kHz, capped at 16384).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Granularity {
    /// 512 samples at 44.1/48 kHz (1024 at 96 kHz, 2048 at 192 kHz).
    G512 = 0,
    /// 1024 samples at 44.1/48 kHz (2048 at 96 kHz, 4096 at 192 kHz).
    G1024 = 1,
    /// 2048 samples at 44.1/48 kHz (4096 at 96 kHz, 8192 at 192 kHz). Default.
    G2048 = 2,
    /// 4096 samples at 44.1/48 kHz (8192 at 96 kHz, 16384 at 192 kHz).
    G4096 = 3,
}

impl Granularity {
    pub const DEFAULT: Self = Self::G2048;

    #[inline]
    pub const fn from_param(value: f32) -> Self {
        if value < 0.5 {
            Self::G512
        } else if value < 1.5 {
            Self::G1024
        } else if value < 2.5 {
            Self::G2048
        } else {
            Self::G4096
        }
    }

    #[inline]
    pub const fn as_param(self) -> f32 {
        self as u8 as f32
    }

    #[inline]
    pub const fn base_len(self) -> usize {
        match self {
            Self::G512 => 512,
            Self::G1024 => 1024,
            Self::G2048 => 2048,
            Self::G4096 => 4096,
        }
    }
}

/// Sentinel [`FftEngine`] preventing any silent scalar FFT fallback when [`DspModule::process`]
/// is called directly on a spectral compressor (chain blocks always pass `HostSlots.spectral_fft`).
pub(super) struct NoFft;

impl FftEngine for NoFft {
    fn name(&self) -> &'static str {
        "none"
    }

    fn is_simd_accelerated(&self) -> bool {
        false
    }

    fn supports_size(&self, _size: FftSize) -> bool {
        false
    }

    fn scratch_len_f32(&self, _size: FftSize) -> usize {
        0
    }

    fn rfft_forward(
        &self,
        size: FftSize,
        _time_in: &[f32],
        _spec_re: &mut [f32],
        _spec_im: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        Err(ConvError::UnsupportedFftSize { fft_size: size.len() })
    }

    fn rfft_inverse(
        &self,
        size: FftSize,
        _spec_re: &[f32],
        _spec_im: &[f32],
        _time_out: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        Err(ConvError::UnsupportedFftSize { fft_size: size.len() })
    }
}

/// The five controls of one band, in the order of [`Compressor3::PARAMS`].
const FIELDS: usize = 5;

impl Compressor3<'_> {
    #[rustfmt::skip]
    pub const PARAMS: &'static [Param] = &[
        Param::new("low threshold", "dB", -60.0, 0.0, -24.0),
        Param::new("low ratio", ":1", 1.0, 20.0, 2.5),
        Param::new("low lift below", "dB", -70.0, 0.0, -45.0),
        Param::new("low lift ratio", ":1", 1.0, 10.0, 1.5),
        Param::new("low makeup", "dB", -12.0, 12.0, 0.0),
        Param::new("mid threshold", "dB", -60.0, 0.0, -24.0),
        Param::new("mid ratio", ":1", 1.0, 20.0, 2.5),
        Param::new("mid lift below", "dB", -70.0, 0.0, -45.0),
        Param::new("mid lift ratio", ":1", 1.0, 10.0, 1.5),
        Param::new("mid makeup", "dB", -12.0, 12.0, 0.0),
        Param::new("high threshold", "dB", -60.0, 0.0, -24.0),
        Param::new("high ratio", ":1", 1.0, 20.0, 2.5),
        Param::new("high lift below", "dB", -70.0, 0.0, -45.0),
        Param::new("high lift ratio", ":1", 1.0, 10.0, 1.5),
        Param::new("high makeup", "dB", -12.0, 12.0, 0.0),
        Param::stepped("attack", "ms", 0.5, 500.0, 10.0),
        Param::stepped("release", "ms", 5.0, 5000.0, 150.0),
        Param::new("low crossover", "Hz", 40.0, 1000.0, CROSSOVER_HZ[0]),
        Param::new("high crossover", "Hz", 1000.0, 16_000.0, CROSSOVER_HZ[1]),
        Param::stepped("time constant", "ms", 0.0, 100.0, DEFAULT_TIME_CONSTANT_MS),
        // 0: TimeLr4, 1: SpectralTightWola, 2: SpectralPseudoMr, 3: SpectralDualRes.
        Param::stepped("transform", "", 0.0, 3.0, 0.0),
        // 0: 512, 1: 1024, 2: 2048 (default), 3: 4096 base frame length at 48 kHz.
        Param::stepped("granularity", "", 0.0, 3.0, 2.0),
    ];
}

/// Positions in [`Compressor3::PARAMS`] after the three bands.
const ATTACK: usize = 3 * FIELDS;
const RELEASE: usize = ATTACK + 1;
const LOW_CROSSOVER: usize = ATTACK + 2;
const HIGH_CROSSOVER: usize = ATTACK + 3;
const TIME_CONSTANT: usize = ATTACK + 4;
const TRANSFORM: usize = ATTACK + 5;
const GRANULARITY: usize = ATTACK + 6;

fn fields(b: &CompressorBand) -> [f32; FIELDS] {
    [b.threshold_db, b.ratio, b.lift_below_db, b.lift_ratio, b.makeup_db]
}

impl DspModule for Compressor3<'_> {
    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.run(&NoFft, left, right);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }

    fn params(&self) -> &'static [Param] {
        Compressor3::PARAMS
    }

    fn pending(&self) -> Option<f32> {
        let changed = self.wanted_mode != self.active_mode || self.wanted_gran != self.active_gran;
        changed.then(|| self.target_latency_samples() as f32)
    }

    fn adopt(&mut self) {
        self.take_up();
    }

    fn get(&self, index: usize) -> f32 {
        let [low_hz, high_hz] = self.crossover_hz;
        match index {
            ATTACK => self.times_ms[0],
            RELEASE => self.times_ms[1],
            LOW_CROSSOVER => low_hz,
            HIGH_CROSSOVER => high_hz,
            TIME_CONSTANT => self.time_constant_ms,
            TRANSFORM => self.wanted_mode.as_param(),
            GRANULARITY => self.wanted_gran.as_param(),
            _ => self
                .bands
                .get(index / FIELDS)
                .map_or(0.0, |band| fields(band)[index % FIELDS]),
        }
    }

    fn set(&mut self, index: usize, value: f32) {
        let [low_hz, high_hz] = self.crossover_hz;
        match index {
            ATTACK => self.set_times(value, self.times_ms[1]),
            RELEASE => self.set_times(self.times_ms[0], value),
            LOW_CROSSOVER => self.set_crossovers(value, high_hz),
            HIGH_CROSSOVER => self.set_crossovers(low_hz, value),
            TIME_CONSTANT => self.set_time_constant_ms(value),
            TRANSFORM => self.set_transform(TransformMode::from_param(value)),
            GRANULARITY => self.set_granularity(Granularity::from_param(value)),
            _ => {
                if let Some(band) = self.bands.get(index / FIELDS) {
                    let mut v = fields(band);
                    v[index % FIELDS] = value;
                    let [threshold_db, ratio, lift_below_db, lift_ratio, makeup_db] = v;
                    let band = CompressorBand {
                        threshold_db,
                        ratio,
                        lift_below_db,
                        lift_ratio,
                        makeup_db,
                    };
                    self.set_band(index / FIELDS, band);
                }
            }
        }
    }
}
