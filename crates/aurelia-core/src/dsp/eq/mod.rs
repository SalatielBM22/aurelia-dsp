// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2016-2026 Dan Casarin / KFR (Butterworth Nth-order SOS pole placement, GPL-2.0-or-later)
// SPDX-FileCopyrightText: Robert Bristow-Johnson (Audio EQ Cookbook biquad formulas, public domain)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! **AureliaEq** Parametric & Crossover IIR Engine (`#![no_std]`, zero-alloc, `#![forbid(unsafe_code)]`).

use core::f64::consts::PI;

mod bank;
mod glide;
mod matched;
mod q31;
mod rbj;
mod svf;

pub use bank::{MAX_EQ_BANDS, ParametricEqBank};
pub use q31::BiquadQ31;
pub use rbj::RbjBiquadStereo;
pub use svf::TptSvfStereo;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqMode {
    Bypass,
    Lowpass,
    Highpass,
    BandpassSkirt,
    BandpassPeak,
    Notch,
    Allpass,
    Allpass1,
    Peak,
    LowShelf,
    HighShelf,
    TiltShelf,
}

pub type SvfMode = EqMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterFamily {
    Butterworth,
    LinkwitzRiley,
    Bessel,
    /// `Peak`, `LowShelf` and `HighShelf` follow their analog curve up to Nyquist instead of the
    /// bilinear-transform (RBJ) one. Other modes behave as with `Butterworth`.
    Matched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum FilterOrder {
    Order2 = 2,
    Order4 = 4,
    Order6 = 6,
    Order8 = 8,
    Order10 = 10,
    Order12 = 12,
}

impl FilterOrder {
    #[inline]
    pub const fn sos_count(self) -> usize {
        (self as usize) / 2
    }

    #[inline]
    pub fn butterworth_q(self, k: usize) -> f64 {
        let n = self as usize as f64;
        let angle = ((2 * k + 1) as f64) * PI / (2.0 * n);
        0.5 / libm::cos(angle)
    }

    #[inline]
    pub fn bessel_section(self, k: usize) -> (f64, f64) {
        match self {
            Self::Order2 => (1.27201965, 0.57735027),
            Self::Order4 => match k {
                0 => (1.43017156, 0.52193458),
                _ => (1.60335752, 0.80553828),
            },
            _ => match k {
                0 => (1.60391913, 0.51031782),
                1 => (1.68916827, 0.61119455),
                _ => (1.90470761, 1.02331396),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EqBand {
    pub enabled: bool,
    pub mode: EqMode,
    pub family: FilterFamily,
    pub freq_hz: f64,
    pub q: f64,
    pub gain_db: f64,
    pub order: FilterOrder,
}

impl Default for EqBand {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: EqMode::Peak,
            family: FilterFamily::Butterworth,
            freq_hz: 1000.0,
            q: core::f64::consts::FRAC_1_SQRT_2,
            gain_db: 0.0,
            order: FilterOrder::Order2,
        }
    }
}

/// A NaN survives `clamp`, so parameter sets carrying one are refused as a whole.
fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}
