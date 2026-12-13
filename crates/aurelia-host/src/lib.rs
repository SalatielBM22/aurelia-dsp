// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `aurelia-host`: Control plane ([`Engine`] / [`Controller`]), `timeless-fft` backend, **AureliaEq** FIR synthesis
//! (WLS QR, `f64` discrete Hilbert transform, Arbitrary Phase, Power-Kaiser, Orchard-Willson Spectral Factorization),
//! wait-free atomic parameter publishing, and `faust-rs` live DSP (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

pub mod convolver;
mod fft;
mod fir;
mod resample;
mod runtime;

// The modules keep the paths they had before the tree was split.
pub use fft::timeless as fft_backend;
pub use fir::{eq_fir, parsers};
#[cfg(feature = "faust")]
pub use runtime::faust_node;
pub use runtime::{engine, state, swap};

pub use aurelia_core::AureliaError;
pub use convolver::{PreparedIr, TimeLessNupcConvolver};
pub use engine::{Command, Controller, Engine, Meters, StereoIr};
pub use eq_fir::{
    ArbitraryPhaseSpec, EqPhaseMode, FirWindow, WlsError, WlsResourceEstimate, WlsSolution, analytical_dht_fft_len,
    design_eq_arbitrary_phase_fir, design_eq_linear_phase_fir, design_eq_minimum_phase_fir, design_eq_wls_fir,
    estimate_wls_resources, fit_wls_type1_qr, spectral_factorize_minphase,
};
#[cfg(feature = "faust")]
pub use faust_node::{FaustBackend, FaustError, FaustLiveNode, FaustParam};
pub use fft_backend::TimeLessFftBackend;
pub use parsers::{EqNode, design_minimum_phase_fir, parse_graphic_eq};
pub use resample::{decode_wav_stereo, resample_ir, resample_lead};
pub use state::ChainState;
pub use swap::AtomicCoreParams;
