// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `aurelia-host`: Control plane, `zldsp-fft` backend, KFR-windowed FabFilter Pro-Q FIR designer,
//! wait-free atomic parameter publishing, and `faust-rs` live DSP for **AureliaDSP** (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

#[cfg(feature = "faust")]
pub mod faust_node;
pub mod fft_backend;
pub mod parsers;
pub mod proq_fir;
pub mod swap;

#[cfg(feature = "faust")]
pub use faust_node::{FaustBackend, FaustError, FaustLiveNode, FaustParam};
pub use fft_backend::ZldspFftBackend;
pub use parsers::{EqNode, design_minimum_phase_fir, parse_graphic_eq};
pub use proq_fir::{
    FirWindow, ProQPhaseMode, design_proq_linear_phase_fir, design_proq_minimum_phase_fir,
};
pub use swap::AtomicCoreParams;
