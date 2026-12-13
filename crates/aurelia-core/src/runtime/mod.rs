// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! What runs the stages in real time without knowing what they do: the registry of stages, their
//! order, the kernel that switches and reorders them with crossfades, the delay lines that keep
//! the latency fixed and the smoothing of controls.

pub mod chain;
pub(crate) mod delay;
pub(crate) mod fade;
pub(crate) mod kernel;
pub mod module;
pub(crate) mod rack;
pub(crate) mod smooth;
pub(crate) mod stages;
