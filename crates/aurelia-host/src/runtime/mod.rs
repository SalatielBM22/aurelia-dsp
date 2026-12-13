// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The audio thread's engine, the control thread's side of it, the state that can be saved and
//! restored, and the live Faust node.

pub mod engine;
#[cfg(feature = "faust")]
pub mod faust_node;
pub mod state;
pub mod swap;
