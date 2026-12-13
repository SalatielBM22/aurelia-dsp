// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The signal processing: every stage of the chain and the processors it is built from. Nothing
//! here knows about the order of the chain, switching or the host; that is [`crate::runtime`].

pub mod analog;
pub mod compressor;
pub mod convolver;
pub mod crossfeed;
pub mod dither;
pub mod eq;
pub mod limiter;
pub mod live;
pub mod loudness;
pub(crate) mod oversample;
pub mod reverb;
pub mod vbass;
