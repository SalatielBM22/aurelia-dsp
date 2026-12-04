// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wait-free, lock-free parameter publishing between UI/Control thread and Audio thread
//! (`#![forbid(unsafe_code)]`, zero mutexes, single-instruction atomic load on audio thread).

use std::sync::atomic::{AtomicU64, Ordering};

use aurelia_core::CoreParams;

pub struct AtomicCoreParams {
    packed: AtomicU64,
}

impl Default for AtomicCoreParams {
    fn default() -> Self {
        Self::new(CoreParams::default())
    }
}

impl AtomicCoreParams {
    pub fn new(params: CoreParams) -> Self {
        Self {
            packed: AtomicU64::new(pack(params)),
        }
    }

    #[inline]
    pub fn store(&self, params: CoreParams) {
        self.packed.store(pack(params), Ordering::Release);
    }

    #[inline]
    pub fn load(&self) -> CoreParams {
        unpack(self.packed.load(Ordering::Acquire))
    }
}

#[inline]
fn pack(p: CoreParams) -> u64 {
    let mut flags: u32 = 0;
    if p.analog_enabled { flags |= 1 << 0; }
    if p.eq_enabled { flags |= 1 << 1; }
    if p.convolver_enabled { flags |= 1 << 2; }
    if p.live_enabled { flags |= 1 << 3; }
    if p.crossfeed_enabled { flags |= 1 << 4; }
    if p.widener_enabled { flags |= 1 << 5; }
    if p.reverb_enabled { flags |= 1 << 6; }
    if p.limiter_enabled { flags |= 1 << 7; }
    if p.dither_enabled { flags |= 1 << 8; }
    let gain_bits = p.post_gain_lin.to_bits() as u64;
    (gain_bits << 32) | (flags as u64)
}

#[inline]
fn unpack(v: u64) -> CoreParams {
    let flags = (v & 0xffff_ffff) as u32;
    let gain = f32::from_bits((v >> 32) as u32);
    CoreParams {
        analog_enabled: (flags & (1 << 0)) != 0,
        eq_enabled: (flags & (1 << 1)) != 0,
        convolver_enabled: (flags & (1 << 2)) != 0,
        live_enabled: (flags & (1 << 3)) != 0,
        crossfeed_enabled: (flags & (1 << 4)) != 0,
        widener_enabled: (flags & (1 << 5)) != 0,
        reverb_enabled: (flags & (1 << 6)) != 0,
        limiter_enabled: (flags & (1 << 7)) != 0,
        dither_enabled: (flags & (1 << 8)) != 0,
        post_gain_lin: if gain.is_finite() { gain } else { 1.0 },
    }
}
