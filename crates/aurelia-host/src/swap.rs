// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wait-free, lock-free parameter publishing between UI/Control thread and Audio thread
//! (`#![forbid(unsafe_code)]`, zero mutexes, two atomic loads on the audio thread).
//!
//! Switches and gain share one word and the chain order has its own, so one block may see a new
//! order with the previous switches; the next block is consistent.

use std::sync::atomic::{AtomicU64, Ordering};

use aurelia_core::{ChainOrder, CoreParams, StageSet};

pub struct AtomicCoreParams {
    packed: AtomicU64,
    order: AtomicU64,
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
            order: AtomicU64::new(params.order.to_bits()),
        }
    }

    #[inline]
    pub fn store(&self, params: CoreParams) {
        self.order.store(params.order.to_bits(), Ordering::Release);
        self.packed.store(pack(params), Ordering::Release);
    }

    #[inline]
    pub fn load(&self) -> CoreParams {
        let packed = self.packed.load(Ordering::Acquire);
        let order = ChainOrder::from_bits(self.order.load(Ordering::Acquire));
        unpack(packed, order.unwrap_or_default())
    }
}

/// Stage switches in the low 16 bits, then the three fixed switches; the gain above.
#[inline]
fn pack(p: CoreParams) -> u64 {
    let fixed = u64::from(p.leveler_enabled)
        | u64::from(p.limiter_enabled) << 1
        | u64::from(p.dither_enabled) << 2;
    u64::from(p.post_gain_lin.to_bits()) << 32 | fixed << 16 | u64::from(p.stages.bits())
}

#[inline]
fn unpack(v: u64, order: ChainOrder) -> CoreParams {
    let gain = f32::from_bits((v >> 32) as u32);
    CoreParams {
        stages: StageSet::from_bits(v as u16),
        leveler_enabled: v & (1 << 16) != 0,
        limiter_enabled: v & (1 << 17) != 0,
        dither_enabled: v & (1 << 18) != 0,
        post_gain_lin: if gain.is_finite() { gain } else { 1.0 },
        order,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_invalid_order_word_falls_back_to_the_default_order() {
        let cell = AtomicCoreParams::default();
        cell.order.store(u64::MAX, Ordering::Release);
        assert_eq!(cell.load().order, ChainOrder::default());
    }
}
