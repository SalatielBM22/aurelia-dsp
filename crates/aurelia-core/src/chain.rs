// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Order of the movable stages: the first one receives the input, as on a console channel.
//! The [`kernel`](crate::kernel) runs it.

use crate::{STAGE_COUNT, Stage};

/// A permutation of [`Stage::ALL`], from input to output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainOrder([Stage; STAGE_COUNT]);

impl Default for ChainOrder {
    fn default() -> Self {
        Self(Stage::ALL)
    }
}

impl ChainOrder {
    /// `None` if a stage appears twice.
    pub fn new(stages: [Stage; STAGE_COUNT]) -> Option<Self> {
        let seen = stages.iter().fold(0u16, |seen, &s| seen | (1 << s as u16));
        (seen.count_ones() as usize == STAGE_COUNT).then_some(Self(stages))
    }

    pub const fn stages(&self) -> &[Stage; STAGE_COUNT] {
        &self.0
    }

    /// Drags the stage at position `from` to position `to`; the others keep their relative
    /// order. Positions out of range leave the order unchanged.
    #[must_use]
    pub fn moved(mut self, from: usize, to: usize) -> Self {
        if from < STAGE_COUNT && to < STAGE_COUNT {
            if from < to {
                self.0[from..=to].rotate_left(1);
            } else {
                self.0[to..=from].rotate_right(1);
            }
        }
        self
    }

    /// Four bits per position, input lowest: one word, with room for 16 stages.
    pub fn to_bits(self) -> u64 {
        self.0.iter().rev().fold(0, |bits, &s| (bits << 4) | s as u64)
    }

    /// Inverse of [`Self::to_bits`]; `None` for a word that is not a permutation.
    pub fn from_bits(bits: u64) -> Option<Self> {
        if bits >> (4 * STAGE_COUNT) != 0 {
            return None;
        }
        let mut stages = Stage::ALL;
        for (i, slot) in stages.iter_mut().enumerate() {
            *slot = *Stage::ALL.get(((bits >> (4 * i)) & 0xf) as usize)?;
        }
        Self::new(stages)
    }
}
