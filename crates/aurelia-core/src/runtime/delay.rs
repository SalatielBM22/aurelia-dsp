// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A stereo delay line in memory lent by the caller: what keeps the latency of the chain the same
//! whether a stage runs or not.

pub(crate) struct Delay<'a> {
    left: &'a mut [f32],
    right: &'a mut [f32],
    pos: usize,
}

impl<'a> Delay<'a> {
    /// Delays by half the length of `memory`; an empty slice is no delay.
    pub(crate) fn new(memory: &'a mut [f32]) -> Self {
        memory.fill(0.0);
        let half = memory.len() / 2;
        let (left, right) = memory.split_at_mut(half);
        Self { left, right, pos: 0 }
    }

    pub(crate) fn len(&self) -> usize {
        self.left.len()
    }

    pub(crate) fn reset(&mut self) {
        self.left.fill(0.0);
        self.right.fill(0.0);
        self.pos = 0;
    }

    /// Becomes a copy of `other`, which must be as long.
    pub(crate) fn copy_from(&mut self, other: &Delay<'_>) {
        // Element by element: equal lengths, and no length check to panic on the audio thread.
        for (to, from) in [(&mut *self.left, &*other.left), (&mut *self.right, &*other.right)] {
            to.iter_mut().zip(from).for_each(|(to, &from)| *to = from);
        }
        self.pos = other.pos;
    }

    /// Records `x` and returns the sample of [`Self::len`] samples ago.
    #[inline]
    fn push(&mut self, l: f32, r: f32) -> (f32, f32) {
        // `pos` is always inside both halves; asked with `get_mut`, no panic is left in the loop.
        let (Some(a), Some(b)) = (self.left.get_mut(self.pos), self.right.get_mut(self.pos)) else {
            return (l, r);
        };
        let out = (*a, *b);
        (*a, *b) = (l, r);
        self.pos += 1;
        if self.pos == self.left.len() {
            self.pos = 0;
        }
        out
    }

    /// Replaces the block with the delayed one.
    pub(crate) fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.len() > 0 {
            for (l, r) in left.iter_mut().zip(right) {
                (*l, *r) = self.push(*l, *r);
            }
        }
    }

    /// Records the block without using what comes out, so that it is there when asked for.
    pub(crate) fn feed(&mut self, left: &[f32], right: &[f32]) {
        if self.len() > 0 {
            for (&l, &r) in left.iter().zip(right) {
                self.push(l, r);
            }
        }
    }
}
