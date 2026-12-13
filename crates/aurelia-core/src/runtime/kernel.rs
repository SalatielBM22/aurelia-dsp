// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The real-time kernel of the effect chain, run like the inserts of a console strip. It knows
//! nodes only by number: what each one does to a block is the [`Rack`]'s business, and the order
//! they run in is a list that may change at any block. It guarantees, in bounded time and without
//! allocating:
//!
//! - one latency: every node costs its delay whether it runs or not, a delay line standing in;
//! - switching a node crossfades it with that delay line, the others untouched;
//! - a new order is run beside the old one, on second instances carrying on from the same state,
//!   over the stretch where the two differ. The old order is heard until the new one has filled
//!   up, then one is crossfaded into the other: nothing drops out;
//! - a node with a single instance steps aside, moves unheard and comes back;
//! - a node whose processor is replaced is crossfaded from the outgoing one to the incoming one
//!   the same way.

use crate::runtime::delay::Delay;
use crate::runtime::fade::{CHUNK, copy, copy_into, crossfade, ramp};

/// The processors behind the node numbers.
pub(crate) trait Rack {
    /// Runs the node in place; with `old`, the instance left behind by [`Self::fork`].
    fn process(&mut self, node: usize, old: bool, left: &mut [f32], right: &mut [f32]);

    /// Runs what the node's processor is replacing: nothing, if there was none before.
    fn process_outgoing(&mut self, node: usize, left: &mut [f32], right: &mut [f32]);

    /// The delay beyond its line of a setting the node has waiting to be taken up.
    fn pending(&mut self, node: usize) -> Option<usize>;

    /// Takes it up.
    fn adopt(&mut self, node: usize);

    /// Forgets what the node has heard.
    fn reset(&mut self, node: usize);

    /// Whether the node has a second instance, for [`Self::fork`].
    fn can_fork(&mut self, node: usize) -> bool;

    /// Makes `old` run an instance that carries on from where the node is. The node itself goes on
    /// either as it was or afresh.
    fn fork(&mut self, node: usize);
}

/// A new order being taken up, or with `from == to` a processor being replaced. The two agree
/// outside positions `first..=last`.
#[derive(Clone, Copy)]
struct Move<const N: usize> {
    from: [u8; N],
    to: [u8; N],
    first: usize,
    last: usize,
    progress: usize,
    len: usize,
}

pub(crate) struct Kernel<'a, const N: usize> {
    /// Order being run; `None` until the first block, which applies everything at once.
    order: Option<[u8; N]>,
    /// How far each node is into being heard: 0 is off. Up to `prime` it runs unheard (its delay,
    /// what `settle` asks, and the fading in of its input), then it is crossfaded in until `full`.
    slots: [usize; N],
    /// Nodes of a single instance standing aside to change places, one bit each.
    aside: u16,
    /// Samples a node needs before its output means something, beyond its delay (a response with
    /// a delay built in).
    settle: [usize; N],
    moving: Option<Move<N>>,
    fade: usize,
    /// Stand in for the nodes that delay while they are off, for each order of a move.
    lines: [Delay<'a>; N],
    old_lines: [Delay<'a>; N],
    /// What each node hears in the old order while the inputs of a move turn (kept here rather
    /// than on the stack of the audio thread: `N` stereo chunks).
    heard: [[[f32; CHUNK]; 2]; N],
}

fn bit(node: usize) -> u16 {
    1 << node
}

// Node numbers come from orders read at run time, so the compiler cannot see that they are below
// `N`. Each method that indexes by one first takes it `% N`, which changes nothing for a real node
// and leaves no bounds check, hence no panic, in the loops of the audio thread.
impl<'a, const N: usize> Kernel<'a, N> {
    /// `delays[node]` samples of delay per node; `memory` must hold four times their sum.
    pub(crate) fn new(delays: [usize; N], fade: usize, mut memory: &'a mut [f32]) -> Option<Self> {
        let mut kernel = Self {
            order: None,
            slots: [0; N],
            aside: 0,
            settle: [0; N],
            moving: None,
            fade: fade.max(1),
            lines: core::array::from_fn(|_| Delay::new(&mut [])),
            old_lines: core::array::from_fn(|_| Delay::new(&mut [])),
            heard: [[[0.0; CHUNK]; 2]; N],
        };
        for (node, &delay) in delays.iter().enumerate() {
            for line in [&mut kernel.lines[node], &mut kernel.old_lines[node]] {
                let (head, rest) = core::mem::take(&mut memory).split_at_mut_checked(2 * delay)?;
                *line = Delay::new(head);
                memory = rest;
            }
        }
        Some(kernel)
    }

    /// Delay of the nodes together, in samples.
    pub(crate) fn latency(&self) -> usize {
        self.lines.iter().map(Delay::len).sum()
    }

    /// What the node was last taken up with beyond its delay, see [`Self::replace`].
    pub(crate) fn settle(&self, node: usize) -> usize {
        self.settle[node % N]
    }

    /// Nothing has been processed since the last reset.
    pub(crate) fn is_fresh(&self) -> bool {
        self.order.is_none()
    }

    pub(crate) fn is_running(&self, node: usize) -> bool {
        self.slots[node % N] > 0
    }

    pub(crate) fn reset(&mut self) {
        self.order = None;
        self.slots = [0; N];
        (self.aside, self.moving) = (0, None);
        self.lines.iter_mut().chain(&mut self.old_lines).for_each(Delay::reset);
    }

    /// The node whose processor is being replaced.
    pub(crate) fn replacing(&self) -> Option<usize> {
        self.moving
            .filter(|m| m.from == m.to)
            .and_then(|m| m.from.get(m.first).map(|&node| usize::from(node)))
    }

    /// Samples left of the move or replacement under way.
    pub(crate) fn remaining(&self) -> Option<usize> {
        self.moving.map(|m| m.len - m.progress)
    }

    /// Starts handing `node` over to a processor that needs `settle` samples beyond its delay:
    /// until [`Self::replacing`] turns `None` the rack runs the incoming one as the node and the
    /// other through [`Rack::process_outgoing`]. `Ok(false)` if the node is not heard, so that the
    /// processor can simply be exchanged. `Err(wait)` while something else is under way: ask again
    /// after `wait` samples.
    pub(crate) fn replace(&mut self, node: usize, on: u16, settle: usize) -> Result<bool, usize> {
        let node = node % N;
        if self.slots[node] <= self.prime(node) {
            // The node starts over, with the incoming processor.
            (self.slots[node], self.settle[node]) = (0, settle);
            return Ok(false);
        }
        if let Some(wait) = self.remaining() {
            return Err(wait);
        }
        if let Some(wait) = (0..N).map(|node| self.to_go(node, on)).max().filter(|&wait| wait > 0) {
            return Err(wait);
        }
        let Some(order) = self.order else { return Ok(false) };
        let Some(at) = order.iter().position(|&other| usize::from(other) == node) else {
            return Ok(false);
        };
        self.old_lines[node].copy_from(&self.lines[node]);
        self.settle[node] = settle;
        // Heard before, heard still.
        self.slots[node] = self.full(node);
        let len = self.fade + self.lines[node].len() + settle + self.fade;
        self.moving = Some(Move {
            from: order,
            to: order,
            first: at,
            last: at,
            progress: 0,
            len,
        });
        Ok(true)
    }

    fn prime(&self, node: usize) -> usize {
        let node = node % N;
        self.lines[node].len() + self.settle[node] + self.fade
    }

    fn full(&self, node: usize) -> usize {
        self.prime(node) + self.fade
    }

    /// Whether the node should be heard, `on` being the switches asked for.
    fn wanted(&self, node: usize, on: u16) -> bool {
        on & bit(node) != 0 && self.aside & bit(node) == 0
    }

    /// Samples until the node has finished coming in or going out.
    fn to_go(&self, node: usize, on: u16) -> usize {
        let node = node % N;
        if self.wanted(node, on) {
            self.full(node) - self.slots[node]
        } else {
            self.slots[node].saturating_sub(self.prime(node))
        }
    }

    /// Runs one block of any length through the nodes in `asked` order, those in `on` switched on.
    pub(crate) fn process(
        &mut self,
        rack: &mut impl Rack,
        asked: [u8; N],
        on: u16,
        left: &mut [f32],
        right: &mut [f32],
    ) {
        if self.order.is_none() {
            // The first block: everything as asked for, at once.
            for node in 0..N {
                self.take_up(rack, node);
                self.slots[node] = if self.wanted(node, on) { self.full(node) } else { 0 };
            }
            self.order = Some(asked);
        }
        let n = left.len().min(right.len());
        let mut done = 0;
        while done < n {
            if self.moving.is_none() {
                self.follow(rack, asked, on);
            }
            if self.moving.is_none() {
                self.reconfigure(rack, on);
            }
            let mut len = n - done;
            if let Some(m) = self.moving {
                len = len.min(CHUNK).min(m.len - m.progress);
                if m.progress < self.fade {
                    len = len.min(self.fade - m.progress);
                }
            } else {
                // A stretch ends where a node finishes coming in or going out: whatever waits for
                // that (a move) then starts on the same sample whatever the block size.
                for to_go in (0..N).map(|node| self.to_go(node, on)).filter(|&to_go| to_go > 0) {
                    len = len.min(CHUNK).min(to_go);
                }
            }
            let (Some(l), Some(r)) = (left.get_mut(done..done + len), right.get_mut(done..done + len)) else {
                return;
            };
            if let Some(mut m) = self.moving {
                self.run_move(rack, &m, on, l, r);
                m.progress += len;
                if m.progress == m.len {
                    self.order = Some(m.to);
                    self.moving = None;
                } else {
                    self.moving = Some(m);
                }
            } else {
                for node in self.order.unwrap_or(asked) {
                    self.run_slot(rack, usize::from(node), on, l, r);
                }
            }
            done += len;
        }
    }

    fn take_up(&mut self, rack: &mut impl Rack, node: usize) {
        let node = node % N;
        if let Some(settle) = rack.pending(node) {
            rack.adopt(node);
            self.settle[node] = settle;
        }
    }

    /// Takes up what a node has waiting, once nothing is under way: if it is heard, behind a
    /// crossfade from a copy of it as it was.
    fn reconfigure(&mut self, rack: &mut impl Rack, on: u16) {
        let Some(order) = self.order else { return };
        if (0..N).any(|node| self.to_go(node, on) > 0) {
            return;
        }
        for (at, node) in order.into_iter().map(|node| usize::from(node) % N).enumerate() {
            if rack.pending(node).is_none() {
                continue;
            }
            if self.slots[node] != self.full(node) {
                self.take_up(rack, node);
                self.slots[node] = 0;
                continue;
            }
            rack.fork(node);
            self.old_lines[node].copy_from(&self.lines[node]);
            self.take_up(rack, node);
            self.slots[node] = self.full(node);
            let len = self.fade + self.lines[node].len() + self.settle[node] + self.fade;
            self.moving = Some(Move {
                from: order,
                to: order,
                first: at,
                last: at,
                progress: 0,
                len,
            });
            return;
        }
    }

    /// Takes up a new order: at once if that cannot be heard, else as a move.
    fn follow(&mut self, rack: &mut impl Rack, asked: [u8; N], on: u16) {
        let order = self.order.unwrap_or(asked);
        // The nodes in the signal path: running, or delaying while off.
        let in_path = |node: &&u8| {
            let node = usize::from(**node) % N;
            self.slots[node] > 0 || self.lines[node].len() > 0
        };
        if order.iter().filter(in_path).eq(asked.iter().filter(in_path)) {
            self.order = Some(asked);
            self.aside = 0;
            return;
        }
        let differs = |i: &usize| order[*i] != asked[*i];
        let (Some(first), Some(last)) = ((0..N).find(differs), (0..N).rfind(differs)) else {
            return;
        };
        let stretch = order
            .get(first..=last)
            .unwrap_or(&[])
            .iter()
            .map(|&node| usize::from(node) % N);
        let alone = stretch
            .clone()
            .filter(|&node| self.slots[node] > 0 && !rack.can_fork(node))
            .fold(0, |mask, node| mask | bit(node));
        if alone != 0 {
            self.aside |= alone;
        } else if (0..N).all(|node| self.to_go(node, on) == 0) {
            let mut delay = 0;
            for node in stretch {
                self.old_lines[node].copy_from(&self.lines[node]);
                delay += self.lines[node].len();
                if self.slots[node] > 0 {
                    delay += self.settle[node];
                    rack.fork(node);
                }
            }
            // The inputs turn to their new sources, the new order fills up, then the output turns.
            let len = self.fade + delay + self.fade;
            self.moving = Some(Move {
                from: order,
                to: asked,
                first,
                last,
                progress: 0,
                len,
            });
        }
    }

    /// A block while two orders run: once up to where they differ, both across that stretch, and
    /// once again after it. Out of line: it runs only during a move, and its buffers would
    /// otherwise sit in the stack frame of every block.
    #[inline(never)]
    fn run_move(&mut self, rack: &mut impl Rack, m: &Move<N>, on: u16, l: &mut [f32], r: &mut [f32]) {
        // At most `CHUNK` samples come here.
        let (len, fade) = (l.len().min(CHUNK), self.fade);
        for &node in m.from.get(..m.first).unwrap_or(&[]) {
            self.run_slot(rack, usize::from(node), on, l, r);
        }
        // What each node hears in the old order, for the new one to start from.
        let turning = m.progress < fade;
        // Zeroed only while the inputs turn: the rest of a move does not touch it.
        if turning {
            self.heard = [[[0.0; CHUNK]; 2]; N];
        }
        let mut old = copy(l, r);
        let [old_l, old_r] = &mut old;
        let (old_l, old_r) = (&mut old_l[..len], &mut old_r[..len]);
        let stretch = m.first..=m.last;
        for &node in m.from.get(stretch.clone()).unwrap_or(&[]) {
            let node = usize::from(node) % N;
            if turning {
                copy_into(&mut self.heard[node], old_l, old_r);
            }
            self.run_in_move(rack, node, true, old_l, old_r);
        }
        for &node in m.to.get(stretch).unwrap_or(&[]) {
            let node = usize::from(node) % N;
            // From the old source to the new one: a jump here would be echoed by the node later.
            if turning {
                crossfade(l, r, &self.heard[node], |i| {
                    (m.progress + i + 1).min(fade) as f32 / fade as f32
                });
            }
            self.run_in_move(rack, node, false, l, r);
        }
        let turn = m.len - fade;
        crossfade(l, r, &old, |i| {
            (m.progress + i + 1).saturating_sub(turn).min(fade) as f32 / fade as f32
        });
        for &node in m.to.get(m.last + 1..).unwrap_or(&[]) {
            self.run_slot(rack, usize::from(node), on, l, r);
        }
    }

    /// A node between the two orders: its switch holds still until the move is over.
    fn run_in_move(&mut self, rack: &mut impl Rack, node: usize, old: bool, l: &mut [f32], r: &mut [f32]) {
        let node = node % N;
        let on = self.slots[node] == self.full(node);
        let outgoing = old && self.replacing().is_some();
        let line = if old {
            &mut self.old_lines[node]
        } else {
            &mut self.lines[node]
        };
        if on {
            line.feed(l, r);
            if outgoing {
                rack.process_outgoing(node, l, r);
            } else {
                rack.process(node, old, l, r);
            }
        } else {
            line.process(l, r);
        }
    }

    /// A node that stays in its place: running, standing by as a delay, or crossfading between.
    fn run_slot(&mut self, rack: &mut impl Rack, node: usize, on: u16, l: &mut [f32], r: &mut [f32]) {
        let node = node % N;
        let (wanted, from) = (self.wanted(node, on), self.slots[node]);
        let (prime, full, fade) = (self.prime(node), self.full(node), self.fade);
        if !wanted && from <= prime {
            self.slots[node] = 0;
            self.lines[node].process(l, r);
            return;
        }
        if from == 0 {
            // It still holds audio from when it was switched off.
            rack.reset(node);
        }
        if wanted && from == full {
            self.lines[node].feed(l, r);
            rack.process(node, false, l, r);
            return;
        }
        // Crossfading: at most `CHUNK` samples come here.
        let len = l.len().min(CHUNK);
        let mut dry = copy(l, r);
        let [dl, dr] = &mut dry;
        self.lines[node].process(&mut dl[..len], &mut dr[..len]);
        // The node's input fades in, so that it does not record the jump of being switched on.
        if from < fade {
            ramp(l, r, |i| (from + i + 1).min(fade) as f32 / fade as f32);
        }
        rack.process(node, false, l, r);
        crossfade(l, r, &dry, |i| {
            let slot = if wanted {
                (from + i + 1).min(full)
            } else {
                from.saturating_sub(i + 1)
            };
            slot.saturating_sub(prime) as f32 / fade as f32
        });
        let to = if wanted {
            (from + len).min(full)
        } else {
            from.saturating_sub(len)
        };
        self.slots[node] = if !wanted && to <= prime { 0 } else { to };
    }
}
