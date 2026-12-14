// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The real-time kernel of the effect chain, run like the inserts of a console strip. It knows
//! nodes only by number: what each one does to a block is the [`Rack`]'s business, and the order
//! they run in is a list that may change at any block. It guarantees, in bounded time, without
//! allocating, and with strict 1x worst-case execution time (no stage or chain stretch ever runs
//! two instances in parallel on the same sample):
//!
//! - one latency: every node costs its delay whether it runs or not, a delay line standing in;
//! - switching a node crossfades that single stage with its delay line over 10 ms, the others
//!   untouched;
//! - structural transitions (reordering the chain, changing the compressor's transform or
//!   granularity, or replacing a host convolver / live node) execute a deterministic Mute-Swap:
//!   5 ms half-cosine fade-out -> swap at silence -> silent warm-up if `settle > 0` -> 5 ms
//!   half-cosine fade-in.

use crate::runtime::delay::Delay;
use crate::runtime::fade::{CHUNK, copy, crossfade, ramp, ramp_cosine};

/// The processors behind the node numbers.
pub(crate) trait Rack {
    fn process(&mut self, node: usize, left: &mut [f32], right: &mut [f32]);
    fn pending(&mut self, node: usize) -> Option<usize>;
    fn adopt(&mut self, node: usize);
    fn reset(&mut self, node: usize);
    /// Clears signal buffers while preserving gain-reduction envelopes (for Mute-Swap).
    fn reset_signal(&mut self, node: usize);
    /// Whether the node can emit non-zero output for zero input (e.g. a host live synth/offset).
    fn may_emit_dc(&self, node: usize) -> bool;
}

/// Structural action performed at the silent midpoint of a Mute-Swap.
#[derive(Clone, Copy)]
enum SwapAction<const N: usize> {
    Reorder([u8; N]),
    Reconfigure(usize),
    HostReplace { node: usize, settle: usize },
}

impl<const N: usize> SwapAction<N> {
    fn ramp_target(&self) -> Option<usize> {
        match *self {
            Self::Reorder(_) => None,
            Self::Reconfigure(node) | Self::HostReplace { node, .. } => Some(node % N),
        }
    }
}

/// Deterministic phase of a strict 1x WCET Mute-Swap.
#[derive(Clone, Copy)]
enum SwapPhase {
    FadeOut { progress: usize },
    AwaitingHost,
    Warmup { elapsed: usize, total: usize },
    FadeIn { progress: usize, warmup: usize },
}

impl SwapPhase {
    fn after_swap(warmup: usize) -> Self {
        if warmup > 0 {
            Self::Warmup {
                elapsed: 0,
                total: warmup,
            }
        } else {
            Self::FadeIn { progress: 0, warmup: 0 }
        }
    }
}

#[derive(Clone, Copy)]
struct Swap<const N: usize> {
    action: SwapAction<N>,
    phase: SwapPhase,
    /// Stage switches frozen for the duration of the swap so bypasses do not interleave.
    frozen_on: u16,
}

pub(crate) struct Kernel<'a, const N: usize> {
    /// Order being run; `None` until the first block, which applies everything at once.
    order: Option<[u8; N]>,
    /// How far each node is into being heard: 0 is off. Up to `prime` it runs unheard (its delay,
    /// what `settle` asks, and the fading in of its input), then it is crossfaded in until `full`.
    slots: [usize; N],
    /// Samples a node needs before its output means something, beyond its delay (a spectral frame
    /// or a linear-phase impulse response with a delay built in).
    settle: [usize; N],
    swap: Option<Swap<N>>,
    slot_fade: usize,
    mute_fade: usize,
    /// Stand in for the nodes that delay while they are off.
    lines: [Delay<'a>; N],
}

fn bit(node: usize) -> u16 {
    1 << node
}

// Node numbers come from orders read at run time, so the compiler cannot see that they are below
// `N`. Each method that indexes by one first takes it `% N`, which changes nothing for a real node
// and leaves no bounds check, hence no panic, in the loops of the audio thread.
impl<'a, const N: usize> Kernel<'a, N> {
    /// `delays[node]` samples of delay per node; `memory` must hold twice their sum.
    pub(crate) fn new(
        delays: [usize; N],
        slot_fade: usize,
        mute_fade: usize,
        mut memory: &'a mut [f32],
    ) -> Option<Self> {
        let mut kernel = Self {
            order: None,
            slots: [0; N],
            settle: [0; N],
            swap: None,
            slot_fade: slot_fade.max(1),
            mute_fade: mute_fade.max(1),
            lines: core::array::from_fn(|_| Delay::new(&mut [])),
        };
        for (node, &delay) in delays.iter().enumerate() {
            let (head, rest) = core::mem::take(&mut memory).split_at_mut_checked(2 * delay)?;
            kernel.lines[node] = Delay::new(head);
            memory = rest;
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
        self.swap = None;
        self.lines.iter_mut().for_each(Delay::reset);
    }

    /// Samples left of the Mute-Swap under way, if any.
    pub(crate) fn remaining(&self) -> Option<usize> {
        let swap = self.swap?;
        let warmup_after = match swap.action {
            SwapAction::Reorder(_) | SwapAction::Reconfigure(_) => 0,
            SwapAction::HostReplace { settle, .. } => settle,
        };
        let rem = match swap.phase {
            SwapPhase::FadeOut { progress } => (self.mute_fade - progress) + warmup_after + self.mute_fade,
            SwapPhase::AwaitingHost => warmup_after + self.mute_fade,
            SwapPhase::Warmup { elapsed, total } => (total - elapsed) + self.mute_fade,
            SwapPhase::FadeIn { progress, .. } => self.mute_fade - progress,
        };
        Some(rem)
    }

    fn start_swap(&mut self, action: SwapAction<N>, frozen_on: u16) {
        self.swap = Some(Swap {
            action,
            phase: SwapPhase::FadeOut { progress: 0 },
            frozen_on,
        });
    }

    /// Requests handing `node` over to a new host processor needing `settle` samples beyond its
    /// delay: `Ok(())` to swap now (silent or off), `Err(wait)` to call again after `wait` samples.
    pub(crate) fn replace(&mut self, node: usize, on: u16, settle: usize) -> Result<(), usize> {
        let node = node % N;
        if let Some(Swap {
            action: SwapAction::HostReplace { node: n, .. },
            phase,
            frozen_on,
        }) = self.swap
            && n == node
        {
            match phase {
                SwapPhase::AwaitingHost => {
                    self.settle[node] = settle;
                    self.slots[node] = self.full(node);
                    let warmup = self.lines[node].len() + settle;
                    self.swap = Some(Swap {
                        action: SwapAction::HostReplace { node, settle },
                        phase: SwapPhase::after_swap(warmup),
                        frozen_on,
                    });
                    return Ok(());
                }
                SwapPhase::FadeOut { progress } => return Err(self.mute_fade - progress),
                _ => {}
            }
        }
        if let Some(wait) = self.remaining() {
            return Err(wait.max(1));
        }
        if self.order.is_none() || self.slots[node] <= self.prime(node) {
            (self.slots[node], self.settle[node]) = (0, settle);
            return Ok(());
        }
        if let Some(wait) = (0..N).map(|n| self.to_go(n, on)).max().filter(|&wait| wait > 0) {
            return Err(wait);
        }
        self.start_swap(SwapAction::HostReplace { node, settle }, on);
        Err(self.mute_fade)
    }

    fn prime(&self, node: usize) -> usize {
        let node = node % N;
        self.lines[node].len() + self.settle[node] + self.slot_fade
    }

    fn full(&self, node: usize) -> usize {
        self.prime(node) + self.slot_fade
    }

    /// Samples until the node has finished coming in or going out.
    fn to_go(&self, node: usize, on: u16) -> usize {
        let node = node % N;
        if on & bit(node) != 0 {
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
                self.slots[node] = if on & bit(node) != 0 { self.full(node) } else { 0 };
            }
            self.order = Some(asked);
        }
        let n = left.len().min(right.len());
        let mut done = 0;
        while done < n {
            if self.swap.is_none() {
                self.follow(asked, on);
            } else if let Some(Swap {
                action: SwapAction::Reorder(ref mut target),
                phase: SwapPhase::FadeOut { .. },
                ..
            }) = self.swap
            {
                // A newer order arrived before the fade-out finished: switch straight to it.
                *target = asked;
            }
            if self.swap.is_none() {
                self.reconfigure(rack, on);
            }

            let mut len = n - done;
            if let Some(swap) = self.swap {
                match swap.phase {
                    SwapPhase::FadeOut { progress } => len = len.min(self.mute_fade - progress),
                    SwapPhase::AwaitingHost => {
                        if let (Some(l), Some(r)) = (left.get_mut(done..n), right.get_mut(done..n)) {
                            l.fill(0.0);
                            r.fill(0.0);
                        }
                        return;
                    }
                    SwapPhase::Warmup { elapsed, total } => {
                        let ramp_rem = self.mute_fade.saturating_sub(elapsed);
                        len = len.min(total - elapsed).min(if ramp_rem > 0 { ramp_rem } else { len });
                    }
                    SwapPhase::FadeIn { progress, warmup } => {
                        let ramp_rem = self.mute_fade.saturating_sub(warmup.saturating_add(progress));
                        len = len
                            .min(self.mute_fade - progress)
                            .min(if ramp_rem > 0 { ramp_rem } else { len });
                    }
                }
            } else {
                // A stretch ends where a node finishes coming in or going out: whatever waits for
                // that (a swap) then starts on the same sample whatever the block size.
                for to_go in (0..N).map(|node| self.to_go(node, on)).filter(|&to_go| to_go > 0) {
                    len = len.min(CHUNK).min(to_go);
                }
            }

            let (Some(l), Some(r)) = (left.get_mut(done..done + len), right.get_mut(done..done + len)) else {
                return;
            };
            if let Some(swap) = self.swap {
                self.run_swap(rack, swap, l, r);
            } else {
                for node in self.order.unwrap_or(asked) {
                    self.run_slot(rack, usize::from(node), on, l, r);
                }
            }
            done += len;
        }
    }

    fn take_up(&mut self, rack: &mut impl Rack, node: usize) -> bool {
        let node = node % N;
        if let Some(settle) = rack.pending(node) {
            rack.adopt(node);
            self.settle[node] = settle;
            true
        } else {
            false
        }
    }

    /// Takes up what a node has waiting, once nothing is under way: if it is heard, via a
    /// strict 1x WCET Mute-Swap.
    fn reconfigure(&mut self, rack: &mut impl Rack, on: u16) {
        let Some(order) = self.order else { return };
        if (0..N).any(|node| self.to_go(node, on) > 0) {
            return;
        }
        for node in order.into_iter().map(|node| usize::from(node) % N) {
            if rack.pending(node).is_none() {
                continue;
            }
            if self.slots[node] != self.full(node) {
                self.take_up(rack, node);
                self.slots[node] = 0;
                continue;
            }
            self.start_swap(SwapAction::Reconfigure(node), on);
            return;
        }
    }

    /// Takes up a new order: at once if that cannot be heard, else via Mute-Swap.
    fn follow(&mut self, asked: [u8; N], on: u16) {
        let order = self.order.unwrap_or(asked);
        // The nodes in the signal path: running, or delaying while off.
        let in_path = |node: &&u8| {
            let node = usize::from(**node) % N;
            self.slots[node] > 0 || self.lines[node].len() > 0
        };
        if order.iter().filter(in_path).eq(asked.iter().filter(in_path)) {
            self.order = Some(asked);
            return;
        }
        if (0..N).all(|node| self.to_go(node, on) == 0) {
            self.start_swap(SwapAction::Reorder(asked), on);
        }
    }

    /// Runs `order` once with optional `half_cosine` input ramp (at the chain entry or at a
    /// replaced host slot) so stateful echo/FDN stages never ingest a step discontinuity.
    fn run_chain_ramped(
        &mut self,
        rack: &mut impl Rack,
        order: [u8; N],
        frozen_on: u16,
        ramp_at: Option<(Option<usize>, usize)>,
        l: &mut [f32],
        r: &mut [f32],
    ) {
        let fade = self.mute_fade;
        if let Some((None, progress)) = ramp_at {
            ramp_cosine(l, r, |i| (progress + i + 1) as f32 / fade as f32);
        }
        for raw in order {
            let node = usize::from(raw) % N;
            if let Some((Some(target), progress)) = ramp_at
                && node == target
            {
                ramp_cosine(l, r, |i| (progress + i + 1) as f32 / fade as f32);
            }
            self.run_slot(rack, node, frozen_on, l, r);
            if let Some((target, progress)) = ramp_at
                && target.is_none_or(|t| t == node)
                && frozen_on & bit(node) != 0
                && rack.may_emit_dc(node)
            {
                ramp_cosine(l, r, |i| (progress + i + 1) as f32 / fade as f32);
            }
        }
    }

    /// Clears signal buffers of stages after `pivot` in `order` (or all stages when `pivot` is
    /// `None`), preserving compressor gain envelopes so echo/FDN stages never ingest a step.
    fn reset_from(&mut self, rack: &mut impl Rack, order: [u8; N], pivot: Option<usize>, frozen_on: u16) {
        let mut past = pivot.is_none();
        for raw in order {
            let node = usize::from(raw) % N;
            if past {
                self.lines[node].reset();
                if frozen_on & bit(node) != 0 {
                    rack.reset_signal(node);
                }
            } else if pivot == Some(node) {
                past = true;
            }
        }
    }

    /// Runs one slice of a Mute-Swap in strict 1x WCET. Out of line so the steady path keeps its
    /// minimal frame.
    #[inline(never)]
    fn run_swap(&mut self, rack: &mut impl Rack, mut swap: Swap<N>, l: &mut [f32], r: &mut [f32]) {
        let len = l.len().min(r.len());
        let order = self.order.unwrap_or_else(|| core::array::from_fn(|i| i as u8));
        let fade = self.mute_fade;
        match swap.phase {
            SwapPhase::FadeOut { mut progress } => {
                self.run_chain_ramped(rack, order, swap.frozen_on, None, l, r);
                ramp_cosine(l, r, |i| 1.0 - (progress + i + 1) as f32 / fade as f32);
                progress += len;
                if progress < fade {
                    swap.phase = SwapPhase::FadeOut { progress };
                    self.swap = Some(swap);
                } else {
                    match swap.action {
                        SwapAction::Reorder(new_order) => {
                            self.order = Some(new_order);
                            self.reset_from(rack, new_order, None, swap.frozen_on);
                            let warmup: usize = (0..N)
                                .filter(|&node| swap.frozen_on & bit(node) != 0)
                                .map(|node| self.settle[node])
                                .sum();
                            swap.phase = SwapPhase::after_swap(warmup);
                        }
                        SwapAction::Reconfigure(node) => {
                            let node = node % N;
                            let warmup = if self.take_up(rack, node) {
                                self.slots[node] = self.full(node);
                                self.reset_from(rack, order, Some(node), swap.frozen_on);
                                self.settle[node]
                            } else {
                                0
                            };
                            swap.phase = SwapPhase::after_swap(warmup);
                        }
                        SwapAction::HostReplace { node, .. } => {
                            self.reset_from(rack, order, Some(node % N), swap.frozen_on);
                            swap.phase = SwapPhase::AwaitingHost;
                        }
                    }
                    self.swap = Some(swap);
                }
            }
            SwapPhase::AwaitingHost => {
                l.fill(0.0);
                r.fill(0.0);
            }
            SwapPhase::Warmup { mut elapsed, total } => {
                let input_ramp = (elapsed < fade).then_some((swap.action.ramp_target(), elapsed));
                self.run_chain_ramped(rack, order, swap.frozen_on, input_ramp, l, r);
                l.fill(0.0);
                r.fill(0.0);
                elapsed += len;
                swap.phase = if elapsed < total {
                    SwapPhase::Warmup { elapsed, total }
                } else {
                    SwapPhase::FadeIn {
                        progress: 0,
                        warmup: total,
                    }
                };
                self.swap = Some(swap);
            }
            SwapPhase::FadeIn { mut progress, warmup } => {
                let since_swap = warmup.saturating_add(progress);
                let input_ramp = (since_swap < fade).then_some((swap.action.ramp_target(), since_swap));
                self.run_chain_ramped(rack, order, swap.frozen_on, input_ramp, l, r);
                if warmup > 0 {
                    ramp_cosine(l, r, |i| (progress + i + 1) as f32 / fade as f32);
                }
                progress += len;
                self.swap = (progress < fade).then_some(Swap {
                    phase: SwapPhase::FadeIn { progress, warmup },
                    ..swap
                });
            }
        }
    }

    /// A node that stays in its place: running, standing by as a delay, or crossfading between.
    fn run_slot(&mut self, rack: &mut impl Rack, node: usize, on: u16, l: &mut [f32], r: &mut [f32]) {
        let node = node % N;
        let (wanted, from) = (on & bit(node) != 0, self.slots[node]);
        let (prime, full, fade) = (self.prime(node), self.full(node), self.slot_fade);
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
            rack.process(node, l, r);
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
        rack.process(node, l, r);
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
