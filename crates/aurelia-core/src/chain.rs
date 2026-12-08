// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Order of the movable stages: the first one receives the input, as on a console channel.
//! The second half of this file is how [`AureliaCore`] runs that order.

use crate::{AureliaCore, LiveDspNode, STAGE_COUNT, Stage, StageSet, StereoConvolverPair, scrub};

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

/// An order together with which of its stages are switched on.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Layout {
    order: ChainOrder,
    on: StageSet,
}

impl Layout {
    fn has(self, stage: Stage) -> bool {
        self.on.contains(stage)
    }

    /// The stages that process audio, input first.
    fn running(self) -> impl Iterator<Item = Stage> {
        self.order.0.into_iter().filter(move |&s| self.has(s))
    }
}

/// Progress of a change of layout, in samples done of the current ramp.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Fade {
    Steady,
    Out(usize),
    In(usize),
}

fn ramp(left: &mut [f32], right: &mut [f32], gain: impl Fn(usize) -> f32) {
    for (i, (a, b)) in left.iter_mut().zip(right).enumerate() {
        let g = gain(i);
        *a *= g;
        *b *= g;
    }
}

impl AureliaCore<'_> {
    /// Whether the stage is processing audio. Nothing is until the first block.
    pub(crate) fn is_running(&self, stage: Stage) -> bool {
        self.active.is_some_and(|a| a.has(stage))
    }

    /// Asks for the fade of a change of order around `stage`, so that the host can replace what
    /// it runs (impulse response, live node) while the output is silent. Does nothing, and nothing
    /// needs to be awaited, when the stage is not running.
    pub fn dip(&mut self, stage: Stage) {
        if self.is_running(stage) {
            self.dip = true;
        }
    }

    /// While a [`Self::dip`] has not reached silence: how many samples to process, at most, before
    /// asking again. `None` once the replacement can be made (or if none was asked for).
    pub fn dip_remaining(&self) -> Option<usize> {
        let hold = self.active.map_or(0, |a| self.settle(a));
        self.dip.then(|| match self.fade {
            Fade::Steady => self.fade_len,
            Fade::Out(k) => self.fade_len - k,
            Fade::In(k) => self.fade_len + hold - k,
        })
    }

    /// Samples the running modules' filters need to settle after a change. The output stays muted
    /// that long before fading back in, or their delay would carry the jump past the muted point.
    fn settle(&self, layout: Layout) -> usize {
        let latency: f32 = layout.running().filter_map(|s| self.module(s)).map(|m| m.latency()).sum();
        if latency > 0.0 { (2.0 * latency) as usize + 1 } else { 0 }
    }

    /// Runs the movable stages, fading around a change of order or switches so that it does not
    /// click.
    // shortcut: the stages keep their state across the change, so tails survive, but a delay line
    // also keeps the splice between the old and the new signal and can repeat it once the fade is
    // over (about -34 dB with a single strong echo); reset the moved stages if that is ever heard.
    pub(crate) fn run_chain<F, L>(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        convolver_lr: &mut Option<StereoConvolverPair<'_, '_, F>>,
        live_node: &mut Option<&mut L>,
    ) where
        F: rtconv_simd::fft::FftEngine,
        L: LiveDspNode + ?Sized,
    {
        let wanted = self.wanted();
        let total = self.fade_len;
        let mut active = *self.active.get_or_insert(wanted);
        let mut done = 0;
        while done < l.len() {
            if self.fade == Fade::Steady && (active != wanted || self.dip) {
                // Moving a stage that is switched off is inaudible: no dip.
                if !self.dip && active.running().eq(wanted.running()) {
                    active = wanted;
                } else {
                    self.fade = Fade::Out(0);
                }
            }
            let rest = l.len() - done;
            let hold = self.settle(active);
            let len = match self.fade {
                Fade::Steady => rest,
                Fade::Out(k) => rest.min(total - k),
                Fade::In(k) => rest.min(total + hold - k),
            };
            let (sl, sr) = (&mut l[done..done + len], &mut r[done..done + len]);
            let fade = self.fade;
            // `delay` postpones the fade-in only.
            let gain = move |delay: usize| {
                move |i: usize| match fade {
                    Fade::Steady => 1.0,
                    Fade::Out(k) => (total - k - i - 1) as f32 / total as f32,
                    Fade::In(k) => ((k + i + 1).saturating_sub(delay).min(total)) as f32 / total as f32,
                }
            };
            // Ramped on the way in as well, so that no delay line records a jump to repeat later.
            if fade != Fade::Steady {
                ramp(sl, sr, gain(0));
            }
            self.run_stages(active, sl, sr, convolver_lr, live_node);
            if fade != Fade::Steady {
                ramp(sl, sr, gain(hold));
            }
            self.fade = match fade {
                Fade::Steady => Fade::Steady,
                Fade::Out(k) if k + len < total => Fade::Out(k + len),
                Fade::Out(_) => {
                    self.apply_restarts();
                    // A stage that was off still holds audio from when it was switched off.
                    for stage in wanted.running().filter(|&s| !active.has(s)) {
                        self.reset_stage(stage, convolver_lr, live_node);
                    }
                    active = wanted;
                    self.dip = false;
                    Fade::In(0)
                }
                Fade::In(k) if k + len < total + hold => Fade::In(k + len),
                Fade::In(_) => Fade::Steady,
            };
            done += len;
        }
        self.active = Some(active);
    }

    fn run_stages<F, L>(
        &mut self,
        layout: Layout,
        l: &mut [f32],
        r: &mut [f32],
        convolver_lr: &mut Option<StereoConvolverPair<'_, '_, F>>,
        live_node: &mut Option<&mut L>,
    ) where
        F: rtconv_simd::fft::FftEngine,
        L: LiveDspNode + ?Sized,
    {
        for stage in layout.running() {
            match stage {
                Stage::Convolver => {
                    if let Some((conv_l, conv_r, tmp_l, tmp_r)) = convolver_lr.as_mut()
                        && !tmp_l.is_empty()
                        && !tmp_r.is_empty()
                    {
                        let step = tmp_l.len().min(tmp_r.len());
                        for (cl, cr) in l.chunks_mut(step).zip(r.chunks_mut(step)) {
                            let m = cl.len();
                            // On error the dry signal is kept rather than stale scratch contents.
                            if conv_l.process_block(cl, &mut tmp_l[..m]).is_ok() {
                                cl.copy_from_slice(&tmp_l[..m]);
                            }
                            if conv_r.process_block(cr, &mut tmp_r[..m]).is_ok() {
                                cr.copy_from_slice(&tmp_r[..m]);
                            }
                        }
                    }
                }
                Stage::Live => {
                    if let Some(node) = live_node.as_mut() {
                        node.process_in_place(l, r);
                        scrub(l, r);
                    }
                }
                _ => {
                    if let Some(module) = self.module_mut(stage) {
                        module.process(l, r);
                    }
                }
            }
        }
    }

    fn reset_stage<F, L>(
        &mut self,
        stage: Stage,
        convolver_lr: &mut Option<StereoConvolverPair<'_, '_, F>>,
        live_node: &mut Option<&mut L>,
    ) where
        F: rtconv_simd::fft::FftEngine,
        L: LiveDspNode + ?Sized,
    {
        match stage {
            Stage::Convolver => {
                if let Some((conv_l, conv_r, ..)) = convolver_lr.as_mut() {
                    conv_l.reset();
                    conv_r.reset();
                }
            }
            Stage::Live => {
                if let Some(node) = live_node.as_mut() {
                    node.reset();
                }
            }
            _ => {
                if let Some(module) = self.module_mut(stage) {
                    module.reset();
                }
            }
        }
    }

    /// The layout the parameters ask for.
    fn wanted(&self) -> Layout {
        Layout { order: self.params.order, on: self.params.stages }
    }
}
