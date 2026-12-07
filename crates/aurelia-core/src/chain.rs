// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Order of the movable stages: the first one receives the input, as on a console channel.
//! The second half of this file is how [`AureliaCore`] runs that order.

use crate::{AureliaCore, LiveDspNode, StereoConvolverPair, scrub};

/// A stage the host can move. The limiter and the dither are always last and are not listed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Saturator,
    Eq,
    Convolver,
    Live,
    Crossfeed,
    Widener,
    Reverb,
}

pub const STAGE_COUNT: usize = 7;

impl Stage {
    /// Every stage, in the default order.
    pub const ALL: [Self; STAGE_COUNT] = [
        Self::Saturator,
        Self::Eq,
        Self::Convolver,
        Self::Live,
        Self::Crossfeed,
        Self::Widener,
        Self::Reverb,
    ];
}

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
    on: u16,
}

impl Layout {
    fn has(self, stage: Stage) -> bool {
        self.on & (1 << stage as u16) != 0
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
    /// Runs the movable stages, fading around a change of order or switches so that it does not
    /// click.
    pub(crate) fn run_chain<F, L>(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        convolver_lr: &mut Option<StereoConvolverPair<'_, '_, F>>,
        live_node: &mut Option<&mut L>,
    ) where
        F: rtconv_simd::fft::FftEngine,
        L: LiveDspNode,
    {
        let wanted = self.wanted();
        let total = self.fade_len;
        let mut active = *self.active.get_or_insert(wanted);
        let mut done = 0;
        while done < l.len() {
            if self.fade == Fade::Steady && active != wanted {
                // Moving a stage that is switched off is inaudible: no dip.
                if active.running().eq(wanted.running()) {
                    active = wanted;
                } else {
                    self.fade = Fade::Out(0);
                }
            }
            let rest = l.len() - done;
            let len = match self.fade {
                Fade::Steady => rest,
                Fade::Out(k) | Fade::In(k) => rest.min(total - k),
            };
            let (sl, sr) = (&mut l[done..done + len], &mut r[done..done + len]);
            let fade = self.fade;
            let gain = move |i: usize| match fade {
                Fade::Steady => 1.0,
                Fade::Out(k) => (total - k - i - 1) as f32 / total as f32,
                Fade::In(k) => (k + i + 1) as f32 / total as f32,
            };
            // Ramped on the way in as well, so that no delay line records a jump to repeat later.
            if fade != Fade::Steady {
                ramp(sl, sr, gain);
            }
            self.run_stages(active, sl, sr, convolver_lr, live_node);
            if fade != Fade::Steady {
                ramp(sl, sr, gain);
            }
            self.fade = match fade {
                Fade::Steady => Fade::Steady,
                Fade::Out(k) if k + len < total => Fade::Out(k + len),
                Fade::Out(_) => {
                    // A stage that was off still holds audio from when it was switched off.
                    for stage in wanted.running().filter(|&s| !active.has(s)) {
                        self.reset_stage(stage, convolver_lr, live_node);
                    }
                    active = wanted;
                    Fade::In(0)
                }
                Fade::In(k) if k + len < total => Fade::In(k + len),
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
        L: LiveDspNode,
    {
        for stage in layout.running() {
            match stage {
                Stage::Saturator => self.analog.process_in_place(l, r),
                Stage::Eq => self.eq.process_in_place(l, r),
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
                Stage::Crossfeed => self.crossfeed.process_in_place(l, r),
                Stage::Widener => self.widener.process_in_place(l, r),
                Stage::Reverb => self.reverb.process_in_place(l, r),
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
        L: LiveDspNode,
    {
        match stage {
            Stage::Saturator => self.analog.reset(),
            Stage::Eq => self.eq.reset(),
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
            Stage::Crossfeed => self.crossfeed.reset(),
            Stage::Widener => self.widener.reset(),
            Stage::Reverb => self.reverb.reset(),
        }
    }

    /// The layout the parameters ask for.
    fn wanted(&self) -> Layout {
        let p = &self.params;
        // Same order as `Stage::ALL`.
        let switches = [
            p.analog_enabled,
            p.eq_enabled,
            p.convolver_enabled,
            p.live_enabled,
            p.crossfeed_enabled,
            p.widener_enabled,
            p.reverb_enabled,
        ];
        let on = Stage::ALL
            .iter()
            .zip(switches)
            .fold(0, |on, (&s, enabled)| on | (u16::from(enabled) << s as u16));
        Layout { order: p.order, on }
    }
}
