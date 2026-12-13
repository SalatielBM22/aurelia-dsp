// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! What the [`Kernel`](crate::runtime::kernel::Kernel)'s node numbers stand for: the core's own modules and
//! the processors the host lends for a block, each with the second instance a move needs. This is
//! the only place where the kernel meets the DSP.

use rtconv_simd::fft::FftEngine;

use crate::runtime::fade::CHUNK;
use crate::runtime::kernel::Rack;
use crate::{
    AnalogSaturator, Bs2bCrossfeed, Compressor3, ConvolverNode, DspModule, FdnReverb, HostSlots, LiveDspNode,
    ParametricEqBank, STAGE_COUNT, Stage, StereoWidener, VirtualBass, scrub,
};

/// The stage of a kernel node. `% STAGE_COUNT` changes nothing for a real node and leaves the
/// compiler no bounds check, hence no panic, to put in the kernel's loops.
fn stage_of(node: usize) -> Stage {
    Stage::ALL[node % STAGE_COUNT]
}

/// The second instances of the core's own modules, in use only while the order changes.
pub(crate) struct Spares<'a> {
    pub(crate) analog: AnalogSaturator,
    pub(crate) eq: ParametricEqBank,
    pub(crate) bass: VirtualBass,
    pub(crate) crossfeed: Bs2bCrossfeed,
    pub(crate) widener: StereoWidener,
    pub(crate) reverb: FdnReverb<'a>,
    pub(crate) compressor: Compressor3<'a>,
}

/// A second left and right convolver with the same responses as the pair of the block, so that the
/// convolver can be moved without dropping out; or, during a replacement, the outgoing pair.
pub type SpareConvolvers<'a> = (&'a mut dyn ConvolverNode, &'a mut dyn ConvolverNode);

/// The core's modules, borrowed apart from the kernel.
pub(crate) struct Nodes<'c, 'a> {
    pub(crate) analog: &'c mut AnalogSaturator,
    pub(crate) eq: &'c mut ParametricEqBank,
    pub(crate) bass: &'c mut VirtualBass,
    pub(crate) crossfeed: &'c mut Bs2bCrossfeed,
    pub(crate) widener: &'c mut StereoWidener,
    pub(crate) reverb: &'c mut FdnReverb<'a>,
    pub(crate) compressor: &'c mut Compressor3<'a>,
    pub(crate) spares: &'c mut Spares<'a>,
    /// Host processors whose second instance is the one in use, one bit each.
    pub(crate) flipped: &'c mut u16,
}

impl Nodes<'_, '_> {
    /// The module of a stage, or with `old` its spare; `None` for the host's slots.
    fn module(&mut self, stage: Stage, old: bool) -> Option<&mut dyn DspModule> {
        let spares = &mut *self.spares;
        Some(match stage {
            Stage::Saturator if old => &mut spares.analog,
            Stage::Saturator => &mut *self.analog,
            Stage::Eq if old => &mut spares.eq,
            Stage::Eq => &mut *self.eq,
            Stage::VirtualBass if old => &mut spares.bass,
            Stage::VirtualBass => &mut *self.bass,
            Stage::Crossfeed if old => &mut spares.crossfeed,
            Stage::Crossfeed => &mut *self.crossfeed,
            Stage::Widener if old => &mut spares.widener,
            Stage::Widener => &mut *self.widener,
            Stage::Reverb if old => &mut spares.reverb,
            Stage::Reverb => &mut *self.reverb,
            Stage::Compressor if old => &mut spares.compressor,
            Stage::Compressor => &mut *self.compressor,
            Stage::Convolver | Stage::Live => return None,
        })
    }
}

/// Convolves a block in place, the scratch buffers setting how much at a time.
fn run_pair(
    conv_l: &mut dyn ConvolverNode,
    conv_r: &mut dyn ConvolverNode,
    tmp_l: &mut [f32],
    tmp_r: &mut [f32],
    left: &mut [f32],
    right: &mut [f32],
) {
    let step = tmp_l.len().min(tmp_r.len());
    if step == 0 {
        return;
    }
    for (cl, cr) in left.chunks_mut(step).zip(right.chunks_mut(step)) {
        let m = cl.len();
        let (Some(tl), Some(tr)) = (tmp_l.get_mut(..m), tmp_r.get_mut(..m)) else {
            return;
        };
        // On error the dry signal is kept rather than stale scratch contents.
        if conv_l.process_block(cl, tl).is_ok() {
            cl.iter_mut().zip(tl.iter()).for_each(|(out, &y)| *out = y);
        }
        if conv_r.process_block(cr, tr).is_ok() {
            cr.iter_mut().zip(tr.iter()).for_each(|(out, &y)| *out = y);
        }
    }
}

/// Everything the kernel runs during one call.
pub(crate) struct Block<'x, 'c, 'a, 'h, 'w, F: FftEngine, L: LiveDspNode + ?Sized> {
    pub(crate) nodes: Nodes<'c, 'a>,
    pub(crate) slots: &'x mut HostSlots<'h, 'w, F, L>,
}

impl<F: FftEngine, L: LiveDspNode + ?Sized> Block<'_, '_, '_, '_, '_, F, L> {
    /// Whether the second instance of a host processor is the one that plays (or, with `old`, the
    /// one that played before a move).
    fn second(&self, stage: Stage, old: bool) -> bool {
        (*self.nodes.flipped & (1 << stage as u16) != 0) != old
    }

    /// A core module, the compressor with the host's transform.
    fn run_module(&mut self, stage: Stage, old: bool, left: &mut [f32], right: &mut [f32]) {
        let fft = self.slots.spectral_fft;
        match stage {
            Stage::Compressor if old => self.nodes.spares.compressor.run(fft, left, right),
            Stage::Compressor => self.nodes.compressor.run(fft, left, right),
            stage => {
                if let Some(module) = self.nodes.module(stage, old) {
                    module.process(left, right);
                }
            }
        }
    }

    fn convolve(&mut self, old: bool, left: &mut [f32], right: &mut [f32]) {
        let second = self.second(Stage::Convolver, old);
        let slots = &mut *self.slots;
        let spare = slots.spare_convolver.as_mut().filter(|_| second);
        match (spare, slots.convolver.as_mut()) {
            (Some((l, r)), Some((_, _, tmp_l, tmp_r))) => run_pair(*l, *r, tmp_l, tmp_r, left, right),
            (None, Some((l, r, tmp_l, tmp_r))) => run_pair(*l, *r, tmp_l, tmp_r, left, right),
            (_, None) => {}
        }
    }

    fn live_process(&mut self, old: bool, left: &mut [f32], right: &mut [f32]) {
        let second = self.second(Stage::Live, old);
        if second && let Some(spare) = self.slots.spare_live.as_deref_mut() {
            spare.process_in_place(left, right);
            return scrub(left, right);
        }
        let Some(node) = self.slots.live.as_deref_mut() else {
            return;
        };
        // Asked twice because the borrow of a twin cannot be given back inside one `match`.
        if second && node.twin().is_some() {
            if let Some(twin) = node.twin() {
                twin.process_in_place(left, right);
            }
        } else {
            node.process_in_place(left, right);
        }
        scrub(left, right);
    }

    fn live_reset(&mut self) {
        let second = self.second(Stage::Live, false);
        if second && let Some(spare) = self.slots.spare_live.as_deref_mut() {
            return spare.reset();
        }
        let Some(node) = self.slots.live.as_deref_mut() else {
            return;
        };
        if second && node.twin().is_some() {
            if let Some(twin) = node.twin() {
                twin.reset();
            }
        } else {
            node.reset();
        }
    }
}

impl<F: FftEngine, L: LiveDspNode + ?Sized> Rack for Block<'_, '_, '_, '_, '_, F, L> {
    fn process(&mut self, node: usize, old: bool, left: &mut [f32], right: &mut [f32]) {
        match stage_of(node) {
            Stage::Convolver => self.convolve(old, left, right),
            Stage::Live => self.live_process(old, left, right),
            stage => self.run_module(stage, old, left, right),
        }
    }

    fn process_outgoing(&mut self, node: usize, left: &mut [f32], right: &mut [f32]) {
        match stage_of(node) {
            Stage::Convolver => {
                if let Some((l, r)) = self.slots.spare_convolver.as_mut() {
                    // The response being removed may have no other pair, nor its scratch, beside it.
                    let (mut tmp_l, mut tmp_r) = ([0.0; CHUNK], [0.0; CHUNK]);
                    run_pair(*l, *r, &mut tmp_l, &mut tmp_r, left, right);
                }
            }
            Stage::Live => {
                if let Some(spare) = self.slots.spare_live.as_deref_mut() {
                    spare.process_in_place(left, right);
                    scrub(left, right);
                }
            }
            // A module taking up a new setting: its spare goes on as it was.
            stage => self.run_module(stage, true, left, right),
        }
    }

    fn pending(&mut self, node: usize) -> Option<usize> {
        let module = self.nodes.module(stage_of(node), false)?;
        module.pending().map(|delay| delay as usize)
    }

    fn adopt(&mut self, node: usize) {
        if let Some(module) = self.nodes.module(stage_of(node), false) {
            module.adopt();
        }
    }

    fn reset(&mut self, node: usize) {
        match stage_of(node) {
            Stage::Convolver => {
                let second = self.second(Stage::Convolver, false);
                match self.slots.spare_convolver.as_mut().filter(|_| second) {
                    Some((l, r)) => {
                        l.reset();
                        r.reset();
                    }
                    None => {
                        if let Some((l, r, ..)) = self.slots.convolver.as_mut() {
                            l.reset();
                            r.reset();
                        }
                    }
                }
            }
            Stage::Live => self.live_reset(),
            stage => {
                if let Some(module) = self.nodes.module(stage, false) {
                    module.reset();
                }
            }
        }
    }

    fn can_fork(&mut self, node: usize) -> bool {
        match stage_of(node) {
            Stage::Convolver => self.slots.spare_convolver.is_some() || self.slots.convolver.is_none(),
            Stage::Live => {
                self.slots.spare_live.is_some()
                    || self.slots.live.as_deref_mut().is_none_or(|node| node.twin().is_some())
            }
            _ => true,
        }
    }

    fn fork(&mut self, node: usize) {
        let stage = stage_of(node);
        let nodes = &mut self.nodes;
        match stage {
            Stage::Saturator => nodes.spares.analog = *nodes.analog,
            Stage::Eq => nodes.spares.eq = *nodes.eq,
            Stage::VirtualBass => nodes.spares.bass = *nodes.bass,
            Stage::Crossfeed => nodes.spares.crossfeed = *nodes.crossfeed,
            Stage::Widener => nodes.spares.widener = *nodes.widener,
            Stage::Reverb => nodes.spares.reverb.copy_from(nodes.reverb),
            Stage::Compressor => nodes.spares.compressor.copy_from(nodes.compressor),
            // The host's processors cannot be copied: the playing one stays behind as it is and
            // the other one starts afresh as the node's.
            Stage::Convolver | Stage::Live => {
                *nodes.flipped ^= 1 << stage as u16;
                self.reset(node);
            }
        }
    }
}
