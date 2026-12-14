// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! What the [`Kernel`](crate::runtime::kernel::Kernel)'s node numbers stand for: the core's own
//! modules and the processors the host lends for a block. This is the only place where the kernel
//! meets the DSP.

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

/// The core's modules, borrowed apart from the kernel.
pub(crate) struct Nodes<'c, 'a> {
    pub(crate) analog: &'c mut AnalogSaturator,
    pub(crate) eq: &'c mut ParametricEqBank,
    pub(crate) bass: &'c mut VirtualBass,
    pub(crate) crossfeed: &'c mut Bs2bCrossfeed,
    pub(crate) widener: &'c mut StereoWidener,
    pub(crate) reverb: &'c mut FdnReverb<'a>,
    pub(crate) compressor: &'c mut Compressor3<'a>,
}

impl Nodes<'_, '_> {
    /// The module of a stage; `None` for the host's slots.
    fn module(&mut self, stage: Stage) -> Option<&mut dyn DspModule> {
        Some(match stage {
            Stage::Saturator => &mut *self.analog,
            Stage::Eq => &mut *self.eq,
            Stage::VirtualBass => &mut *self.bass,
            Stage::Crossfeed => &mut *self.crossfeed,
            Stage::Widener => &mut *self.widener,
            Stage::Reverb => &mut *self.reverb,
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
pub(crate) struct Block<'x, 'c, 'a, 'h, L: LiveDspNode + ?Sized> {
    pub(crate) nodes: Nodes<'c, 'a>,
    pub(crate) slots: &'x mut HostSlots<'h, L>,
}

impl<L: LiveDspNode + ?Sized> Rack for Block<'_, '_, '_, '_, L> {
    fn process(&mut self, node: usize, left: &mut [f32], right: &mut [f32]) {
        match stage_of(node) {
            Stage::Convolver => {
                if let Some((l, r, tmp_l, tmp_r)) = self.slots.convolver.as_mut() {
                    run_pair(*l, *r, tmp_l, tmp_r, left, right);
                }
            }
            Stage::Live => {
                if let Some(live) = self.slots.live.as_deref_mut() {
                    live.process_in_place(left, right);
                    scrub(left, right);
                }
            }
            Stage::Compressor => {
                self.nodes.compressor.run(self.slots.spectral_fft, left, right);
            }
            stage => {
                if let Some(module) = self.nodes.module(stage) {
                    module.process(left, right);
                }
            }
        }
    }

    fn pending(&mut self, node: usize) -> Option<usize> {
        let module = self.nodes.module(stage_of(node))?;
        module.pending().map(|delay| delay as usize)
    }

    fn adopt(&mut self, node: usize) {
        if let Some(module) = self.nodes.module(stage_of(node)) {
            module.adopt();
        }
    }

    fn reset(&mut self, node: usize) {
        match stage_of(node) {
            Stage::Convolver => {
                if let Some((l, r, ..)) = self.slots.convolver.as_mut() {
                    l.reset();
                    r.reset();
                }
            }
            Stage::Live => {
                if let Some(live) = self.slots.live.as_deref_mut() {
                    live.reset();
                }
            }
            stage => {
                if let Some(module) = self.nodes.module(stage) {
                    module.reset();
                }
            }
        }
    }

    fn reset_signal(&mut self, node: usize) {
        match stage_of(node) {
            Stage::Compressor => self.nodes.compressor.reset_signal(),
            _ => self.reset(node),
        }
    }

    fn may_emit_dc(&self, node: usize) -> bool {
        matches!(stage_of(node), Stage::Live) && self.slots.live.is_some()
    }
}
