// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `aurelia-core`: Zero-allocation, lock-free, `#![no_std]`, `#![forbid(unsafe_code)]`
//! real-time audio DSP core for **AureliaDSP**.

#![no_std]
#![forbid(unsafe_code)]

mod dsp;
mod error;
mod runtime;
pub mod simd;

// The modules keep the paths they had before the tree was split in two.
pub use dsp::{analog, compressor, convolver, crossfeed, dither, eq, limiter, live, loudness, reverb, vbass};
pub use runtime::{chain, module};

pub use analog::{AnalogSaturator, StereoWidener};
pub use chain::ChainOrder;
pub use compressor::{Compressor3, CompressorBand, Granularity, TransformMode, compressor_workspace_len};
pub use convolver::{ConvolverNode, DEFAULT_HEAD_LEN, HybridNupcConvolver, HybridNupcMemoryReq, build_nupc_plan};
pub use crossfeed::{Bs2bCrossfeed, Bs2bPreset};
pub use dither::{DitherProfile, StereoDither};
pub use eq::{
    BiquadQ31, EqBand, EqMode, FilterFamily, FilterOrder, MAX_EQ_BANDS, ParametricEqBank, RbjBiquadStereo, SvfMode,
    TptSvfStereo,
};
pub use error::AureliaError;
pub use limiter::{MAX_LOOKAHEAD, TruePeakLimiter};
pub use live::{BypassLiveNode, LiveDspNode};
pub use loudness::{Leveler, LoudnessMeter};
pub use module::{DspModule, Param};
pub use reverb::{FDN_CHANNELS, FdnReverb, fdn_workspace_len, hadamard8_in_place, householder_in_place};
use runtime::kernel::Kernel;
pub use runtime::rack::SpareConvolvers;
use runtime::rack::{Block, Nodes, Spares};
pub use runtime::stages::{STAGE_COUNT, Stage, StageSet};
pub use simd::{
    DENORMAL_GUARD, cheap_energy_crossfade, db_to_lin, detect_level, f32_to_q31, flush_denormal, lin_to_db, q31_add,
    q31_mul, q31_to_f32,
};
pub use vbass::VirtualBass;

/// Sample rates the core is designed for.
const RATES: core::ops::RangeInclusive<f64> = 8_000.0..=384_000.0;

/// `fs` if the core can run at it.
pub(crate) fn valid_sample_rate(fs: f64) -> Option<f64> {
    RATES.contains(&fs).then_some(fs)
}

/// A rate to size memory for: never more than a usable rate needs, whatever `fs` is (NaN too).
pub(crate) fn sizing_rate(fs: f64) -> f64 {
    if fs.is_nan() {
        *RATES.start()
    } else {
        fs.clamp(*RATES.start(), *RATES.end())
    }
}

/// What [`AureliaCore::replace`] asks of the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replacement {
    /// The slot is not heard: exchange the processor.
    Now,
    /// Exchange it, keeping the outgoing one, if any, as spare until [`AureliaCore::replacing`] turns `None`.
    Crossfade,
    /// Something else is under way: ask again after this many samples.
    After(usize),
}

/// `f32` words [`AureliaCore::prepare`] needs at `fs`: the reverb's and the compressor's, twice
/// each (the second ones run while the order changes), and the stereo delay lines standing in for
/// stages that are off, for either order.
pub fn core_workspace_len(fs: f64) -> usize {
    let lines = AnalogSaturator::LATENCY_SAMPLES as usize;
    2 * (fdn_workspace_len(fs) + compressor_workspace_len(fs)) + 4 * lines
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreParams {
    /// The movable stages that run.
    pub stages: StageSet,
    /// Automatic leveling of the input, ahead of every stage.
    pub leveler_enabled: bool,
    pub limiter_enabled: bool,
    pub dither_enabled: bool,
    pub post_gain_lin: f32,
    /// Order of the movable stages, input first.
    pub order: ChainOrder,
}

impl Default for CoreParams {
    fn default() -> Self {
        Self {
            stages: StageSet::NONE,
            leveler_enabled: false,
            limiter_enabled: true,
            dither_enabled: false,
            post_gain_lin: 1.0,
            order: ChainOrder::default(),
        }
    }
}

/// Stereo Hybrid Direct+NUPC convolver pair with caller-owned scratch slices.
pub type StereoConvolverPair<'a, 'b, F> = (
    &'a mut HybridNupcConvolver<'b, F>,
    &'a mut HybridNupcConvolver<'b, F>,
    &'a mut [f32],
    &'a mut [f32],
);

/// Type-erased stereo convolver pair with caller-owned scratch slices, accepted by [`HostSlots`].
pub type StereoConvolverSlot<'a> = (
    &'a mut dyn ConvolverNode,
    &'a mut dyn ConvolverNode,
    &'a mut [f32],
    &'a mut [f32],
);

fn scrub(left: &mut [f32], right: &mut [f32]) {
    for x in left.iter_mut().chain(right) {
        if !x.is_finite() {
            *x = 0.0;
        }
    }
}

/// The processors the host lends the core for one block, and the transform for the compressor's
/// spectral modes. Start from [`Self::with_fft`] and fill in what the block has:
///
/// ```
/// # use aurelia_core::{HostSlots, LiveDspNode};
/// # use rtconv_simd::fft::FftEngine;
/// # fn block<F: FftEngine>(fft: &F, live: &mut dyn LiveDspNode) {
/// let slots = HostSlots::<dyn LiveDspNode> { live: Some(live), ..HostSlots::with_fft(fft) };
/// # let _ = slots;
/// # }
/// ```
pub struct HostSlots<'a, L: LiveDspNode + ?Sized = BypassLiveNode> {
    /// The convolver pair, with scratch for it.
    pub convolver: Option<StereoConvolverSlot<'a>>,
    /// A second pair with the same responses lets the convolver be moved in the chain without
    /// dropping out (which pair plays is up to the core, so pass both on every call). During a
    /// [`AureliaCore::replace`], the outgoing pair instead, absent if there was none.
    pub spare_convolver: Option<SpareConvolvers<'a>>,
    pub live: Option<&'a mut L>,
    /// The outgoing node during a replacement. A node that keeps a second instance of itself
    /// ([`LiveDspNode::twin`]) needs no spare to be moved.
    pub spare_live: Option<&'a mut dyn LiveDspNode>,
    /// For the compressor's spectral modes: an engine planned for
    /// [`Compressor3::spectral_fft_sizes`] that needs at most `N` words of scratch.
    pub spectral_fft: &'a dyn rtconv_simd::fft::FftEngine,
}

impl<'a, L: LiveDspNode + ?Sized> HostSlots<'a, L> {
    /// No processor lent, only the transform.
    pub fn with_fft(spectral_fft: &'a dyn rtconv_simd::fft::FftEngine) -> Self {
        Self {
            convolver: None,
            spare_convolver: None,
            live: None,
            spare_live: None,
            spectral_fft,
        }
    }
}

pub struct AureliaCore<'a> {
    pub params: CoreParams,
    pub leveler: Leveler,
    pub analog: AnalogSaturator,
    pub eq: ParametricEqBank,
    pub bass: VirtualBass,
    pub crossfeed: Bs2bCrossfeed,
    pub widener: StereoWidener,
    pub reverb: FdnReverb<'a>,
    pub compressor: Compressor3<'a>,
    pub limiter: TruePeakLimiter,
    pub dither: StereoDither,
    /// Runs the movable stages, see `runtime/kernel.rs`.
    kernel: Kernel<'a, STAGE_COUNT>,
    spare: Spares<'a>,
    /// Host processors whose second instance is the one in use, one bit each.
    flipped: u16,
    smoother: runtime::smooth::Smoother,
}

impl<'a> AureliaCore<'a> {
    /// [`Self::try_prepare`], `None` on error.
    pub fn prepare(fs: f64, workspace: &'a mut [f32]) -> Option<Self> {
        Self::try_prepare(fs, workspace).ok()
    }

    /// Builds the core in `workspace`, all stages off but the limiter ([`CoreParams::default`]).
    ///
    /// # Errors
    /// [`AureliaError::InvalidSampleRate`] for `fs` outside `8_000.0..=384_000.0` (NaN and infinity
    /// included), [`AureliaError::WorkspaceTooSmall`] for a workspace shorter than [`core_workspace_len`].
    pub fn try_prepare(fs: f64, workspace: &'a mut [f32]) -> Result<Self, AureliaError> {
        let fs = error::checked_sample_rate(fs)?;
        let (required, provided) = (core_workspace_len(fs), workspace.len());
        error::check_workspace(required, provided)?;
        let too_small = AureliaError::WorkspaceTooSmall { required, provided };
        let (reverb_workspace, rest) = workspace.split_at_mut(fdn_workspace_len(fs));
        let (spare_reverb_workspace, rest) = rest.split_at_mut(fdn_workspace_len(fs));
        let (compressor_workspace, rest) = rest.split_at_mut(compressor_workspace_len(fs));
        let (spare_compressor_workspace, lines) = rest.split_at_mut(compressor_workspace_len(fs));
        let reverb = FdnReverb::try_prepare(fs, reverb_workspace)?;
        let mut core = Self {
            params: CoreParams::default(),
            leveler: Leveler::new(fs),
            analog: AnalogSaturator::new(fs),
            eq: ParametricEqBank::new(),
            bass: VirtualBass::new(fs),
            crossfeed: Bs2bCrossfeed::new(fs, Bs2bPreset::Default),
            widener: StereoWidener::new(fs),
            reverb,
            compressor: Compressor3::try_prepare(fs, compressor_workspace)?,
            limiter: TruePeakLimiter::new(fs),
            dither: StereoDither::new(24, DitherProfile::for_sample_rate(fs)),
            kernel: Kernel::new([0; STAGE_COUNT], 1, &mut []).ok_or(too_small)?,
            spare: Spares {
                analog: AnalogSaturator::new(fs),
                eq: ParametricEqBank::new(),
                bass: VirtualBass::new(fs),
                crossfeed: Bs2bCrossfeed::new(fs, Bs2bPreset::Default),
                widener: StereoWidener::new(fs),
                reverb: FdnReverb::try_prepare(fs, spare_reverb_workspace)?,
                compressor: Compressor3::try_prepare(fs, spare_compressor_workspace)?,
            },
            flipped: 0,
            smoother: runtime::smooth::Smoother::new(fs),
        };
        let delays = Stage::ALL.map(|stage| core.module(stage).map_or(0, |module| module.latency() as usize));
        // 10 ms for every crossfade of the chain.
        core.kernel = Kernel::new(delays, (fs * 0.010) as usize, lines).ok_or(too_small)?;
        Ok(core)
    }

    /// Samples from input to output as of the last block: the saturator's and the limiter's always,
    /// so that switching and reordering do not move the audio, plus, for each stage switched on,
    /// what it was taken up with: the compressor's frame in the frequency domain, the `warm_up` of
    /// the impulse response or live program passed to [`Self::replace`].
    pub fn latency_samples(&self) -> usize {
        let on = Stage::ALL
            .into_iter()
            .filter(|&stage| self.params.stages.contains(stage));
        let settle: usize = on.map(|stage| self.kernel.settle(stage as usize)).sum();
        self.kernel.latency() + self.limiter.latency_samples() + settle
    }

    /// Forgets the signal history. Controls keep their values, ramps included.
    pub fn reset(&mut self) {
        self.finish_ramps();
        self.leveler.reset();
        for stage in Stage::ALL {
            if let Some(module) = self.module_mut(stage) {
                module.reset();
            }
        }
        self.limiter.reset();
        self.dither.reset();
        self.kernel.reset();
        self.flipped = 0;
    }

    /// Whether the stage is processing audio. Nothing is until the first block.
    pub(crate) fn is_running(&self, stage: Stage) -> bool {
        self.kernel.is_running(stage as usize)
    }

    /// Tells the chain that the processor of a host slot (convolver, live node) is about to be
    /// exchanged, the first one and its removal included, and how many samples the new one needs
    /// before its output means something (`warm_up`: the delay built into a linear-phase response,
    /// else 0). On [`Replacement::Crossfade`], pass the incoming processor as the slot's and the
    /// outgoing one, if there was one, as its spare in the [`HostSlots`] until
    /// [`Self::replacing`] turns `None`: the chain goes from one to the other without a hole.
    pub fn replace(&mut self, stage: Stage, warm_up: usize) -> Replacement {
        if !matches!(stage, Stage::Convolver | Stage::Live) {
            return Replacement::Now;
        }
        match self.kernel.replace(stage as usize, self.params.stages.bits(), warm_up) {
            Ok(false) => Replacement::Now,
            Ok(true) => {
                self.flipped &= !(1 << stage as u16);
                Replacement::Crossfade
            }
            Err(wait) => Replacement::After(wait),
        }
    }

    /// The host slot whose processor is being crossfaded out.
    pub fn replacing(&self) -> Option<Stage> {
        let stage = self.kernel.replacing().map(|node| Stage::ALL[node]);
        stage.filter(|stage| matches!(stage, Stage::Convolver | Stage::Live))
    }

    /// Samples left of the change of order or of processor under way, if any.
    pub fn change_remaining(&self) -> Option<usize> {
        self.kernel.remaining()
    }

    /// Whether the slot is running its spare rather than the processor passed as its own: what a
    /// host has to hand over as outgoing when it exchanges them.
    pub fn uses_spare(&self, stage: Stage) -> bool {
        self.flipped & (1 << stage as u16) != 0
    }

    pub fn process_f32_planar<F, L>(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        convolver_lr: Option<StereoConvolverPair<'_, '_, F>>,
        live_node: Option<&mut L>,
        spectral_fft: &dyn rtconv_simd::fft::FftEngine,
    ) where
        F: rtconv_simd::fft::FftEngine,
        L: LiveDspNode + ?Sized,
    {
        let slots = HostSlots {
            convolver: convolver_lr
                .map(|(a, b, c, d)| (a as &mut dyn ConvolverNode, b as &mut dyn ConvolverNode, c, d)),
            live: live_node,
            ..HostSlots::with_fft(spectral_fft)
        };
        self.process_with_spares(left, right, slots);
    }

    /// [`Self::process_f32_planar`] with everything the host lends for the block, spares included:
    /// see [`HostSlots`].
    pub fn process_with_spares<L>(&mut self, left: &mut [f32], right: &mut [f32], mut slots: HostSlots<'_, L>)
    where
        L: LiveDspNode + ?Sized,
    {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }
        let l = &mut left[..n];
        let r = &mut right[..n];
        // Neither the host nor a live script may push NaN or infinity into the filters or the DAC.
        scrub(l, r);

        let mut done = 0;
        while done < n {
            let len = self.advance_ramps(n - done);
            let (Some(l), Some(r)) = (l.get_mut(done..done + len), r.get_mut(done..done + len)) else {
                return;
            };
            let fresh = self.kernel.is_fresh();
            self.leveler.process_in_place(l, r, self.params.leveler_enabled);
            let order = self.params.order.stages().map(|stage| stage as u8);
            let mut block = Block {
                nodes: Nodes {
                    analog: &mut self.analog,
                    eq: &mut self.eq,
                    bass: &mut self.bass,
                    crossfeed: &mut self.crossfeed,
                    widener: &mut self.widener,
                    reverb: &mut self.reverb,
                    compressor: &mut self.compressor,
                    spares: &mut self.spare,
                    flipped: &mut self.flipped,
                },
                slots: &mut slots,
            };
            self.kernel.process(&mut block, order, self.params.stages.bits(), l, r);
            let gain = self.ramp_post_gain(fresh, l, r);
            // Runs even when off: its delay is part of the latency.
            self.limiter.set_enabled(self.params.limiter_enabled, fresh);
            self.limiter.process_in_place(l, r, gain);
            if self.params.dither_enabled {
                self.dither.process_in_place(l, r);
            }
            done += len;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process_q31_planar<F, L>(
        &mut self,
        left_q31: &mut [i32],
        right_q31: &mut [i32],
        scratch_l: &mut [f32],
        scratch_r: &mut [f32],
        mut convolver_lr: Option<StereoConvolverPair<'_, '_, F>>,
        mut live_node: Option<&mut L>,
        spectral_fft: &dyn rtconv_simd::fft::FftEngine,
    ) where
        F: rtconv_simd::fft::FftEngine,
        L: LiveDspNode + ?Sized,
    {
        let n = left_q31.len().min(right_q31.len());
        let step = scratch_l.len().min(scratch_r.len());
        if n == 0 || step == 0 {
            return;
        }
        for (cl, cr) in left_q31[..n].chunks_mut(step).zip(right_q31[..n].chunks_mut(step)) {
            let m = cl.len();
            for i in 0..m {
                scratch_l[i] = q31_to_f32(cl[i]);
                scratch_r[i] = q31_to_f32(cr[i]);
            }
            let conv = convolver_lr
                .as_mut()
                .map(|(a, b, c, d)| (&mut **a, &mut **b, &mut **c, &mut **d));
            self.process_f32_planar(
                &mut scratch_l[..m],
                &mut scratch_r[..m],
                conv,
                live_node.as_deref_mut(),
                spectral_fft,
            );
            for i in 0..m {
                cl[i] = f32_to_q31(scratch_l[i]);
                cr[i] = f32_to_q31(scratch_r[i]);
            }
        }
    }
}
