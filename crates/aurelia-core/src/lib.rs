// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `aurelia-core`: Zero-allocation, lock-free, `#![no_std]`, `#![forbid(unsafe_code)]`
//! real-time audio DSP core for **AureliaDSP**.

#![no_std]
#![forbid(unsafe_code)]

pub mod analog;
pub mod chain;
pub mod compressor;
pub mod convolver;
pub mod crossfeed;
pub mod dither;
pub mod eq;
pub mod limiter;
pub mod live;
pub mod loudness;
mod matched;
pub mod module;
mod oversample;
pub mod reverb;
pub mod simd;
mod smooth;
mod stages;
pub mod vbass;

pub use analog::{AnalogSaturator, StereoWidener};
pub use chain::ChainOrder;
use chain::{Fade, Layout};
pub use compressor::{Compressor3, CompressorBand, SplitDomain, compressor_workspace_len};
pub use convolver::{DEFAULT_HEAD_LEN, HybridNupcConvolver, HybridNupcMemoryReq, build_nupc_plan};
pub use crossfeed::{Bs2bCrossfeed, Bs2bPreset};
pub use dither::{DitherProfile, StereoDither};
pub use eq::{
    BiquadQ31, EqBand, EqMode, FilterFamily, FilterOrder, MAX_EQ_BANDS, ParametricEqBank,
    RbjBiquadStereo, SvfMode, TptSvfStereo,
};
pub use limiter::{MAX_LOOKAHEAD, TruePeakLimiter};
pub use live::{BypassLiveNode, LiveDspNode};
pub use loudness::{Leveler, LoudnessMeter};
pub use module::{DspModule, Param};
pub use reverb::{FDN_CHANNELS, FdnReverb, fdn_workspace_len, hadamard8_in_place, householder_in_place};
pub use stages::{STAGE_COUNT, Stage, StageSet};
pub use vbass::VirtualBass;
pub use simd::{
    DENORMAL_GUARD, cheap_energy_crossfade, db_to_lin, detect_level, f32_to_q31, flush_denormal,
    lin_to_db, q31_add, q31_mul, q31_to_f32,
};

/// `f32` words [`AureliaCore::prepare`] needs at `fs`: the reverb's and the compressor's.
pub fn core_workspace_len(fs: f64) -> usize {
    fdn_workspace_len(fs) + compressor_workspace_len(fs)
}

#[derive(Clone, Copy, Debug)]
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

fn scrub(left: &mut [f32], right: &mut [f32]) {
    for x in left.iter_mut().chain(right) {
        if !x.is_finite() {
            *x = 0.0;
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
    /// Order and switches being run; `None` until the first block, which applies them at once.
    active: Option<Layout>,
    fade: Fade,
    fade_len: usize,
    /// A fade has been asked for with no change of layout.
    dip: bool,
    smoother: smooth::Smoother,
}

impl<'a> AureliaCore<'a> {
    /// `None` if `workspace` is shorter than [`core_workspace_len`] or `fs` is not usable.
    pub fn prepare(fs: f64, workspace: &'a mut [f32]) -> Option<Self> {
        if workspace.len() < core_workspace_len(fs) {
            return None;
        }
        let (reverb_workspace, compressor_workspace) = workspace.split_at_mut(fdn_workspace_len(fs));
        let reverb = FdnReverb::prepare(fs, reverb_workspace)?;
        // Shapers are designed for one rate each; anywhere else they put the noise in the wrong band.
        let dither_profile = if libm::fabs(fs - 44_100.0) < 0.5 {
            DitherProfile::Gesemann441
        } else if libm::fabs(fs - 48_000.0) < 0.5 {
            DitherProfile::Gesemann48
        } else {
            DitherProfile::FlatTpdf
        };
        Some(Self {
            params: CoreParams::default(),
            leveler: Leveler::new(fs),
            analog: AnalogSaturator::new(fs),
            eq: ParametricEqBank::new(),
            bass: VirtualBass::new(fs),
            crossfeed: Bs2bCrossfeed::new(fs, Bs2bPreset::Default),
            widener: StereoWidener::new(fs),
            reverb,
            compressor: Compressor3::prepare(fs, compressor_workspace)?,
            limiter: TruePeakLimiter::new(fs),
            dither: StereoDither::new(24, dither_profile),
            active: None,
            fade: Fade::Steady,
            // 5 ms down and 5 ms up around a change of order or switches.
            fade_len: ((fs * 0.005) as usize).max(1),
            dip: false,
            smoother: smooth::Smoother::new(fs),
        })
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
        self.active = None;
        self.fade = Fade::Steady;
        self.dip = false;
    }

    pub fn process_f32_planar<F, L>(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        mut convolver_lr: Option<StereoConvolverPair<'_, '_, F>>,
        mut live_node: Option<&mut L>,
    ) where
        F: rtconv_simd::fft::FftEngine,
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
            let (l, r) = (&mut l[done..done + len], &mut r[done..done + len]);
            let fresh = self.active.is_none();
            self.leveler.process_in_place(l, r, self.params.leveler_enabled);
            self.run_chain(l, r, &mut convolver_lr, &mut live_node);
            let gain = self.ramp_post_gain(fresh, l, r);
            if self.params.limiter_enabled {
                self.limiter.process_in_place(l, r, gain);
            } else if (gain - 1.0).abs() > 1e-6 {
                let level = detect_level();
                simd::scale_in_place(level, l, gain);
                simd::scale_in_place(level, r, gain);
            }
            if self.params.dither_enabled {
                self.dither.process_in_place(l, r);
            }
            done += len;
        }
    }

    pub fn process_q31_planar<F, L>(
        &mut self,
        left_q31: &mut [i32],
        right_q31: &mut [i32],
        scratch_l: &mut [f32],
        scratch_r: &mut [f32],
        mut convolver_lr: Option<StereoConvolverPair<'_, '_, F>>,
        mut live_node: Option<&mut L>,
    ) where
        F: rtconv_simd::fft::FftEngine,
        L: LiveDspNode + ?Sized,
    {
        let n = left_q31.len().min(right_q31.len());
        let step = scratch_l.len().min(scratch_r.len());
        if n == 0 || step == 0 {
            return;
        }
        for (cl, cr) in left_q31[..n]
            .chunks_mut(step)
            .zip(right_q31[..n].chunks_mut(step))
        {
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
            );
            for i in 0..m {
                cl[i] = f32_to_q31(scratch_l[i]);
                cr[i] = f32_to_q31(scratch_r[i]);
            }
        }
    }
}
