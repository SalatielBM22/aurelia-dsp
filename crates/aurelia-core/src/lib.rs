// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `aurelia-core`: Zero-allocation, lock-free, `#![no_std]`, `#![forbid(unsafe_code)]`
//! real-time audio DSP core for **AureliaDSP**.

#![no_std]
#![forbid(unsafe_code)]

pub mod analog;
pub mod convolver;
pub mod crossfeed;
pub mod dither;
pub mod eq;
pub mod limiter;
pub mod live;
pub mod reverb;
pub mod simd;

pub use analog::{AnalogSaturator, StereoWidener};
pub use convolver::{DEFAULT_HEAD_LEN, HybridNupcConvolver, HybridNupcMemoryReq, build_nupc_plan};
pub use crossfeed::{Bs2bCrossfeed, Bs2bPreset};
pub use dither::{DitherProfile, StereoDither};
pub use eq::{
    BiquadQ31, EqBand, EqMode, FilterFamily, FilterOrder, MAX_EQ_BANDS, ParametricEqBank,
    RbjBiquadStereo, SvfMode, TptSvfStereo,
};
pub use limiter::{MAX_LOOKAHEAD, TruePeakLimiter};
pub use live::{BypassLiveNode, LiveDspNode};
pub use reverb::{FDN_CHANNELS, FdnReverb, fdn_workspace_len, hadamard8_in_place, householder_in_place};
pub use simd::{
    DENORMAL_GUARD, cheap_energy_crossfade, db_to_lin, detect_level, f32_to_q31, flush_denormal,
    lin_to_db, q31_add, q31_mul, q31_to_f32,
};

#[derive(Clone, Copy, Debug)]
pub struct CoreParams {
    pub analog_enabled: bool,
    pub eq_enabled: bool,
    pub convolver_enabled: bool,
    pub live_enabled: bool,
    pub crossfeed_enabled: bool,
    pub widener_enabled: bool,
    pub reverb_enabled: bool,
    pub limiter_enabled: bool,
    pub dither_enabled: bool,
    pub post_gain_lin: f32,
}

impl Default for CoreParams {
    fn default() -> Self {
        Self {
            analog_enabled: false,
            eq_enabled: false,
            convolver_enabled: false,
            live_enabled: false,
            crossfeed_enabled: false,
            widener_enabled: false,
            reverb_enabled: false,
            limiter_enabled: true,
            dither_enabled: false,
            post_gain_lin: 1.0,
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
    pub analog: AnalogSaturator,
    pub eq: ParametricEqBank,
    pub crossfeed: Bs2bCrossfeed,
    pub widener: StereoWidener,
    pub reverb: FdnReverb<'a>,
    pub limiter: TruePeakLimiter,
    pub dither: StereoDither,
}

impl<'a> AureliaCore<'a> {
    pub fn prepare(fs: f64, reverb_workspace: &'a mut [f32]) -> Option<Self> {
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
            analog: AnalogSaturator::new(fs),
            eq: ParametricEqBank::new(),
            crossfeed: Bs2bCrossfeed::new(fs, Bs2bPreset::Default),
            widener: StereoWidener::new(fs),
            reverb,
            limiter: TruePeakLimiter::new(fs),
            dither: StereoDither::new(24, dither_profile),
        })
    }

    pub fn reset(&mut self) {
        self.analog.reset();
        self.eq.reset();
        self.crossfeed.reset();
        self.widener.reset();
        self.reverb.reset();
        self.limiter.reset();
        self.dither.reset();
    }

    pub fn process_f32_planar<F, L>(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        mut convolver_lr: Option<StereoConvolverPair<'_, '_, F>>,
        mut live_node: Option<&mut L>,
    ) where
        F: rtconv_simd::FftBackend,
        L: LiveDspNode,
    {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }
        let l = &mut left[..n];
        let r = &mut right[..n];
        // Neither the host nor a live script may push NaN or infinity into the filters or the DAC.
        scrub(l, r);

        if self.params.analog_enabled {
            self.analog.process_in_place(l, r);
        }
        if self.params.eq_enabled {
            self.eq.process_in_place(l, r);
        }
        if self.params.convolver_enabled
            && let Some((conv_l, conv_r, tmp_l, tmp_r)) = convolver_lr.as_mut()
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
        if self.params.live_enabled
            && let Some(node) = live_node.as_mut()
        {
            node.process_in_place(l, r);
            scrub(l, r);
        }
        if self.params.crossfeed_enabled {
            self.crossfeed.process_in_place(l, r);
        }
        if self.params.widener_enabled {
            self.widener.process_in_place(l, r);
        }
        if self.params.reverb_enabled {
            self.reverb.process_in_place(l, r);
        }
        if self.params.limiter_enabled {
            self.limiter.process_in_place(l, r, self.params.post_gain_lin);
        } else if (self.params.post_gain_lin - 1.0).abs() > 1e-6 {
            let level = detect_level();
            simd::scale_in_place(level, l, self.params.post_gain_lin);
            simd::scale_in_place(level, r, self.params.post_gain_lin);
        }
        if self.params.dither_enabled {
            self.dither.process_in_place(l, r);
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
        F: rtconv_simd::FftBackend,
        L: LiveDspNode,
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
