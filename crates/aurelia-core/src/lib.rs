// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `aurelia-core`: Zero-allocation, lock-free, `#![no_std]`, `#![forbid(unsafe_code)]`
//! real-time audio DSP core for **AureliaDSP**.
//!
//! ## Core Real-Time Guarantees
//! - `#![no_std]` and **no `alloc` crate**: zero heap allocations or deallocations anywhere.
//! - `#![forbid(unsafe_code)]`: 100% safe Rust.
//! - Zero mutexes, zero syscalls, zero blocking paths on the audio thread.
//! - Dual numeric support: `f32` with `DENORMAL_GUARD = 2^-63` and saturating `i32` (Q1.31).
//! - Best-of-breed open-source DSP primitives with full SPDX provenance (see `THIRD_PARTY.md`).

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
    BiquadQ31, FilterOrder, MAX_EQ_BANDS, ParametricEqBank, ProQBand, SvfMode, TptSvfStereo,
};
pub use limiter::{MAX_LOOKAHEAD, TruePeakLimiter};
pub use live::{BypassLiveNode, LiveDspNode};
pub use reverb::{FDN_CHANNELS, FdnReverb, fdn_workspace_len, hadamard8_in_place, householder_in_place};
pub use simd::{
    DENORMAL_GUARD, cheap_energy_crossfade, db_to_lin, detect_level, f32_to_q31, flush_denormal,
    lin_to_db, q31_add, q31_mul, q31_to_f32,
};

/// Real-time effect enable flags and gain controls (Copy, suitable for atomic triple-buffer swap).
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

/// Complete zero-allocation stereo AureliaDSP chain operating inside caller-owned buffers.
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
    /// Initializes `AureliaCore` using caller-supplied `reverb_workspace` (`>= fdn_workspace_len(fs)`).
    pub fn prepare(fs: f64, reverb_workspace: &'a mut [f32]) -> Option<Self> {
        let reverb = FdnReverb::prepare(fs, reverb_workspace)?;
        let dither_profile = if libm::fabs(fs - 44_100.0) < 0.5 {
            DitherProfile::Gesemann441
        } else {
            DitherProfile::Gesemann48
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

    /// Processes planar stereo `f32` audio in-place with an optional `LiveDspNode` (e.g. Faust)
    /// and optional stereo `HybridNupcConvolver` pair. Zero heap allocations, zero locks.
    pub fn process_f32_planar<F, L>(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        mut convolver_lr: Option<(
            &mut HybridNupcConvolver<'_, F>,
            &mut HybridNupcConvolver<'_, F>,
            &mut [f32],
            &mut [f32],
        )>,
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

        if self.params.analog_enabled {
            self.analog.process_in_place(l, r);
        }
        if self.params.eq_enabled {
            self.eq.process_in_place(l, r);
        }
        if self.params.convolver_enabled
            && let Some((conv_l, conv_r, tmp_l, tmp_r)) = convolver_lr.as_mut()
            && tmp_l.len() >= n
            && tmp_r.len() >= n
        {
            let _ = conv_l.process_block(l, &mut tmp_l[..n]);
            let _ = conv_r.process_block(r, &mut tmp_r[..n]);
            l.copy_from_slice(&tmp_l[..n]);
            r.copy_from_slice(&tmp_r[..n]);
        }
        if self.params.live_enabled
            && let Some(node) = live_node.as_mut()
        {
            node.process_in_place(l, r);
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

    /// Processes planar stereo Q1.31 `i32` audio in-place using caller-provided `f32` scratch slices.
    pub fn process_q31_planar<F, L>(
        &mut self,
        left_q31: &mut [i32],
        right_q31: &mut [i32],
        scratch_l: &mut [f32],
        scratch_r: &mut [f32],
        convolver_lr: Option<(
            &mut HybridNupcConvolver<'_, F>,
            &mut HybridNupcConvolver<'_, F>,
            &mut [f32],
            &mut [f32],
        )>,
        live_node: Option<&mut L>,
    ) where
        F: rtconv_simd::FftBackend,
        L: LiveDspNode,
    {
        let n = left_q31
            .len()
            .min(right_q31.len())
            .min(scratch_l.len())
            .min(scratch_r.len());
        if n == 0 {
            return;
        }
        for i in 0..n {
            scratch_l[i] = q31_to_f32(left_q31[i]);
            scratch_r[i] = q31_to_f32(right_q31[i]);
        }
        self.process_f32_planar(&mut scratch_l[..n], &mut scratch_r[..n], convolver_lr, live_node);
        for i in 0..n {
            left_q31[i] = f32_to_q31(scratch_l[i]);
            right_q31[i] = f32_to_q31(scratch_r[i]);
        }
    }
}
