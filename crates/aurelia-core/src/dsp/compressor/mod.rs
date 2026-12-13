// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Three-band upward and downward compressor with real time-domain and time-frequency splits.
//!
//! Gain computer, 6 dB $C^1$ soft knee, and log-domain smooth branching ballistics follow
//! Giannoulis, Massberg & Reiss (*Digital Dynamic Range Compressor Design*, JAES 60(6), 2012),
//! using AES17 stereo-linked sidechain levels (a 0 dBFS stereo sine reads 0.0 dBFS) and a
//! configurable detector `time constant` (`0.0..=100.0` ms, default `10.0` ms).
//!
//! Four splitting transforms are selectable via [`TransformMode`] and four base frame sizes via
//! [`Granularity`] (scaled proportionally at 96/192 kHz, capped at 16384):
//! - [`TransformMode::TimeLr4`]: 4th-order Linkwitz-Riley (24 dB/oct) parallel 3-band crossover
//!   with 2nd-order All-Pass (`AP2`) phase alignment on the low band in `f64` (latency `0`).
//! - [`TransformMode::SpectralTightWola`]: canonical tight Gabor frame (sqrt-Hann, 75% overlap
//!   $H = N / 4$, exact NOLA without window division, FI phase convention, latency $N$).
//! - [`TransformMode::SpectralPseudoMr`]: bidirectional frequency-axis sidechain smoothing
//!   calibrated by granularity and `time constant` over clean tight WOLA synthesis (latency $N$).
//! - [`TransformMode::SpectralDualRes`]: parallel dual-resolution WOLA ($N_{\text{long}} = N$
//!   for low/mid + $N_{\text{short}} = N / 4$ for high, aligned by exact $3 N / 4$ delay line
//!   with complementary residual synthesis, latency $N$).

mod ballistics;
mod controls;
mod dual_res;
mod spectral;
mod spectral_simd;
mod time_lr4;

use rtconv_simd::fft::{FftEngine, FftSize};

pub use ballistics::CompressorBand;
pub use controls::{Granularity, TransformMode};

use ballistics::{Ballistics, BandStates, DEFAULT_TIME_CONSTANT_MS, gain_db_to_lin, step_band};
use dual_res::DualRes;
use spectral::{PseudoMrTables, WolaLane};
use time_lr4::TimeLr4Bank;

use crate::AureliaError;
use crate::simd::flush_denormal;

/// Default upper edges of the low and middle bands.
pub(super) const CROSSOVER_HZ: [f32; 2] = [150.0, 4_000.0];
/// Control sub-rate divisor in `TimeLr4`: gain computer runs once per `CONTROL` samples and
/// linearly ramps in between (`8` samples = 0.167 ms at 48 kHz).
const CONTROL: u32 = 8;

/// Worst-case `f32` words [`Compressor3::try_prepare`] needs at `fs` (covering all 4 granularities
/// and `TransformMode::SpectralDualRes` with zero real-time reallocation).
pub fn compressor_workspace_len(fs: f64) -> usize {
    let max_n = spectral::max_frame_len(crate::sizing_rate(fs));
    spectral::lane_workspace_len(max_n) + spectral::pseudo_mr_workspace_len(max_n) + dual_res::workspace_len(max_n)
}

pub struct Compressor3<'a> {
    fs: f64,
    active_mode: TransformMode,
    wanted_mode: TransformMode,
    active_gran: Granularity,
    wanted_gran: Granularity,
    crossover_hz: [f32; 2],
    lr4: TimeLr4Bank,
    long_lane: WolaLane<'a>,
    pseudo_mr: PseudoMrTables<'a>,
    dual_res: DualRes<'a>,
    retune_crossovers: bool,
    retune_pseudo: bool,
    bands: [CompressorBand; 3],
    times_ms: [f32; 2],
    time_constant_ms: f32,
    ballistics_time: Ballistics,
    ballistics_long: Ballistics,
    ballistics_short: Ballistics,
    states: BandStates,
    applied: [f32; 3],
    slope: [f32; 3],
    peak_acc: [f32; 3],
    count: u32,
}

impl<'a> Compressor3<'a> {
    /// [`Self::try_prepare`], returning `None` on error.
    pub fn prepare(fs: f64, workspace: &'a mut [f32]) -> Option<Self> {
        Self::try_prepare(fs, workspace).ok()
    }

    /// Starts in [`TransformMode::TimeLr4`] with [`Granularity::G2048`] and `10.0 ms` detector
    /// time constant.
    ///
    /// # Errors
    /// [`AureliaError::InvalidSampleRate`] for `fs` outside `8_000.0..=384_000.0`,
    /// [`AureliaError::WorkspaceTooSmall`] for a workspace shorter than [`compressor_workspace_len`].
    pub fn try_prepare(fs: f64, mut workspace: &'a mut [f32]) -> Result<Self, AureliaError> {
        let fs = crate::error::checked_sample_rate(fs)?;
        let (required, provided) = (compressor_workspace_len(fs), workspace.len());
        crate::error::check_workspace(required, provided)?;
        workspace.fill(0.0);

        let max_n = spectral::max_frame_len(fs);
        let init_n = spectral::frame_len(fs, Granularity::DEFAULT);
        let mem = &mut workspace;
        let long_lane =
            WolaLane::prepare(fs, max_n, init_n, mem).ok_or(AureliaError::WorkspaceTooSmall { required, provided })?;
        let pseudo_mr =
            PseudoMrTables::prepare(max_n, mem).ok_or(AureliaError::WorkspaceTooSmall { required, provided })?;
        let dual_res =
            DualRes::prepare(fs, max_n, init_n, mem).ok_or(AureliaError::WorkspaceTooSmall { required, provided })?;

        let mut compressor = Self {
            fs,
            active_mode: TransformMode::TimeLr4,
            wanted_mode: TransformMode::TimeLr4,
            active_gran: Granularity::DEFAULT,
            wanted_gran: Granularity::DEFAULT,
            crossover_hz: CROSSOVER_HZ,
            lr4: TimeLr4Bank::new(fs, CROSSOVER_HZ[0], CROSSOVER_HZ[1]),
            long_lane,
            pseudo_mr,
            dual_res,
            retune_crossovers: true,
            retune_pseudo: true,
            bands: [CompressorBand::default(); 3],
            times_ms: [10.0, 150.0],
            time_constant_ms: DEFAULT_TIME_CONSTANT_MS,
            ballistics_time: Ballistics::SILENT,
            ballistics_long: Ballistics::SILENT,
            ballistics_short: Ballistics::SILENT,
            states: BandStates::default(),
            applied: [1.0; 3],
            slope: [0.0; 3],
            peak_acc: [0.0; 3],
            count: 0,
        };
        compressor.set_crossovers(CROSSOVER_HZ[0], CROSSOVER_HZ[1]);
        compressor.update_ballistics();
        Ok(compressor)
    }

    /// Requests a splitting [`TransformMode`]. Adopted immediately on standalone
    /// [`Self::process_in_place_with_fft`] or crossfaded click-free by the chain kernel.
    pub fn set_transform(&mut self, mode: TransformMode) {
        self.wanted_mode = mode;
    }

    /// The [`TransformMode`] requested.
    pub fn transform(&self) -> TransformMode {
        self.wanted_mode
    }

    /// Requests a spectral [`Granularity`]. Adopted via the chain crossfade path with zero
    /// real-time allocations.
    pub fn set_granularity(&mut self, granularity: Granularity) {
        self.wanted_gran = granularity;
    }

    /// The [`Granularity`] requested.
    pub fn granularity(&self) -> Granularity {
        self.wanted_gran
    }

    /// Detector RMS averaging time constant (`0.0..=100.0` ms). Values `<= 0.05 ms` bypass
    /// linear pre-smoothing for instantaneous peak/envelope detection. Non-finite values are
    /// ignored.
    pub fn set_time_constant_ms(&mut self, ms: f32) {
        if ms.is_finite() {
            self.time_constant_ms = ms.clamp(0.0, 100.0);
            self.retune_pseudo = true;
            self.update_ballistics();
        }
    }

    pub fn time_constant_ms(&self) -> f32 {
        self.time_constant_ms
    }

    /// Where the low band ends (`40..=1000` Hz) and where the high band starts (`1000..=16000` Hz).
    /// Non-finite values are ignored. May be changed while audio runs.
    pub fn set_crossovers(&mut self, low_hz: f32, high_hz: f32) {
        if !(low_hz.is_finite() && high_hz.is_finite()) {
            return;
        }
        self.crossover_hz = [low_hz.clamp(40.0, 1_000.0), high_hz.clamp(1_000.0, 16_000.0)];
        self.lr4
            .set_crossovers(self.fs, self.crossover_hz[0], self.crossover_hz[1]);
        self.retune_crossovers = true;
    }

    pub fn crossovers(&self) -> [f32; 2] {
        self.crossover_hz
    }

    /// Band `0` is low, `1` is mid, `2` is high. Out-of-range index or non-finite values ignored.
    pub fn set_band(&mut self, index: usize, band: CompressorBand) {
        let values = [
            band.threshold_db,
            band.ratio,
            band.lift_below_db,
            band.lift_ratio,
            band.makeup_db,
        ];
        if let Some(slot) = self.bands.get_mut(index)
            && values.iter().all(|v| v.is_finite())
        {
            *slot = CompressorBand {
                threshold_db: band.threshold_db.clamp(-60.0, 0.0),
                ratio: band.ratio.clamp(1.0, 20.0),
                lift_below_db: band.lift_below_db.clamp(-70.0, 0.0),
                lift_ratio: band.lift_ratio.clamp(1.0, 10.0),
                makeup_db: band.makeup_db.clamp(-12.0, 12.0),
            };
        }
    }

    /// Attack `0.5..=500` ms, release `5..=5000` ms. Non-finite values are ignored.
    pub fn set_times(&mut self, attack_ms: f32, release_ms: f32) {
        if attack_ms.is_finite() && release_ms.is_finite() {
            self.times_ms = [attack_ms.clamp(0.5, 500.0), release_ms.clamp(5.0, 5000.0)];
            self.update_ballistics();
        }
    }

    fn update_ballistics(&mut self) {
        let fs = self.fs;
        let long_hop = self.long_lane.hop().max(1) as f64;
        let short_hop = self.dual_res.short_hop().max(1) as f64;
        self.ballistics_time = Ballistics::new(fs, fs / f64::from(CONTROL), self.times_ms, self.time_constant_ms);
        self.ballistics_long = Ballistics::new(fs / long_hop, fs / long_hop, self.times_ms, self.time_constant_ms);
        self.ballistics_short = Ballistics::new(fs / short_hop, fs / short_hop, self.times_ms, self.time_constant_ms);
    }

    /// Present gain reduction / lift of band `index` in dB, without makeup, for metering.
    pub fn gain_db(&self, index: usize) -> f32 {
        self.states.gain.get(index).copied().unwrap_or(0.0)
    }

    /// Exact complex transfer functions `(re, im)` of `[low, mid, high]` for `TimeLr4` at `f_hz`.
    pub fn time_lr4_band_responses_at(&self, f_hz: f64) -> [(f64, f64); 3] {
        self.lr4.band_responses_at(self.fs, f_hz)
    }

    /// Latency of the active transform/granularity, in samples.
    pub fn latency_samples(&self) -> usize {
        self.mode_latency(self.active_mode, self.active_gran)
    }

    /// Latency of the requested transform/granularity, in samples.
    pub fn target_latency_samples(&self) -> usize {
        self.mode_latency(self.wanted_mode, self.wanted_gran)
    }

    fn mode_latency(&self, mode: TransformMode, gran: Granularity) -> usize {
        if mode.is_spectral() {
            spectral::frame_len(self.fs, gran)
        } else {
            0
        }
    }

    /// Every [`FftSize`] needed across all 4 granularities and `SpectralDualRes` at `fs`, for the
    /// host to pre-plan off the audio thread.
    pub fn spectral_fft_sizes(fs: f64) -> &'static [FftSize] {
        spectral::fft_sizes(crate::sizing_rate(fs))
    }

    /// Becomes a full copy of `other` (signal state included); both must share sample rate.
    pub(crate) fn copy_from(&mut self, other: &Compressor3<'_>) {
        self.active_mode = other.active_mode;
        self.wanted_mode = other.wanted_mode;
        self.active_gran = other.active_gran;
        self.wanted_gran = other.wanted_gran;
        self.crossover_hz = other.crossover_hz;
        self.lr4 = other.lr4;
        self.long_lane.copy_from(&other.long_lane);
        self.pseudo_mr.copy_from(&other.pseudo_mr);
        self.dual_res.copy_from(&other.dual_res);
        self.retune_crossovers = other.retune_crossovers;
        self.retune_pseudo = other.retune_pseudo;
        self.bands = other.bands;
        self.times_ms = other.times_ms;
        self.time_constant_ms = other.time_constant_ms;
        self.ballistics_time = other.ballistics_time;
        self.ballistics_long = other.ballistics_long;
        self.ballistics_short = other.ballistics_short;
        self.states = other.states;
        self.applied = other.applied;
        self.slope = other.slope;
        self.peak_acc = other.peak_acc;
        self.count = other.count;
    }

    pub fn reset(&mut self) {
        self.lr4.reset();
        self.long_lane.reset();
        self.dual_res.reset();
        self.states = BandStates::default();
        self.applied = [1.0; 3];
        self.slope = [0.0; 3];
        self.peak_acc = [0.0; 3];
        self.count = 0;
    }

    /// Processes a stereo block using `fft` for any spectral mode (planned for
    /// [`Self::spectral_fft_sizes`]). Adopts any pending transform or granularity change immediately.
    pub fn process_in_place_with_fft(&mut self, fft: &dyn FftEngine, left: &mut [f32], right: &mut [f32]) {
        self.take_up();
        self.run(fft, left, right);
    }

    /// Processes in the currently active `(mode, granularity)`, leaving any pending switch for the
    /// chain kernel to crossfade.
    pub(crate) fn run(&mut self, fft: &dyn FftEngine, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let (left, right) = (&mut left[..n], &mut right[..n]);
        match self.active_mode {
            TransformMode::TimeLr4 => self.process_time(left, right),
            TransformMode::SpectralTightWola => self.process_spectral_single(fft, false, left, right),
            TransformMode::SpectralPseudoMr => self.process_spectral_single(fft, true, left, right),
            TransformMode::SpectralDualRes => self.process_dual_res(fft, left, right),
        }
    }

    fn take_up(&mut self) {
        if self.wanted_mode == self.active_mode && self.wanted_gran == self.active_gran {
            return;
        }
        let gran_changed = self.wanted_gran != self.active_gran;
        let mode_changed = self.wanted_mode != self.active_mode;
        self.active_mode = self.wanted_mode;
        self.active_gran = self.wanted_gran;

        if gran_changed {
            let n = spectral::frame_len(self.fs, self.active_gran);
            self.long_lane.reconfigure(n);
            self.dual_res.reconfigure(n);
            self.retune_crossovers = true;
            self.retune_pseudo = true;
            self.update_ballistics();
        }
        if mode_changed {
            match self.active_mode {
                TransformMode::TimeLr4 => {
                    self.lr4.reset();
                    self.count = 0;
                    self.peak_acc = [0.0; 3];
                    self.slope = [0.0; 3];
                    self.applied = core::array::from_fn(|b| gain_db_to_lin(&self.bands[b], self.states.gain[b]));
                }
                TransformMode::SpectralTightWola | TransformMode::SpectralPseudoMr => {
                    if !gran_changed {
                        self.long_lane.reset();
                    }
                }
                TransformMode::SpectralDualRes => {
                    if !gran_changed {
                        self.long_lane.reset();
                        self.dual_res.reset();
                    }
                }
            }
        }
    }

    fn ensure_spectral_tables(&mut self, need_pseudo: bool) {
        if self.retune_crossovers {
            self.long_lane.set_crossovers(self.crossover_hz);
            self.dual_res.set_crossovers(self.crossover_hz);
            self.retune_crossovers = false;
        }
        if need_pseudo && self.retune_pseudo {
            self.pseudo_mr.design(
                self.long_lane.fs(),
                self.long_lane.n(),
                self.long_lane.hop(),
                self.time_constant_ms,
            );
            self.retune_pseudo = false;
        }
    }

    fn process_spectral_single(&mut self, fft: &dyn FftEngine, pseudo_mr: bool, left: &mut [f32], right: &mut [f32]) {
        let how = self.ballistics_long;
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            if !self.long_lane.exchange(l, r) {
                continue;
            }
            self.ensure_spectral_tables(pseudo_mr);
            self.long_lane.analyze(fft);
            let measured = if pseudo_mr {
                self.long_lane.measure_pseudo_mr_bands(&mut self.pseudo_mr)
            } else {
                self.long_lane.measure_tight_bands()
            };
            let gains = core::array::from_fn(|b| {
                step_band(
                    &self.bands[b],
                    measured[b],
                    &mut self.states.power[b],
                    &mut self.states.gain[b],
                    how,
                )
            });
            self.long_lane.synthesize_bands(fft, gains);
        }
    }

    fn process_dual_res(&mut self, fft: &dyn FftEngine, left: &mut [f32], right: &mut [f32]) {
        self.ensure_spectral_tables(false);
        self.dual_res.process_block(
            &mut self.long_lane,
            fft,
            &self.bands,
            self.ballistics_long,
            self.ballistics_short,
            &mut self.states,
            left,
            right,
        );
    }

    fn process_time(&mut self, left: &mut [f32], right: &mut [f32]) {
        let how = self.ballistics_time;
        let BandStates { power, gain } = &mut self.states;
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let bands = self.lr4.split_sample(flush_denormal(*l), flush_denormal(*r));
            if how.instant {
                for (acc, &[bl, br]) in self.peak_acc.iter_mut().zip(&bands) {
                    let p = 0.5 * (bl * bl + br * br);
                    if p > *acc {
                        *acc = p;
                    }
                }
            } else {
                for (p, &[bl, br]) in power.iter_mut().zip(&bands) {
                    *p = flush_denormal(*p + how.detector * (bl * bl + br * br - *p));
                }
            }

            self.count += 1;
            if self.count >= CONTROL {
                self.count = 0;
                for b in 0..3 {
                    let meas = if how.instant {
                        let v = self.peak_acc[b];
                        self.peak_acc[b] = 0.0;
                        power[b] = flush_denormal(v);
                        v
                    } else {
                        power[b]
                    };
                    let level_db = 10.0 * libm::log10f(meas + 1e-20);
                    let target = self.bands[b].static_gain_db(level_db);
                    let coef = if target < gain[b] { how.attack } else { how.release };
                    gain[b] = flush_denormal(gain[b] + coef * (target - gain[b]));
                    let next = gain_db_to_lin(&self.bands[b], gain[b]);
                    self.slope[b] = (next - self.applied[b]) * (1.0 / CONTROL as f32);
                }
            }

            let (mut out_l, mut out_r) = (0.0f32, 0.0f32);
            for (b, &[bl, br]) in bands.iter().enumerate() {
                self.applied[b] += self.slope[b];
                out_l += bl * self.applied[b];
                out_r += br * self.applied[b];
            }
            *l = out_l;
            *r = out_r;
        }
    }
}
