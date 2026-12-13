// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Log-domain feed-forward dynamics after Giannoulis, Massberg & Reiss (JAES 60(6), 2012):
//! - Stereo-linked sidechain normalized to AES17 dBFS (0 dBFS stereo sine reads 0.0 dB).
//! - Configurable detector `time constant` (`0.0..=100.0` ms, default `10.0` ms):
//!   - `<= 0.05 ms`: instantaneous peak/envelope detection with no linear pre-smoothing,
//!     preserving fast 0.5 ms attacks without strangulation.
//!   - `> 0.05 ms`: exponential RMS power averaging with time constant `time_constant_ms`.
//! - $C^1$ quadratic 6 dB soft knee + upward lift faded in over 10 dB above `-75 dB`.
//! - Smooth branching attack/release smoother in dB **after** the gain computer.

use crate::simd::flush_denormal;

/// Soft-knee width in dB ($C^1$ quadratic transition around threshold and lift threshold).
pub(super) const KNEE_DB: f32 = 6.0;
/// Below this level upward lift fades to zero over a 10 dB window so noise is not boosted.
pub(super) const FLOOR_DB: f32 = -75.0;
/// Threshold below which linear RMS pre-smoothing is bypassed for instantaneous peak detection.
pub(super) const INSTANT_TIME_CONSTANT_MS: f32 = 0.05;
/// Default detector RMS time constant in milliseconds.
pub(super) const DEFAULT_TIME_CONSTANT_MS: f32 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressorBand {
    /// Above this level the band is turned down (`-60..=0` dB).
    pub threshold_db: f32,
    /// Downward ratio, `1` (off) to `20`.
    pub ratio: f32,
    /// Below this level the band is turned up (`-70..=0` dB).
    pub lift_below_db: f32,
    /// Upward ratio, `1` (off) to `10`.
    pub lift_ratio: f32,
    /// `-12..=12` dB.
    pub makeup_db: f32,
}

impl Default for CompressorBand {
    fn default() -> Self {
        Self {
            threshold_db: -24.0,
            ratio: 2.5,
            lift_below_db: -45.0,
            lift_ratio: 1.5,
            makeup_db: 0.0,
        }
    }
}

impl CompressorBand {
    /// Gain in dB the static curve asks for at a steady `level_db` (AES17 dBFS), before makeup:
    /// what the band settles to, and what a user interface draws. A 6 dB soft knee rounds both
    /// thresholds; the upward part fades in over the 10 dB above `-75 dB`.
    #[inline]
    pub fn static_gain_db(&self, level_db: f32) -> f32 {
        let past = |over: f32| {
            if over <= -0.5 * KNEE_DB {
                0.0
            } else if over >= 0.5 * KNEE_DB {
                over
            } else {
                let x = over + 0.5 * KNEE_DB;
                x * x / (2.0 * KNEE_DB)
            }
        };
        let down = (1.0 / self.ratio - 1.0) * past(level_db - self.threshold_db);
        let fade_in = ((level_db - FLOOR_DB) * 0.1).clamp(0.0, 1.0);
        let up = (1.0 - 1.0 / self.lift_ratio) * past(self.lift_below_db - level_db) * fade_in;
        down + up
    }
}

/// Coefficient of a one-pole smoother with time constant `ms` at update rate `rate` Hz.
#[inline]
pub(super) fn smoother_coeff(rate: f64, ms: f64) -> f32 {
    if ms <= 0.0 || rate <= 0.0 {
        return 1.0;
    }
    (1.0 - libm::exp(-1000.0 / (ms * rate))) as f32
}

/// Detector and smooth-branching gain ballistics for one update rate.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ballistics {
    /// One-pole power smoother coefficient (`1.0` when `instant == true`).
    pub(super) detector: f32,
    /// `true` when `time_constant_ms <= 0.05` (instantaneous peak/envelope detection).
    pub(super) instant: bool,
    /// Smooth branching attack coefficient in dB (`1 - exp(-1000 / (attack_ms * gain_rate))`).
    pub(super) attack: f32,
    /// Smooth branching release coefficient in dB (`1 - exp(-1000 / (release_ms * gain_rate))`).
    pub(super) release: f32,
}

impl Ballistics {
    pub(super) const SILENT: Self = Self {
        detector: 1.0,
        instant: true,
        attack: 1.0,
        release: 1.0,
    };

    pub(super) fn new(
        level_rate: f64,
        gain_rate: f64,
        [attack_ms, release_ms]: [f32; 2],
        time_constant_ms: f32,
    ) -> Self {
        let instant = time_constant_ms <= INSTANT_TIME_CONSTANT_MS;
        let detector = if instant {
            1.0
        } else {
            smoother_coeff(level_rate, f64::from(time_constant_ms))
        };
        Self {
            detector,
            instant,
            attack: smoother_coeff(gain_rate, f64::from(attack_ms)),
            release: smoother_coeff(gain_rate, f64::from(release_ms)),
        }
    }
}

/// Converts a band's gain in dB plus makeup into a linear amplitude multiplier.
#[inline]
pub(super) fn gain_db_to_lin(band: &CompressorBand, gain_db: f32) -> f32 {
    libm::expf((gain_db + band.makeup_db) * (core::f32::consts::LN_10 / 20.0))
}

/// Updates power detector state (`power`) and applies smooth branching ballistics in dB after
/// the gain computer, returning the linear band gain (makeup included).
#[inline]
pub(super) fn step_band(
    band: &CompressorBand,
    meas_power: f32,
    power: &mut f32,
    gain: &mut f32,
    how: Ballistics,
) -> f32 {
    *power = if how.instant {
        flush_denormal(meas_power)
    } else {
        flush_denormal(*power + how.detector * (meas_power - *power))
    };
    let level_db = 10.0 * libm::log10f(*power + 1e-20);
    let target = band.static_gain_db(level_db);
    let coef = if target < *gain { how.attack } else { how.release };
    *gain = flush_denormal(*gain + coef * (target - *gain));
    gain_db_to_lin(band, *gain)
}

/// Detector power and log-domain gain state for all three bands.
#[derive(Clone, Copy, Default)]
pub(super) struct BandStates {
    pub(super) power: [f32; 3],
    /// Present gain reduction / lift in dB, without makeup.
    pub(super) gain: [f32; 3],
}
