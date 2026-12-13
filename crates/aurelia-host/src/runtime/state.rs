// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! What the control side asked of the chain, kept to be read back, saved as text and sent again:
//! after the engine is rebuilt at another sample rate, for instance.
//!
//! The text has one `key = value` per line. Controls are saved by `stage.name()` and parameter
//! name, never by position, so a preset survives modules and controls being added; keys it does
//! not know are skipped.

use std::fmt;
use std::str::FromStr;

use aurelia_core::{
    AureliaError, ChainOrder, CoreParams, DitherProfile, EqBand, EqMode, FilterFamily, FilterOrder, ParametricEqBank,
    STAGE_COUNT, Stage, StageSet,
};

use crate::{Command, Controller};

const HEADER: &str = "# AureliaDSP chain v1";

const MODES: [EqMode; 12] = [
    EqMode::Bypass,
    EqMode::Lowpass,
    EqMode::Highpass,
    EqMode::BandpassSkirt,
    EqMode::BandpassPeak,
    EqMode::Notch,
    EqMode::Allpass,
    EqMode::Allpass1,
    EqMode::Peak,
    EqMode::LowShelf,
    EqMode::HighShelf,
    EqMode::TiltShelf,
];
const FAMILIES: [FilterFamily; 4] = [
    FilterFamily::Butterworth,
    FilterFamily::LinkwitzRiley,
    FilterFamily::Bessel,
    FilterFamily::Matched,
];
const ORDERS: [FilterOrder; 6] = [
    FilterOrder::Order2,
    FilterOrder::Order4,
    FilterOrder::Order6,
    FilterOrder::Order8,
    FilterOrder::Order10,
    FilterOrder::Order12,
];
const PROFILES: [DitherProfile; 5] = [
    DitherProfile::FlatTpdf,
    DitherProfile::Lipshitz441,
    DitherProfile::FWeighted441,
    DitherProfile::Gesemann441,
    DitherProfile::Gesemann48,
];

/// The variant of `all` whose name (as `Debug` writes it) is `name`.
fn named<T: Copy + fmt::Debug>(all: &[T], name: &str) -> Option<T> {
    all.iter().copied().find(|v| format!("{v:?}") == name)
}

/// The stages named in a list, skipping names that are not stages.
fn stages_named(text: &str) -> Vec<Stage> {
    text.split_whitespace()
        .filter_map(|name| named(&Stage::ALL, name))
        .collect()
}

fn on_off(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

fn flag(text: &str) -> Option<bool> {
    match text {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    }
}

/// A finite number, as the engine accepts it: anything else leaves the old value.
fn number<T: FromStr + Into<f64> + Copy>(text: &str, old: T) -> T {
    text.parse::<T>()
        .ok()
        .filter(|v| (*v).into().is_finite())
        .unwrap_or(old)
}

/// The whole chain as the control side set it: switches, order, post gain, every control of every
/// stage, EQ bands, leveler, limiter and dither. Keep one beside the [`Controller`], change it as
/// commands are sent, and [`Self::apply_to`] a new engine to restore everything. Its [`Display`]
/// and [`FromStr`] are the preset text.
///
/// [`Display`]: fmt::Display
#[derive(Clone, Debug, PartialEq)]
pub struct ChainState {
    /// Switches, order and post gain.
    pub params: CoreParams,
    /// Designed again at the engine's rate by [`Self::apply_to`].
    pub eq_bands: Vec<EqBand>,
    pub leveler_target_lufs: f32,
    pub leveler_max_boost_db: f32,
    pub limiter_ceiling_db: f32,
    pub limiter_release_ms: f32,
    pub limiter_lookahead_ms: f32,
    pub dither_bits: u32,
    /// `None`: the one the engine picks for its rate, [`DitherProfile::for_sample_rate`].
    pub dither_profile: Option<DitherProfile>,
    /// `values[stage as usize][index]`, in the order of [`Stage::params`].
    values: [Vec<f32>; STAGE_COUNT],
}

impl Default for ChainState {
    /// What a new engine starts with.
    fn default() -> Self {
        Self {
            params: CoreParams::default(),
            eq_bands: Vec::new(),
            leveler_target_lufs: -16.0,
            leveler_max_boost_db: 12.0,
            limiter_ceiling_db: -1.0,
            limiter_release_ms: 50.0,
            limiter_lookahead_ms: 2.5,
            dither_bits: 24,
            dither_profile: None,
            values: Stage::ALL.map(|stage| stage.params().iter().map(|p| p.default).collect()),
        }
    }
}

impl ChainState {
    /// A control of a stage, by its index in [`Stage::params`].
    pub fn value(&self, stage: Stage, index: usize) -> Option<f32> {
        self.values[stage as usize].get(index).copied()
    }

    /// Records a control, clamped to its range as the engine clamps it.
    ///
    /// # Errors
    /// [`AureliaError::UnknownStageParam`] if the stage has no control `index`,
    /// [`AureliaError::NonFiniteParam`] if `value` is NaN or infinite.
    pub fn set_value(&mut self, stage: Stage, index: usize, value: f32) -> Result<(), AureliaError> {
        let param = stage
            .params()
            .get(index)
            .ok_or(AureliaError::UnknownStageParam { stage, index })?;
        if !value.is_finite() {
            return Err(AureliaError::NonFiniteParam { stage, index });
        }
        self.values[stage as usize][index] = value.clamp(param.min, param.max);
        Ok(())
    }

    /// Sends all of it to the engine behind `controller`, the EQ designed at its sample rate.
    ///
    /// # Errors
    /// The first error of [`Controller::try_send`]; what was sent before it stays sent. A new
    /// engine has room for all of it.
    pub fn apply_to(&self, controller: &mut Controller) -> Result<(), AureliaError> {
        let fs = controller.sample_rate();
        let mut bank = Box::new(ParametricEqBank::new());
        bank.configure_bands(fs, &self.eq_bands);
        let controls = Stage::ALL.into_iter().flat_map(|stage| {
            let values = &self.values[stage as usize];
            values
                .iter()
                .enumerate()
                .map(move |(index, &value)| Command::Param { stage, index, value })
        });
        let rest = [
            Command::Eq(bank),
            Command::Leveler {
                target_lufs: self.leveler_target_lufs,
                max_boost_db: self.leveler_max_boost_db,
            },
            Command::Limiter {
                ceiling_db: self.limiter_ceiling_db,
                release_ms: self.limiter_release_ms,
                lookahead_ms: self.limiter_lookahead_ms,
            },
            Command::Dither {
                bits: self.dither_bits,
                profile: self
                    .dither_profile
                    .unwrap_or_else(|| DitherProfile::for_sample_rate(fs)),
            },
            // Last, so that a stage switched on starts with its controls already in place.
            Command::Params(self.params),
        ];
        for command in controls.chain(rest) {
            controller.try_send(command).map_err(|(error, _)| error)?;
        }
        Ok(())
    }

    /// Reads an `order = ...` line: stages it does not know are skipped, missing ones go last.
    fn read_order(text: &str) -> Result<ChainOrder, AureliaError> {
        let mut stages = Vec::with_capacity(STAGE_COUNT);
        for stage in stages_named(text) {
            if stages.contains(&stage) {
                return Err(AureliaError::InvalidChainOrder);
            }
            stages.push(stage);
        }
        let missing: Vec<Stage> = Stage::ALL.into_iter().filter(|s| !stages.contains(s)).collect();
        stages.extend(missing);
        let stages: [Stage; STAGE_COUNT] = stages.try_into().map_err(|_| AureliaError::InvalidChainOrder)?;
        ChainOrder::new(stages).ok_or(AureliaError::InvalidChainOrder)
    }

    /// Reads an `eq = ...` line; fields it does not know or cannot read keep their defaults.
    fn read_band(text: &str) -> EqBand {
        let mut band = EqBand::default();
        for (key, value) in text.split_whitespace().filter_map(|field| field.split_once('=')) {
            match key {
                "enabled" => band.enabled = flag(value).unwrap_or(band.enabled),
                "mode" => band.mode = named(&MODES, value).unwrap_or(band.mode),
                "family" => band.family = named(&FAMILIES, value).unwrap_or(band.family),
                "freq_hz" => band.freq_hz = number(value, band.freq_hz),
                "q" => band.q = number(value, band.q),
                "gain_db" => band.gain_db = number(value, band.gain_db),
                "order" => {
                    let order = value.parse::<usize>().ok();
                    band.order = ORDERS
                        .into_iter()
                        .find(|&o| Some(o as usize) == order)
                        .unwrap_or(band.order);
                }
                _ => {}
            }
        }
        band
    }

    /// A stage control line, `Stage.name = value`; `Ok(false)` if the stage or control is unknown.
    /// Legacy `Compressor.frequency domain` presets are mapped onto `Compressor.transform`.
    fn read_control(&mut self, key: &str, value: &str) -> Result<bool, AureliaError> {
        let Some((stage, name)) = key.split_once('.') else {
            return Ok(false);
        };
        let Some(stage) = named(&Stage::ALL, stage) else {
            return Ok(false);
        };
        if stage == Stage::Compressor
            && name == "frequency domain"
            && let Some(index) = stage.param_index("transform")
        {
            let parsed = value.parse::<f32>().unwrap_or(f32::NAN);
            let mapped = if parsed.is_finite() {
                if parsed >= 0.5 { 2.0 } else { 0.0 }
            } else {
                f32::NAN
            };
            self.set_value(stage, index, mapped)?;
            return Ok(true);
        }
        let Some(index) = stage.param_index(name) else {
            return Ok(false);
        };
        self.set_value(stage, index, value.parse().unwrap_or(f32::NAN))?;
        Ok(true)
    }
}

impl fmt::Display for ChainState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let p = &self.params;
        writeln!(f, "{HEADER}")?;
        let order: Vec<&str> = p.order.stages().iter().map(|s| s.name()).collect();
        writeln!(f, "order = {}", order.join(" "))?;
        let on: Vec<&str> = Stage::ALL
            .iter()
            .filter(|&&s| p.stages.contains(s))
            .map(|s| s.name())
            .collect();
        writeln!(f, "on = {}", on.join(" "))?;
        writeln!(f, "leveler = {}", on_off(p.leveler_enabled))?;
        writeln!(f, "limiter = {}", on_off(p.limiter_enabled))?;
        writeln!(f, "dither = {}", on_off(p.dither_enabled))?;
        writeln!(f, "post_gain_lin = {}", p.post_gain_lin)?;
        writeln!(f, "leveler.target_lufs = {}", self.leveler_target_lufs)?;
        writeln!(f, "leveler.max_boost_db = {}", self.leveler_max_boost_db)?;
        writeln!(f, "limiter.ceiling_db = {}", self.limiter_ceiling_db)?;
        writeln!(f, "limiter.release_ms = {}", self.limiter_release_ms)?;
        writeln!(f, "limiter.lookahead_ms = {}", self.limiter_lookahead_ms)?;
        writeln!(f, "dither.bits = {}", self.dither_bits)?;
        match self.dither_profile {
            Some(profile) => writeln!(f, "dither.profile = {profile:?}")?,
            None => writeln!(f, "dither.profile = auto")?,
        }
        for stage in Stage::ALL {
            for (param, value) in stage.params().iter().zip(&self.values[stage as usize]) {
                writeln!(f, "{}.{} = {value}", stage.name(), param.name)?;
            }
        }
        for b in &self.eq_bands {
            let enabled = on_off(b.enabled);
            let (mode, family, order) = (b.mode, b.family, b.order as usize);
            let (freq, q, gain) = (b.freq_hz, b.q, b.gain_db);
            writeln!(
                f,
                "eq = enabled={enabled} mode={mode:?} family={family:?} freq_hz={freq} q={q} gain_db={gain} order={order}"
            )?;
        }
        Ok(())
    }
}

impl FromStr for ChainState {
    type Err = AureliaError;

    /// Starts from [`ChainState::default`]. Keys, stages, controls and band fields it does not know
    /// are skipped; so is a value it cannot read, as the engine ignores a non-finite one, except
    /// for a stage control.
    ///
    /// # Errors
    /// [`AureliaError::InvalidChainOrder`] if `order` names a stage twice,
    /// [`AureliaError::NonFiniteParam`] if a stage control is not a finite number.
    fn from_str(text: &str) -> Result<Self, AureliaError> {
        let mut state = Self::default();
        let mut p = state.params;
        for line in text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let (key, value) = (key.trim(), value.trim());
            let s = &mut state;
            match key {
                "order" => p.order = Self::read_order(value)?,
                "on" => p.stages = StageSet::of(&stages_named(value)),
                "leveler" => p.leveler_enabled = flag(value).unwrap_or(p.leveler_enabled),
                "limiter" => p.limiter_enabled = flag(value).unwrap_or(p.limiter_enabled),
                "dither" => p.dither_enabled = flag(value).unwrap_or(p.dither_enabled),
                "post_gain_lin" => p.post_gain_lin = number(value, p.post_gain_lin),
                "leveler.target_lufs" => s.leveler_target_lufs = number(value, s.leveler_target_lufs),
                "leveler.max_boost_db" => s.leveler_max_boost_db = number(value, s.leveler_max_boost_db),
                "limiter.ceiling_db" => s.limiter_ceiling_db = number(value, s.limiter_ceiling_db),
                "limiter.release_ms" => s.limiter_release_ms = number(value, s.limiter_release_ms),
                "limiter.lookahead_ms" => s.limiter_lookahead_ms = number(value, s.limiter_lookahead_ms),
                "dither.bits" => s.dither_bits = value.parse().unwrap_or(s.dither_bits),
                "dither.profile" if value == "auto" => s.dither_profile = None,
                "dither.profile" => s.dither_profile = named(&PROFILES, value).or(s.dither_profile),
                "eq" => s.eq_bands.push(Self::read_band(value)),
                _ => {
                    s.read_control(key, value)?;
                }
            }
        }
        state.params = p;
        Ok(state)
    }
}

#[cfg(test)]
mod tests;
