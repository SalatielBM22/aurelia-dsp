// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Safe control-plane session ([`AureliaSession`]) owning [`Controller`], [`ChainState`],
//! and the exclusive slots for [`AudioHalf`] and [`CaptureHalf`].

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use aurelia_core::{AureliaError, ChainOrder, DitherProfile, EqBand, ParametricEqBank, STAGE_COUNT, Stage, db_to_lin};
use aurelia_host::{ChainState, Command, Controller, Engine, StereoIr, design_minimum_phase_fir, parse_graphic_eq};
#[cfg(feature = "faust")]
use aurelia_host::{FaustBackend, FaustLiveNode};

use crate::jitter::{AudioHalf, CaptureHalf, CaptureTelemetry, DEFAULT_BURST_FRAMES, JitterConfig, create_jitter_pair};
use crate::metadata::{FaustControlInfo, describe_faust_controls_json, describe_state_json, eval_eq_magnitude};
use crate::status::{
    BridgeError, BridgeResult, CAPTURE_STATS_LEN, METERS_LEN, STATUS_NON_FINITE_PARAM, STATUS_UNKNOWN_STAGE_PARAM,
};

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

/// Default minimum-phase FIR length synthesized from AutoEq `GraphicEQ` text when `ir_len == 0`.
const DEFAULT_GRAPHIC_EQ_TAPS: usize = 4_096;
/// Maximum allowed minimum-phase FIR taps for `GraphicEQ`.
const MAX_GRAPHIC_EQ_TAPS: usize = 8_192;

/// Control-plane handle owning one `Controller`, its synchronized [`ChainState`], and the
/// lendable [`AudioHalf`] / [`CaptureHalf`] endpoints.
///
/// Must be driven from a single control thread. The lent [`AudioHalf`] and [`CaptureHalf`]
/// run exclusively on their own real-time threads with zero locks and zero heap allocations.
pub struct AureliaSession {
    id: u64,
    controller: Controller,
    state: ChainState,
    eq_bank: ParametricEqBank,
    audio: Option<Box<AudioHalf>>,
    capture: Option<Box<CaptureHalf>>,
    telemetry: Arc<CaptureTelemetry>,
    faust_controls: Vec<FaustControlInfo>,
    last_error: String,
}

impl AureliaSession {
    /// Creates a new session at `sample_rate` Hz using default jitter buffer sizing.
    pub fn try_new(sample_rate: f64) -> BridgeResult<Self> {
        Self::try_new_with_config(JitterConfig::new(sample_rate, DEFAULT_BURST_FRAMES))
    }

    /// Creates a new session with explicit jitter buffer configuration.
    pub fn try_new_with_config(config: JitterConfig) -> BridgeResult<Self> {
        let (engine, controller) = Engine::try_new(config.sample_rate)?;
        let id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
        let (audio, capture, telemetry) = create_jitter_pair(id, engine, config);
        Ok(Self {
            id,
            controller,
            state: ChainState::default(),
            eq_bank: ParametricEqBank::new(),
            audio: Some(Box::new(audio)),
            capture: Some(Box::new(capture)),
            telemetry,
            faust_controls: Vec::new(),
            last_error: String::new(),
        })
    }

    /// Returns the engine sample rate in Hz.
    pub fn sample_rate(&self) -> f64 {
        self.controller.sample_rate()
    }

    /// Returns the last recorded error message (empty if the last operation succeeded).
    pub fn last_error(&self) -> &str {
        &self.last_error
    }

    /// Records an error message and returns its contract status code.
    pub fn record_error(&mut self, err: &BridgeError) -> i32 {
        self.last_error.clear();
        self.last_error.push_str(&err.message);
        err.code
    }

    /// Clears the stored error message.
    pub fn clear_error(&mut self) {
        self.last_error.clear();
    }

    /// Returns whether both lent halves are back inside the session so destruction is safe.
    pub fn can_destroy(&self) -> bool {
        self.audio.is_some() && self.capture.is_some()
    }

    /// Shared atomic capture telemetry handle.
    pub fn telemetry(&self) -> &Arc<CaptureTelemetry> {
        &self.telemetry
    }

    /// Lends the [`AudioHalf`] to the audio thread and resets capture telemetry counters to 0.
    ///
    /// Fails with `STATUS_AUDIO_TAKEN (-104)` if already taken.
    pub fn take_audio(&mut self) -> BridgeResult<Box<AudioHalf>> {
        let mut audio = self
            .audio
            .take()
            .ok_or_else(|| BridgeError::audio_taken("audio half is already taken"))?;
        audio.prepare_for_stream();
        self.clear_error();
        Ok(audio)
    }

    /// Returns a previously lent [`AudioHalf`] after the audio stream has stopped.
    pub fn return_audio(&mut self, audio: Box<AudioHalf>) -> Result<(), (BridgeError, Box<AudioHalf>)> {
        if audio.session_id() != self.id {
            return Err((
                BridgeError::new(
                    crate::status::STATUS_INVALID_HANDLE,
                    "audio half belongs to another session",
                ),
                audio,
            ));
        }
        if self.audio.is_some() {
            return Err((BridgeError::audio_taken("session already owns its audio half"), audio));
        }
        self.audio = Some(audio);
        self.clear_error();
        Ok(())
    }

    /// Lends the [`CaptureHalf`] to the capture thread.
    ///
    /// Fails with `STATUS_AUDIO_TAKEN (-104)` if already taken.
    pub fn take_capture(&mut self) -> BridgeResult<Box<CaptureHalf>> {
        let capture = self
            .capture
            .take()
            .ok_or_else(|| BridgeError::audio_taken("capture half is already taken"))?;
        self.clear_error();
        Ok(capture)
    }

    /// Returns a previously lent [`CaptureHalf`] after the capture thread has joined.
    pub fn return_capture(&mut self, capture: Box<CaptureHalf>) -> Result<(), (BridgeError, Box<CaptureHalf>)> {
        if capture.session_id() != self.id {
            return Err((
                BridgeError::new(
                    crate::status::STATUS_INVALID_HANDLE,
                    "capture half belongs to another session",
                ),
                capture,
            ));
        }
        if self.capture.is_some() {
            return Err((
                BridgeError::audio_taken("session already owns its capture half"),
                capture,
            ));
        }
        self.capture = Some(capture);
        self.clear_error();
        Ok(())
    }

    /// Enables or disables the internal 440 Hz `-18 dBFS` test tone generator.
    pub fn set_test_tone(&self, enabled: bool) {
        self.telemetry.set_test_tone(enabled);
    }

    /// Returns whether the internal test tone is active.
    pub fn is_test_tone_enabled(&self) -> bool {
        self.telemetry.test_tone_enabled()
    }

    /// Toggles one movable stage on or off.
    pub fn set_stage_enabled(&mut self, stage: Stage, enabled: bool) -> BridgeResult {
        let mut params = self.state.params;
        params.stages.set(stage, enabled);
        self.send_command(Command::Params(params))?;
        self.state.params = params;
        Ok(())
    }

    /// Moves the stage at position `from` to position `to` in the chain order.
    pub fn move_stage(&mut self, from: usize, to: usize) -> BridgeResult {
        if from >= STAGE_COUNT || to >= STAGE_COUNT {
            return Err(BridgeError::invalid_arg(format!(
                "stage move indices ({from}, {to}) out of range 0..{STAGE_COUNT}"
            )));
        }
        let mut params = self.state.params;
        params.order = params.order.moved(from, to);
        self.send_command(Command::Params(params))?;
        self.state.params = params;
        Ok(())
    }

    /// Sets an explicit permutation of all stages in the chain.
    pub fn set_chain_order(&mut self, stages: [Stage; STAGE_COUNT]) -> BridgeResult {
        let order = ChainOrder::new(stages).ok_or(AureliaError::InvalidChainOrder)?;
        let mut params = self.state.params;
        params.order = order;
        self.send_command(Command::Params(params))?;
        self.state.params = params;
        Ok(())
    }

    /// Sets one scalar parameter of a stage by index.
    pub fn set_param(&mut self, stage: Stage, index: usize, value: f32) -> BridgeResult {
        self.send_command(Command::Param { stage, index, value })?;
        self.state.set_value(stage, index, value)?;
        Ok(())
    }

    /// Sets post-chain output gain in dB (converted to linear `post_gain_lin`).
    pub fn set_post_gain_db(&mut self, gain_db: f32) -> BridgeResult {
        if !gain_db.is_finite() {
            return Err(BridgeError::new(STATUS_NON_FINITE_PARAM, "post gain dB must be finite"));
        }
        let mut params = self.state.params;
        params.post_gain_lin = db_to_lin(gain_db.clamp(-60.0, 24.0));
        self.send_command(Command::Params(params))?;
        self.state.params = params;
        Ok(())
    }

    /// Configures and sends a full parametric EQ band list, updating the local curve bank.
    pub fn set_eq_bands(&mut self, bands: Vec<EqBand>) -> BridgeResult {
        for (i, b) in bands.iter().enumerate() {
            if !(b.freq_hz.is_finite() && b.q.is_finite() && b.gain_db.is_finite()) {
                return Err(BridgeError::new(
                    STATUS_NON_FINITE_PARAM,
                    format!("EQ band {i} contains a non-finite parameter"),
                ));
            }
        }
        let fs = self.controller.sample_rate();
        let mut bank = ParametricEqBank::new();
        bank.configure_bands(fs, &bands);
        self.send_command(Command::Eq(Box::new(bank)))?;
        self.eq_bank = bank;
        self.state.eq_bands = bands;
        Ok(())
    }

    /// Evaluates the active EQ bank linear magnitude response (`combined_magnitude_at`) at `freqs_hz`.
    pub fn eval_eq_magnitude(&self, freqs_hz: &[f32], out_mag: &mut [f32]) -> BridgeResult {
        if freqs_hz.len() != out_mag.len() {
            return Err(BridgeError::invalid_arg(
                "frequency and output magnitude buffers must have equal length",
            ));
        }
        eval_eq_magnitude(&self.eq_bank, self.controller.sample_rate(), freqs_hz, out_mag);
        Ok(())
    }

    /// Configures the input automatic leveler and its bypass switch.
    pub fn set_leveler(&mut self, enabled: bool, target_lufs: f32, max_boost_db: f32) -> BridgeResult {
        if !(target_lufs.is_finite() && max_boost_db.is_finite()) {
            return Err(BridgeError::new(
                STATUS_NON_FINITE_PARAM,
                "leveler parameters must be finite",
            ));
        }
        self.send_command(Command::Leveler {
            target_lufs,
            max_boost_db,
        })?;
        let mut params = self.state.params;
        params.leveler_enabled = enabled;
        self.send_command(Command::Params(params))?;
        self.state.leveler_target_lufs = target_lufs;
        self.state.leveler_max_boost_db = max_boost_db;
        self.state.params = params;
        Ok(())
    }

    /// Resets the integrated loudness meter.
    pub fn reset_loudness(&mut self) -> BridgeResult {
        self.send_command(Command::ResetLoudness)
    }

    /// Configures the output true-peak limiter and its bypass switch.
    pub fn set_limiter(&mut self, enabled: bool, ceiling_db: f32, release_ms: f32, lookahead_ms: f32) -> BridgeResult {
        if !(ceiling_db.is_finite() && release_ms.is_finite() && lookahead_ms.is_finite()) {
            return Err(BridgeError::new(
                STATUS_NON_FINITE_PARAM,
                "limiter parameters must be finite",
            ));
        }
        self.send_command(Command::Limiter {
            ceiling_db,
            release_ms,
            lookahead_ms,
        })?;
        let mut params = self.state.params;
        params.limiter_enabled = enabled;
        self.send_command(Command::Params(params))?;
        self.state.limiter_ceiling_db = ceiling_db;
        self.state.limiter_release_ms = release_ms;
        self.state.limiter_lookahead_ms = lookahead_ms;
        self.state.params = params;
        Ok(())
    }

    /// Configures output TPDF dither and noise shaping (`profile = None` selects rate-matched auto).
    pub fn set_dither(&mut self, enabled: bool, bits: u32, profile: Option<DitherProfile>) -> BridgeResult {
        let resolved = profile.unwrap_or_else(|| DitherProfile::for_sample_rate(self.controller.sample_rate()));
        self.send_command(Command::Dither {
            bits,
            profile: resolved,
        })?;
        let mut params = self.state.params;
        params.dither_enabled = enabled;
        self.send_command(Command::Params(params))?;
        self.state.dither_bits = bits;
        self.state.dither_profile = profile;
        self.state.params = params;
        Ok(())
    }

    /// Decodes a WAV file, resamples it to the engine rate via [`StereoIr::from_wav_bytes`], and
    /// crossfades it into the convolver stage.
    pub fn load_ir_wav_bytes(&mut self, wav_bytes: &[u8]) -> BridgeResult {
        let ir = StereoIr::from_wav_bytes(wav_bytes, self.controller.sample_rate())?;
        self.send_command(Command::ImpulseResponse(Some(Box::new(ir))))
    }

    /// Parses AutoEq `GraphicEQ` text, synthesizes a minimum-phase FIR, and loads it into the convolver.
    pub fn load_graphic_eq(&mut self, text: &str, ir_len: usize) -> BridgeResult {
        let nodes = parse_graphic_eq(text);
        if nodes.is_empty() {
            return Err(AureliaError::InvalidIr {
                reason: "GraphicEQ text has no valid frequency/gain pairs",
            }
            .into());
        }
        let taps = if ir_len == 0 {
            DEFAULT_GRAPHIC_EQ_TAPS
        } else {
            ir_len.clamp(64, MAX_GRAPHIC_EQ_TAPS)
        };
        let fir = design_minimum_phase_fir(self.controller.sample_rate() as f32, taps, &nodes);
        let ir = StereoIr::new(&fir, &fir).map_err(|_| AureliaError::InvalidIr {
            reason: "the convolver refused the synthesized GraphicEQ response",
        })?;
        self.send_command(Command::ImpulseResponse(Some(Box::new(ir))))
    }

    /// Removes the active impulse response from the convolver stage.
    pub fn clear_ir(&mut self) -> BridgeResult {
        self.send_command(Command::ImpulseResponse(None))
    }

    /// Compiles a Faust program with `FaustBackend::Interp` only and sends it to the live slot.
    ///
    /// Returns `STATUS_FAUST_ERROR (-105)` if compilation fails or the `faust` feature is disabled.
    #[cfg(feature = "faust")]
    pub fn load_faust(&mut self, name: &str, source: &str) -> BridgeResult {
        let node = FaustLiveNode::from_source(name, source, self.controller.sample_rate(), 256, FaustBackend::Interp)
            .map_err(|err| BridgeError::faust(format!("Faust compilation failed: {err:?}")))?;
        let controls: Vec<FaustControlInfo> = node
            .params()
            .filter(|p| p.kind.is_writable())
            .enumerate()
            .map(|(index, p)| FaustControlInfo {
                index,
                path: p.path.clone(),
                label: p.label.clone(),
                min: p.min,
                max: p.max,
                default: p.init,
                step: p.step,
            })
            .collect();
        self.send_command(Command::LiveNode(Some(Box::new(node))))?;
        self.faust_controls = controls;
        Ok(())
    }

    /// Returns `STATUS_FAUST_ERROR (-105)` when built without the `faust` feature.
    #[cfg(not(feature = "faust"))]
    pub fn load_faust(&mut self, _name: &str, _source: &str) -> BridgeResult {
        Err(BridgeError::faust("aurelia-jni was built without the `faust` feature"))
    }

    /// Removes the active Faust live node.
    pub fn clear_faust(&mut self) -> BridgeResult {
        self.send_command(Command::LiveNode(None))?;
        self.faust_controls.clear();
        Ok(())
    }

    /// Updates a live Faust control by index (`Command::LiveParamByIndex`, zero allocation).
    #[cfg(feature = "faust")]
    pub fn set_live_param_by_index(&mut self, index: usize, value: f64) -> BridgeResult {
        if !value.is_finite() {
            return Err(BridgeError::new(
                STATUS_NON_FINITE_PARAM,
                "Faust control value must be finite",
            ));
        }
        if index >= self.faust_controls.len() {
            return Err(BridgeError::new(
                STATUS_UNKNOWN_STAGE_PARAM,
                format!("Faust control index {index} out of range"),
            ));
        }
        self.send_command(Command::LiveParamByIndex { index, value })
    }

    /// Returns `STATUS_FAUST_ERROR (-105)` when built without the `faust` feature.
    #[cfg(not(feature = "faust"))]
    pub fn set_live_param_by_index(&mut self, _index: usize, _value: f64) -> BridgeResult {
        let _ = (STATUS_NON_FINITE_PARAM, STATUS_UNKNOWN_STAGE_PARAM);
        Err(BridgeError::faust("aurelia-jni was built without the `faust` feature"))
    }

    /// Serializes the current [`ChainState`] into portable preset text.
    pub fn export_preset(&self) -> String {
        self.state.to_string()
    }

    /// Parses preset text and applies it to the running engine (redesigning EQ at the engine rate).
    pub fn import_preset(&mut self, text: &str) -> BridgeResult {
        let parsed: ChainState = text.parse()?;
        parsed.apply_to(&mut self.controller)?;
        let mut bank = ParametricEqBank::new();
        bank.configure_bands(self.controller.sample_rate(), &parsed.eq_bands);
        self.eq_bank = bank;
        self.state = parsed;
        self.clear_error();
        Ok(())
    }

    /// Reads the 14 contract meters (`docs/FFI_CONTRACT.md` §2).
    pub fn read_meters(&self) -> [f32; METERS_LEN] {
        let m = self.controller.meters();
        [
            m.limiter_gain_reduction_db,
            m.compressor_gain_db[0],
            m.compressor_gain_db[1],
            m.compressor_gain_db[2],
            m.leveler_gain_db,
            m.momentary_lufs,
            m.short_term_lufs,
            m.integrated_lufs,
            m.peak_db[0],
            m.peak_db[1],
            self.controller.latency_samples() as f32,
            self.controller.sample_rate() as f32,
            0.0,
            0.0,
        ]
    }

    /// Reads the 4 contract capture/jitter counters (`docs/FFI_CONTRACT.md` §4).
    pub fn read_capture_stats(&self) -> [u32; CAPTURE_STATS_LEN] {
        self.telemetry.snapshot()
    }

    /// Serializes current chain switches, order, and control values into JSON.
    pub fn describe_state_json(&self) -> String {
        describe_state_json(&self.state)
    }

    /// Serializes loaded Faust controls into JSON.
    pub fn describe_faust_controls_json(&self) -> String {
        describe_faust_controls_json(&self.faust_controls)
    }

    /// Returns the loaded Faust controls slice.
    pub fn faust_controls(&self) -> &[FaustControlInfo] {
        &self.faust_controls
    }

    fn send_command(&mut self, command: Command) -> BridgeResult {
        self.controller.try_send(command).map_err(|(err, _)| err)?;
        self.clear_error();
        Ok(())
    }
}
