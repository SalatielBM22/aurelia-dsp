// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Status codes and error mapping aligned 1:1 with `docs/FFI_CONTRACT.md`.

use aurelia_core::AureliaError;

/// Success.
pub const STATUS_OK: i32 = 0;
/// `AureliaError::InvalidSampleRate`: sample rate outside 8–384 kHz, NaN, or infinite.
pub const STATUS_INVALID_SAMPLE_RATE: i32 = -1;
/// `AureliaError::WorkspaceTooSmall`: caller-provided workspace is too small.
pub const STATUS_WORKSPACE_TOO_SMALL: i32 = -2;
/// `AureliaError::UnknownStageParam`: stage has no scalar control at that index.
pub const STATUS_UNKNOWN_STAGE_PARAM: i32 = -3;
/// `AureliaError::NonFiniteParam`: control value is NaN or infinite.
pub const STATUS_NON_FINITE_PARAM: i32 = -4;
/// `AureliaError::QueueFull`: command ring to the audio thread is full.
pub const STATUS_QUEUE_FULL: i32 = -5;
/// `AureliaError::EngineDisconnected`: audio engine half has been dropped.
pub const STATUS_ENGINE_DISCONNECTED: i32 = -6;
/// `AureliaError::InvalidChainOrder`: chain order names a stage twice.
pub const STATUS_INVALID_CHAIN_ORDER: i32 = -7;
/// `AureliaError::InvalidIr`: impulse response is empty, non-finite, or refused.
pub const STATUS_INVALID_IR: i32 = -8;
/// `AureliaError::InvalidWav`: WAV bytes malformed, truncated, or unsupported.
pub const STATUS_INVALID_WAV: i32 = -9;

/// Unknown future `AureliaError` variant not yet mapped by this bridge.
pub const STATUS_UNKNOWN_ERROR: i32 = -100;
/// Null or stale opaque handle passed across the FFI/JNI boundary.
pub const STATUS_INVALID_HANDLE: i32 = -101;
/// Rust panic caught at the FFI/JNI boundary; the handle must be destroyed.
pub const STATUS_PANIC: i32 = -102;
/// Invalid boundary argument (null pointer/array, length mismatch, bad UTF-8, unknown stage).
pub const STATUS_INVALID_ARGUMENT: i32 = -103;
/// Audio or capture half is currently taken; return it before taking again or destroying.
pub const STATUS_AUDIO_TAKEN: i32 = -104;
/// Faust compilation/runtime error, or crate built without the `faust` feature.
pub const STATUS_FAUST_ERROR: i32 = -105;

/// Number of `f32` values written by `aurelia_meters`.
pub const METERS_LEN: usize = 14;
/// Number of `u32` values written by `aurelia_capture_stats`.
pub const CAPTURE_STATS_LEN: usize = 4;

/// Structured error returned by the safe session layer before conversion to an `i32` status code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BridgeError {
    /// Contract status code from `docs/FFI_CONTRACT.md` §1.
    pub code: i32,
    /// Human-readable diagnostic stored as the session's last error.
    pub message: String,
}

impl BridgeError {
    /// Creates a bridge error with an explicit status code and diagnostic message.
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// Creates a `STATUS_INVALID_ARGUMENT (-103)` error.
    pub fn invalid_arg(message: impl Into<String>) -> Self {
        Self::new(STATUS_INVALID_ARGUMENT, message)
    }

    /// Creates a `STATUS_AUDIO_TAKEN (-104)` error.
    pub fn audio_taken(message: impl Into<String>) -> Self {
        Self::new(STATUS_AUDIO_TAKEN, message)
    }

    /// Creates a `STATUS_FAUST_ERROR (-105)` error.
    pub fn faust(message: impl Into<String>) -> Self {
        Self::new(STATUS_FAUST_ERROR, message)
    }
}

impl From<AureliaError> for BridgeError {
    fn from(err: AureliaError) -> Self {
        Self {
            code: status_from_error(&err),
            message: err.to_string(),
        }
    }
}

/// Maps an [`AureliaError`] variant onto its fixed contract status code.
pub fn status_from_error(err: &AureliaError) -> i32 {
    match err {
        AureliaError::InvalidSampleRate { .. } => STATUS_INVALID_SAMPLE_RATE,
        AureliaError::WorkspaceTooSmall { .. } => STATUS_WORKSPACE_TOO_SMALL,
        AureliaError::UnknownStageParam { .. } => STATUS_UNKNOWN_STAGE_PARAM,
        AureliaError::NonFiniteParam { .. } => STATUS_NON_FINITE_PARAM,
        AureliaError::QueueFull => STATUS_QUEUE_FULL,
        AureliaError::EngineDisconnected => STATUS_ENGINE_DISCONNECTED,
        AureliaError::InvalidChainOrder => STATUS_INVALID_CHAIN_ORDER,
        AureliaError::InvalidIr { .. } => STATUS_INVALID_IR,
        AureliaError::InvalidWav { .. } => STATUS_INVALID_WAV,
        _ => STATUS_UNKNOWN_ERROR,
    }
}

/// Result alias for safe session operations.
pub type BridgeResult<T = ()> = Result<T, BridgeError>;
