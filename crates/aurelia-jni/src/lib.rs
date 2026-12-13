// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `aurelia-jni`: C ABI and Android JNI bridge for **AureliaDSP** aligned 1:1 with
//! `docs/FFI_CONTRACT.md`.
//!
//! All session state, status code mapping, JSON metadata, and wait-free SPSC jitter buffering
//! live in 100% safe Rust modules. `unsafe` is strictly confined to [`ffi`].

#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

pub mod codes;
pub mod ffi;
pub mod jitter;
pub mod metadata;
pub mod session;
pub mod status;

pub use codes::{
    dither_profile_from_code, eq_mode_from_code, filter_family_from_code, filter_order_from_code, stage_from_index,
    stage_from_name,
};
pub use jitter::{
    AudioHalf, CaptureHalf, CaptureTelemetry, DEFAULT_BURST_FRAMES, DEFAULT_MAX_BLOCK_FRAMES, DEFAULT_RING_FRAMES,
    JitterConfig, saturating_inc_relaxed,
};
pub use metadata::{
    FaustControlInfo, describe_faust_controls_json, describe_stages_json, describe_state_json, eval_eq_magnitude,
};
pub use session::AureliaSession;
pub use status::{
    BridgeError, BridgeResult, CAPTURE_STATS_LEN, METERS_LEN, STATUS_AUDIO_TAKEN, STATUS_ENGINE_DISCONNECTED,
    STATUS_FAUST_ERROR, STATUS_INVALID_ARGUMENT, STATUS_INVALID_CHAIN_ORDER, STATUS_INVALID_HANDLE, STATUS_INVALID_IR,
    STATUS_INVALID_SAMPLE_RATE, STATUS_INVALID_WAV, STATUS_NON_FINITE_PARAM, STATUS_OK, STATUS_PANIC,
    STATUS_QUEUE_FULL, STATUS_UNKNOWN_ERROR, STATUS_UNKNOWN_STAGE_PARAM, STATUS_WORKSPACE_TOO_SMALL, status_from_error,
};
