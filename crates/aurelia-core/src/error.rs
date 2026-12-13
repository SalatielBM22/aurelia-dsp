// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The one error type of the public API, shared by the core and the host.

use core::fmt;

use crate::Stage;

/// Why a call did not do what was asked. New variants may be added: match with a `_` arm.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum AureliaError {
    /// The sample rate is outside `8_000.0..=384_000.0` (NaN and infinity included).
    InvalidSampleRate { fs: f64 },
    /// The memory lent holds fewer `f32` words than the sample rate needs.
    WorkspaceTooSmall { required: usize, provided: usize },
    /// `index` is not one of the stage's [`Stage::params`].
    UnknownStageParam { stage: Stage, index: usize },
    /// The value for that control is NaN or infinite.
    NonFiniteParam { stage: Stage, index: usize },
    /// The queue to the audio thread is full, which means it is not running: try again later.
    QueueFull,
    /// The other end (the engine) is gone.
    EngineDisconnected,
    /// An order of the chain names a stage twice.
    InvalidChainOrder,
    /// An impulse response that cannot be used: empty, with a NaN or infinite sample, or refused by
    /// the convolver.
    InvalidIr { reason: &'static str },
    /// A WAV file that cannot be read: malformed or truncated, or not PCM 16/24/32-bit or IEEE float
    /// 32-bit with one or two channels.
    InvalidWav { reason: &'static str },
}

impl fmt::Display for AureliaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSampleRate { fs } => write!(f, "sample rate {fs} Hz is outside 8 to 384 kHz"),
            Self::WorkspaceTooSmall { required, provided } => {
                write!(f, "workspace holds {provided} words, {required} needed")
            }
            Self::UnknownStageParam { stage, index } => write!(f, "stage {} has no control {index}", stage.name()),
            Self::NonFiniteParam { stage, index } => {
                write!(f, "non-finite value for control {index} of stage {}", stage.name())
            }
            Self::QueueFull => f.write_str("the queue to the audio thread is full"),
            Self::EngineDisconnected => f.write_str("the engine is gone"),
            Self::InvalidChainOrder => f.write_str("the chain order names a stage twice"),
            Self::InvalidIr { reason } => write!(f, "invalid impulse response: {reason}"),
            Self::InvalidWav { reason } => write!(f, "invalid WAV file: {reason}"),
        }
    }
}

impl core::error::Error for AureliaError {}

/// `fs` if the core can run at it.
pub(crate) fn checked_sample_rate(fs: f64) -> Result<f64, AureliaError> {
    crate::valid_sample_rate(fs).ok_or(AureliaError::InvalidSampleRate { fs })
}

/// Fails unless `provided` words cover `required`.
pub(crate) fn check_workspace(required: usize, provided: usize) -> Result<(), AureliaError> {
    if provided < required {
        return Err(AureliaError::WorkspaceTooSmall { required, provided });
    }
    Ok(())
}
