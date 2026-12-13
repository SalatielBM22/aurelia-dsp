// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! What the control thread sends, and what comes back to be freed.

use aurelia_core::{CoreParams, DitherProfile, LiveDspNode, ParametricEqBank, Stage};

use super::StereoIr;

/// One change for the audio thread, applied before its next block. Values are checked by the stage
/// that receives them, as by its setter: out of range is clamped, non-finite is ignored.
#[non_exhaustive]
pub enum Command {
    /// Switches, post gain and stage order.
    Params(CoreParams),
    /// A bank designed with [`ParametricEqBank::configure_bands`] at the engine's sample rate.
    Eq(Box<ParametricEqBank>),
    /// A control of a stage's module: `index` into [`Stage::params`].
    Param {
        stage: Stage,
        index: usize,
        value: f32,
    },
    Leveler {
        target_lufs: f32,
        max_boost_db: f32,
    },
    /// Starts the loudness measurement over (a new track).
    ResetLoudness,
    /// Ceiling, release and lookahead can all be dragged without emptying the delay line: the
    /// limiter's delay is fixed by the sample rate, and the lookahead only sets how fast the gain
    /// comes down.
    Limiter {
        ceiling_db: f32,
        release_ms: f32,
        lookahead_ms: f32,
    },
    Dither {
        bits: u32,
        profile: DitherProfile,
    },
    /// Replaces (or removes) the convolver's response, crossfading from the old one to the new.
    ImpulseResponse(Option<Box<StereoIr>>),
    /// Replaces (or removes) the live node, the same way.
    LiveNode(Option<Box<dyn LiveDspNode + Send>>),
    /// A control of the live node, such as a Faust slider, by name. Sending it allocates the name.
    LiveParam {
        name: Box<str>,
        value: f64,
    },
    /// A control of the live node by its index, see [`LiveDspNode::set_control_by_index`]: for
    /// sliders being dragged, it allocates nowhere.
    LiveParamByIndex {
        index: usize,
        value: f64,
    },
}

/// What the engine is done with. Held only to be freed by the control thread.
#[allow(dead_code)]
pub(super) enum Retired {
    Eq(Box<ParametricEqBank>),
    Ir(Box<StereoIr>),
    Live(Box<dyn LiveDspNode + Send>),
    Name(Box<str>),
}
