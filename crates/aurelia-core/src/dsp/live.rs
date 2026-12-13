// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Real-time `LiveDspNode` trait for plugging external live-compiled DSP engines
//! (such as `grame-cncm/faust-rs` Cranelift/Interpreter or `rseel` EEL2/JSFX) into
//! `aurelia-core` without breaking `#![no_std]` or zero-allocation guarantees.

/// Stereo real-time DSP node executed inside the audio callback.
///
/// Implementations MUST NOT allocate, lock mutexes, or perform I/O inside `process_in_place`.
pub trait LiveDspNode {
    /// Updates the node for a new sample rate (called off the audio thread or during reset).
    fn set_sample_rate(&mut self, fs: f64);

    /// Resets internal delay lines and filter states.
    fn reset(&mut self);

    /// Processes planar stereo audio in-place (`left.len() == right.len()`).
    fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]);

    /// Sets a named control from the audio thread, between blocks; `false` if there is none.
    fn set_control(&mut self, _name: &str, _value: f64) -> bool {
        false
    }

    /// Sets the control the node lists at `index` (its own numbering, such as the writable
    /// sliders of a Faust program in order); `false` if there is none. Unlike [`Self::set_control`],
    /// no name has to travel to the audio thread.
    fn set_control_by_index(&mut self, _index: usize, _value: f64) -> bool {
        false
    }

    /// A second instance of the same program, if the node keeps one: with it the chain moves the
    /// node without dropping it out; without, it steps aside for a moment. Controls set on the
    /// node must reach both.
    fn twin(&mut self) -> Option<&mut dyn LiveDspNode> {
        None
    }
}

/// No-op pass-through node used when no Faust/Liveprog script is attached.
#[derive(Clone, Copy, Default)]
pub struct BypassLiveNode;

impl LiveDspNode for BypassLiveNode {
    #[inline]
    fn set_sample_rate(&mut self, _fs: f64) {}
    #[inline]
    fn reset(&mut self) {}
    #[inline]
    fn process_in_place(&mut self, _left: &mut [f32], _right: &mut [f32]) {}
}
