// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! What a DSP stage has to provide to be part of the chain. `docs/ADDING_A_MODULE.md` walks
//! through a new one.

/// One scalar control of a module. A user interface can be built from these alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Param {
    pub name: &'static str,
    /// `"dB"`, `"Hz"`, `"ms"`, `"s"`, `":1"` or empty.
    pub unit: &'static str,
    pub min: f32,
    pub max: f32,
    pub default: f32,
    /// A change is ramped by the core; `false` for values that take effect at once.
    pub smooth: bool,
    /// A change alters what the module does so much (its delay, say) that the core fades the
    /// output out, applies it, resets the module and fades back in.
    pub restart: bool,
}

impl Param {
    /// A continuous control.
    pub const fn new(name: &'static str, unit: &'static str, min: f32, max: f32, default: f32) -> Self {
        Self { name, unit, min, max, default, smooth: true, restart: false }
    }

    /// A control that is not ramped: a choice among `0..=max`, or a time constant.
    pub const fn stepped(name: &'static str, unit: &'static str, min: f32, max: f32, default: f32) -> Self {
        Self { name, unit, min, max, default, smooth: false, restart: false }
    }

    /// A choice among `0..=max` that restarts the module, behind a fade.
    pub const fn restart(name: &'static str, unit: &'static str, min: f32, max: f32, default: f32) -> Self {
        Self { name, unit, min, max, default, smooth: false, restart: true }
    }
}

/// A stage of the chain. Everything here runs on the audio thread: no heap, no locks.
pub trait DspModule {
    /// Processes planar stereo in place; both slices have the same length, any length.
    fn process(&mut self, left: &mut [f32], right: &mut [f32]);

    /// Forgets the signal history. Controls keep their values.
    fn reset(&mut self);

    /// The scalar controls, in the order [`Self::get`] and [`Self::set`] index them.
    fn params(&self) -> &'static [Param] {
        &[]
    }

    /// Present value of a control.
    fn get(&self, _index: usize) -> f32 {
        0.0
    }

    /// Sets a control to a finite value inside the range its [`Param`] gives.
    fn set(&mut self, _index: usize, _value: f32) {}

    /// Delay the module adds, in samples.
    fn latency(&self) -> f32 {
        0.0
    }
}
