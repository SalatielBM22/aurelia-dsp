// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Parameter changes without clicks or zipper noise.
//!
//! A change to a running module is walked there in straight steps of [`TICK`] samples over 20 ms.
//! The steps are counted in samples processed, so the output does not depend on the block size.
//! The post gain moves every sample.

use crate::{AureliaCore, ParametricEqBank, STAGE_COUNT, Stage};

/// Samples between two steps of a ramp.
const TICK: usize = 16;
const RAMP_SECONDS: f64 = 0.02;

/// Controls in the whole chain: the most that can be moving at once.
const CONTROLS: usize = {
    let (mut stage, mut count) = (0, 0);
    while stage < STAGE_COUNT {
        count += Stage::ALL[stage].params().len();
        stage += 1;
    }
    count
};

#[derive(Clone, Copy)]
struct Ramp {
    stage: Stage,
    index: usize,
    from: f32,
    to: f32,
    tick: u32,
    /// Not a ramp: a restart waiting for the output to be silent.
    waiting: bool,
}

pub(crate) struct Smoother {
    ramps: [Ramp; CONTROLS],
    len: usize,
    /// Samples into the present tick.
    phase: usize,
    /// Ticks and samples a ramp takes.
    ticks: u32,
    samples: u32,
    pub(crate) gain: GainRamp,
}

impl Smoother {
    pub(crate) fn new(fs: f64) -> Self {
        let samples = ((fs * RAMP_SECONDS) as u32).max(1);
        let idle = Ramp { stage: Stage::ALL[0], index: 0, from: 0.0, to: 0.0, tick: 0, waiting: false };
        Self {
            ramps: [idle; CONTROLS],
            len: 0,
            phase: 0,
            ticks: samples.div_ceil(TICK as u32),
            samples,
            gain: GainRamp::at(1.0),
        }
    }

    fn position(&self, stage: Stage, index: usize) -> Option<usize> {
        self.ramps[..self.len].iter().position(|r| r.stage == stage && r.index == index)
    }

    /// Adds `ramp`, or replaces the one of the same control.
    fn put(&mut self, ramp: Ramp) {
        match self.position(ramp.stage, ramp.index) {
            Some(at) => self.ramps[at] = ramp,
            None => {
                self.ramps[self.len] = ramp;
                self.len += 1;
            }
        }
    }

    fn cancel(&mut self, stage: Stage, index: usize) {
        if let Some(at) = self.position(stage, index) {
            self.remove(at);
        }
    }

    fn remove(&mut self, at: usize) {
        self.len -= 1;
        self.ramps[at] = self.ramps[self.len];
    }
}

#[derive(Clone, Copy)]
pub(crate) struct GainRamp {
    now: f32,
    target: f32,
    step: f32,
    left: u32,
}

impl GainRamp {
    const fn at(gain: f32) -> Self {
        Self { now: gain, target: gain, step: 0.0, left: 0 }
    }
}

impl AureliaCore<'_> {
    /// Sets a scalar control of a stage's module, see [`Stage::params`]. Out of range is clamped;
    /// `false` if there is no such control or the value is not finite.
    ///
    /// While the stage runs, a control marked `smooth` travels there over 20 ms of audio and one
    /// marked `restart` waits for the fade to reach silence; otherwise it takes the value at once.
    /// Until it arrives, do not set the same control through the module's own methods: it would be
    /// overwritten.
    pub fn set_param(&mut self, stage: Stage, index: usize, value: f32) -> bool {
        let Some(&param) = stage.params().get(index) else {
            return false;
        };
        if !value.is_finite() {
            return false;
        }
        let value = value.clamp(param.min, param.max);
        // A choice has no in-between values.
        let value = if param.restart { libm::roundf(value) } else { value };
        let running = self.is_running(stage);
        let queued = self.smoother.position(stage, index).is_some();
        let Some(module) = self.module_mut(stage) else {
            return true;
        };
        if running && (param.smooth || param.restart) {
            let from = module.get(index);
            // Nothing to restart for the value it already has.
            if param.restart && !queued && from == value {
                return true;
            }
            self.smoother.put(Ramp { stage, index, from, to: value, tick: 0, waiting: param.restart });
            if param.restart {
                self.dip(stage);
            }
        } else {
            module.set(index, value);
            if param.restart {
                module.reset();
            }
            self.smoother.cancel(stage, index);
        }
        true
    }

    /// Applies what was waiting for silence.
    pub(crate) fn apply_restarts(&mut self) {
        let mut at = 0;
        while at < self.smoother.len {
            let Ramp { stage, index, to, waiting, .. } = self.smoother.ramps[at];
            if !waiting {
                at += 1;
                continue;
            }
            if let Some(module) = self.module_mut(stage) {
                module.set(index, to);
                module.reset();
            }
            self.smoother.remove(at);
        }
    }

    /// Plays a bank designed elsewhere with [`ParametricEqBank::configure_bands`]. While the
    /// equalizer runs, its coefficients glide there over 20 ms.
    pub fn set_eq(&mut self, design: &ParametricEqBank) {
        if self.is_running(Stage::Eq) {
            self.eq.glide_to(design, self.smoother.ticks);
        } else {
            self.eq.copy_coefficients_from(design);
        }
    }

    /// Takes every ramp to its end.
    pub(crate) fn finish_ramps(&mut self) {
        for at in 0..self.smoother.len {
            let Ramp { stage, index, to, .. } = self.smoother.ramps[at];
            if let Some(module) = self.module_mut(stage) {
                module.set(index, to);
            }
        }
        self.smoother.len = 0;
        self.smoother.phase = 0;
        self.eq.finish_glide();
    }

    /// Moves the ramps on and returns how many of the next `rest` samples to run before moving
    /// them again.
    pub(crate) fn advance_ramps(&mut self, rest: usize) -> usize {
        let moving = self.smoother.len > 0 || self.eq.gliding();
        if moving && self.smoother.phase == 0 {
            self.tick();
        }
        let len = if moving { rest.min(TICK - self.smoother.phase) } else { rest };
        self.smoother.phase = (self.smoother.phase + len % TICK) % TICK;
        len
    }

    fn tick(&mut self) {
        let ticks = self.smoother.ticks;
        let mut at = 0;
        while at < self.smoother.len {
            if self.smoother.ramps[at].waiting {
                at += 1;
                continue;
            }
            self.smoother.ramps[at].tick += 1;
            let Ramp { stage, index, from, to, tick, .. } = self.smoother.ramps[at];
            let arrived = tick >= ticks;
            let value = if arrived { to } else { from + (to - from) * (tick as f32 / ticks as f32) };
            if let Some(module) = self.module_mut(stage) {
                module.set(index, value);
            }
            if arrived {
                self.smoother.remove(at);
            } else {
                at += 1;
            }
        }
        self.eq.glide_step();
    }

    /// Moves the post gain towards `params.post_gain_lin`, applying it to the block while it
    /// moves. Returns the gain still to be applied.
    pub(crate) fn ramp_post_gain(&mut self, fresh: bool, left: &mut [f32], right: &mut [f32]) -> f32 {
        let samples = self.smoother.samples;
        let asked = self.params.post_gain_lin;
        let gain = &mut self.smoother.gain;
        let target = if asked.is_finite() { asked } else { gain.target };
        if fresh {
            *gain = GainRamp::at(target);
        } else if target != gain.target {
            gain.target = target;
            gain.left = samples;
            gain.step = (target - gain.now) / samples as f32;
        }
        if gain.left == 0 {
            return gain.target;
        }
        for (a, b) in left.iter_mut().zip(right) {
            gain.left = gain.left.saturating_sub(1);
            // Counted back from the target, so that it lands on it exactly.
            gain.now = gain.target - gain.step * gain.left as f32;
            *a *= gain.now;
            *b *= gain.now;
        }
        1.0
    }
}
