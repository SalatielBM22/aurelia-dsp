// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Moving a bank from one design to another while it plays.
//!
//! The coefficients travel in a straight line. The stable `(a1, a2)` of a biquad form a triangle,
//! which is convex, so every filter on the way between two stable ones is stable too. A band that
//! appears starts as a wire and one that goes ends as one, both with the poles of the band: zeros
//! on top of the poles (`b = a`) pass the signal untouched, and then only the zeros travel, which
//! mixes linearly between the dry signal and the band. (A wire without poles would drag them
//! across the plane through unrelated filters.)
//
// shortcut: sections are matched by position, so removing a band in the middle makes the later
// ones travel to their neighbour's curve; match by band identity if that is ever heard.

use super::{EqMode, MAX_EQ_BANDS, ParametricEqBank, RbjBiquadStereo};

/// No filtering at all, on top of the poles `a1` and `a2`.
const fn wire(a1: f64, a2: f64) -> [f64; 5] {
    [1.0, a1, a2, a1, a2]
}

#[derive(Clone, Copy)]
pub(super) struct Glide {
    target: [(EqMode, [f64; 5]); MAX_EQ_BANDS],
    sections: usize,
    /// Steps left, the last of them waiting to drop what became a wire; 0 at rest.
    left: u32,
}

impl Glide {
    pub(super) const REST: Self = Self {
        target: [(EqMode::Bypass, wire(0.0, 0.0)); MAX_EQ_BANDS],
        sections: 0,
        left: 0,
    };

    pub(super) fn stop(&mut self) {
        self.left = 0;
    }
}

impl RbjBiquadStereo {
    fn coefficients(&self) -> [f64; 5] {
        [self.b0, self.b1, self.b2, self.a1, self.a2]
    }

    fn set_coefficients(&mut self, [b0, b1, b2, a1, a2]: [f64; 5]) {
        (self.b0, self.b1, self.b2, self.a1, self.a2) = (b0, b1, b2, a1, a2);
    }

    /// Nothing left in the state above -120 dBFS.
    fn is_quiet(&self) -> bool {
        [self.s1_l, self.s2_l, self.s1_r, self.s2_r]
            .iter()
            .all(|s| libm::fabs(*s) < 1e-6)
    }
}

impl ParametricEqBank {
    /// Starts towards `design`, arriving after `steps` calls of [`Self::glide_step`].
    pub(crate) fn glide_to(&mut self, design: &Self, steps: u32) {
        let used = self.active_bands.max(design.active_bands);
        for i in 0..used {
            let new = (i < design.active_bands)
                .then(|| &design.bands[i])
                .filter(|band| band.mode != EqMode::Bypass);
            let section = &mut self.bands[i];
            let idle = i >= self.active_bands || section.mode == EqMode::Bypass;
            if idle {
                // Whatever it holds is from some earlier use.
                section.reset();
                section.mode = new.map_or(EqMode::Bypass, |band| band.mode);
                section.set_coefficients(new.map_or(wire(0.0, 0.0), |band| wire(band.a1, band.a2)));
            }
            self.glide.target[i] = match new {
                Some(band) => (band.mode, band.coefficients()),
                None => (EqMode::Bypass, wire(section.a1, section.a2)),
            };
        }
        self.active_bands = used;
        self.glide.sections = design.active_bands;
        self.glide.left = steps.max(1) + 1;
    }

    pub(crate) fn gliding(&self) -> bool {
        self.glide.left > 0
    }

    pub(crate) fn glide_step(&mut self) {
        match self.glide.left {
            0 => {}
            1 => {
                // A wire still rings out what it held, smoothly and on top of the dry signal.
                // Dropping it before that is over would be a step.
                let sections = self.bands[..self.active_bands].iter().zip(&self.glide.target);
                let ringing = sections
                    .filter(|(_, (mode, _))| *mode == EqMode::Bypass)
                    .any(|(section, _)| section.mode != EqMode::Bypass && !section.is_quiet());
                if !ringing {
                    self.finish_glide();
                }
            }
            left => {
                // This share of what remains, each time, is a straight line.
                let share = 1.0 / f64::from(left - 1);
                let sections = self.bands[..self.active_bands].iter_mut();
                for (section, &(_, to)) in sections.zip(&self.glide.target) {
                    let mut now = section.coefficients();
                    for (now, to) in now.iter_mut().zip(to) {
                        *now += (to - *now) * share;
                    }
                    section.set_coefficients(now);
                }
                self.glide.left = left - 1;
            }
        }
    }

    /// Arrives at once.
    pub(crate) fn finish_glide(&mut self) {
        if self.glide.left == 0 {
            return;
        }
        let sections = self.bands[..self.active_bands].iter_mut();
        for (section, &(mode, to)) in sections.zip(&self.glide.target) {
            section.mode = mode;
            section.set_coefficients(to);
        }
        self.active_bands = self.glide.sections;
        self.glide.stop();
    }
}
