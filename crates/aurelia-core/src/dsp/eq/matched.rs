// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Bell and shelf biquads that follow their analog curve up to Nyquist.
//!
//! Method of M. Vicanek, *Matched Second Order Digital Filters* (2016): the analog poles are
//! mapped by impulse invariance and the numerator is fitted to the analog magnitude. The bell is
//! fitted at DC and, value and slope, at its centre; the shelves at DC, near the corner and at
//! Nyquist. The analog prototypes are those of the Audio EQ Cookbook, so at low frequencies the
//! result equals the RBJ filter.

use core::f64::consts::PI;

use crate::eq::EqMode;

/// `[b0, b1, b2, a1, a2]` for a bell or shelf at `w0` radians per sample (`0 < w0 < pi`), or
/// `None` for the other modes.
pub(crate) fn design(mode: EqMode, w0: f64, q: f64, gain_db: f64) -> Option<[f64; 5]> {
    // Of the boost and the cut, design the one whose poles lie lower (at or below `w0`) and
    // invert it for the other: the numerator below is minimum phase.
    let magnitude = libm::fabs(gain_db).min(60.0);
    let designed_db = if mode == EqMode::HighShelf {
        -magnitude
    } else {
        magnitude
    };
    let a = libm::pow(10.0, designed_db / 40.0);
    let sa = libm::sqrt(a);
    // |c2 s^2 + c1 s + c0|^2 at s = j w / w0
    let quad = move |w: f64, c2: f64, c1: f64, c0: f64| {
        let x = w / w0;
        let re = c0 - c2 * x * x;
        let im = c1 * x;
        re * re + im * im
    };
    let (pole_w, damping) = match mode {
        EqMode::Peak => (w0, 1.0 / (2.0 * a * q)),
        EqMode::LowShelf => (w0 / sa, 1.0 / (2.0 * q)),
        EqMode::HighShelf => (w0 * sa, 1.0 / (2.0 * q)),
        _ => return None,
    };
    let analog = |w: f64| match mode {
        EqMode::Peak => quad(w, 1.0, a / q, 1.0) / quad(w, 1.0, 1.0 / (a * q), 1.0),
        EqMode::LowShelf => a * a * quad(w, 1.0, sa / q, a) / quad(w, a, sa / q, 1.0),
        _ => a * a * quad(w, a, sa / q, 1.0) / quad(w, 1.0, sa / q, a),
    };

    let decay = libm::exp(-damping * pole_w);
    let a1 = -2.0
        * decay
        * if damping <= 1.0 {
            libm::cos(libm::sqrt(1.0 - damping * damping) * pole_w)
        } else {
            libm::cosh(libm::sqrt(damping * damping - 1.0) * pole_w)
        };
    let a2 = decay * decay;

    // |H|^2 = (B0 phi0 + B1 phi1 + B2 phi2) / (A0 phi0 + A1 phi1 + A2 phi2), phi1 = sin^2(w/2).
    let big_a0 = (1.0 + a1 + a2) * (1.0 + a1 + a2);
    let big_a1 = (1.0 - a1 + a2) * (1.0 - a1 + a2);
    let big_a2 = -4.0 * a2;
    let phi = |w: f64| {
        let s = libm::sin(0.5 * w);
        (1.0 - s * s, s * s)
    };
    let denominator = |w: f64| {
        let (p0, p1) = phi(w);
        big_a0 * p0 + big_a1 * p1 + big_a2 * 4.0 * p0 * p1
    };
    let big_b0 = analog(0.0) * big_a0;
    let (big_b1, big_b2) = if mode == EqMode::Peak {
        let (p0, p1) = phi(w0);
        let power = analog(w0);
        let r1 = denominator(w0) * power;
        let r2 = (big_a1 - big_a0 + 4.0 * (p0 - p1) * big_a2) * power;
        let b2 = (r1 - r2 * p1 - big_b0) / (4.0 * p1 * p1);
        (r2 + big_b0 + 4.0 * (p1 - p0) * b2, b2)
    } else {
        let wm = w0.min(0.7 * PI);
        let (p0, p1) = phi(wm);
        let b1 = analog(PI) * big_a1;
        (
            b1,
            (analog(wm) * denominator(wm) - big_b0 * p0 - b1 * p1) / (4.0 * p0 * p1),
        )
    };

    let (root0, root1) = (libm::sqrt(big_b0.max(0.0)), libm::sqrt(big_b1.max(0.0)));
    let w = 0.5 * (root0 + root1);
    let b0 = 0.5 * (w + libm::sqrt((w * w + big_b2).max(0.0)));
    let b1 = 0.5 * (root0 - root1);
    let b2 = -big_b2 / (4.0 * b0);

    Some(if designed_db == gain_db.clamp(-60.0, 60.0) {
        [b0, b1, b2, a1, a2]
    } else {
        [1.0 / b0, a1 / b0, a2 / b0, b1 / b0, b2 / b0]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stable(a1: f64, a2: f64) -> bool {
        libm::fabs(a2) < 1.0 && libm::fabs(a1) < 1.0 + a2
    }

    #[test]
    fn every_parameter_combination_gives_a_stable_filter_with_finite_coefficients() {
        for mode in [EqMode::Peak, EqMode::LowShelf, EqMode::HighShelf] {
            for hz in [10.0, 20.0, 100.0, 1_000.0, 12_000.0, 20_000.0, 23_520.0] {
                for fs in [48_000.0, 192_000.0] {
                    for q in [0.1, 0.707, 2.0, 24.0] {
                        for gain in [-60.0, -30.0, -12.0, -0.5, 0.0, 0.5, 12.0, 30.0, 60.0] {
                            let c = design(mode, 2.0 * PI * hz / fs, q, gain).unwrap();
                            let ok = c.iter().all(|v| v.is_finite()) && stable(c[3], c[4]);
                            assert!(ok, "{mode:?} {hz} Hz fs {fs} q {q} {gain} dB: {c:?}");
                        }
                    }
                }
            }
        }
    }

    /// The fit subtracts nearly equal numbers at low `w0`; f64 has to be enough.
    #[test]
    fn a_20_hz_bell_at_192_khz_keeps_its_gain() {
        let w0 = 2.0 * PI * 20.0 / 192_000.0;
        let [b0, b1, b2, a1, a2] = design(EqMode::Peak, w0, 4.0, 12.0).unwrap();
        let power = |n0: f64, n1: f64, n2: f64| {
            let re = n0 + n1 * libm::cos(w0) + n2 * libm::cos(2.0 * w0);
            let im = n1 * libm::sin(w0) + n2 * libm::sin(2.0 * w0);
            re * re + im * im
        };
        let gain_db = 10.0 * libm::log10(power(b0, b1, b2) / power(1.0, a1, a2));
        assert!(libm::fabs(gain_db - 12.0) < 0.001, "{gain_db}");
    }
}
