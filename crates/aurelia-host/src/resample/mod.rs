// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Impulse responses at another sample rate, and the WAV files they come in.
//!
//! [`resample_ir`] evaluates the band-limited continuation of a response at the new rate
//! (Smith and Gossett 1984): a sinc under a Kaiser window (Kaiser 1974), in `f64`. With `f_low` the
//! slower of the two rates, the kernel passes up to `20/44.1 f_low` (20 kHz at 44.1 kHz) within
//! 3e-6 dB and stops from `f_low / 2` on by 130 dB (`beta = 13.37`, 96 samples of `f_low` each
//! side). The same kernel removes images when the rate goes up and aliases when it goes down.
//!
//! A response is a filter, not a signal: its taps are scaled by `src_fs / dst_fs`, so that its
//! frequency response, and the gain it gives in dB, stay the same.
//!
//! The continuation starts before the first tap (the sinc rings both ways), so the result begins
//! [`resample_lead`] samples earlier: about 2 ms. Cut, it would lose 0.56 dB down to DC on a
//! response whose loudest tap is the first. The engine counts this delay in its latency, as it
//! counts any delay built into a response.
//!
//! Arithmetic is IEEE `f64` with `libm` and a fixed order of sums, so the output is the same bit
//! for bit on every platform.

use std::ops::RangeInclusive;

use aurelia_core::AureliaError;

use crate::fir::eq_fir::bessel_i0;

mod wav;

pub use wav::decode_wav_stereo;

/// Half the kernel, in samples of the slower rate.
const HALF: f64 = 96.0;
/// Kaiser's `beta = 0.1102 (A - 8.7)` for `A = 130` dB.
const BETA: f64 = 0.1102 * (130.0 - 8.7);
/// Passband and stopband edges, as fractions of the slower rate; the cutoff is halfway.
const PASS: f64 = 20_000.0 / 44_100.0;
const STOP: f64 = 0.5;
/// Largest table of kernel phases kept (rows); past it every output computes its own.
const MAX_PHASES: u64 = 4096;
const RATES: RangeInclusive<f64> = 8_000.0..=384_000.0;

/// Samples added in front of the response by [`resample_ir`]: the kernel's reach before the first
/// tap, `ceil(96 dst_fs / min(src_fs, dst_fs))`; 0 when the rates are the same.
pub fn resample_lead(src_fs: f64, dst_fs: f64) -> usize {
    if (src_fs - dst_fs).abs() < 0.5 {
        return 0;
    }
    (HALF * dst_fs / src_fs.min(dst_fs)).ceil() as usize
}

/// `ir`, sampled at `src_fs`, at `dst_fs` instead. Allocates: call it off the audio thread.
///
/// The result starts [`resample_lead`] samples before the first tap and ends as far after the
/// last. Rates within 0.5 Hz of each other return a copy.
///
/// # Errors
/// [`AureliaError::InvalidSampleRate`] for a rate outside 8–384 kHz, [`AureliaError::InvalidIr`]
/// for an empty response or one with a NaN or infinite sample.
pub fn resample_ir(ir: &[f32], src_fs: f64, dst_fs: f64) -> Result<Vec<f32>, AureliaError> {
    for fs in [src_fs, dst_fs] {
        if !RATES.contains(&fs) {
            return Err(AureliaError::InvalidSampleRate { fs });
        }
    }
    if ir.is_empty() {
        return Err(AureliaError::InvalidIr { reason: "it is empty" });
    }
    if ir.iter().any(|v| !v.is_finite()) {
        return Err(AureliaError::InvalidIr {
            reason: "a sample is NaN or infinite",
        });
    }
    if (src_fs - dst_fs).abs() < 0.5 {
        return Ok(ir.to_vec());
    }
    let kernel = Kernel::new(src_fs, dst_fs);
    let lead = resample_lead(src_fs, dst_fs) as i64;
    let last = ir.len() as i64 - 1;
    // Integer rates step through a cycle of `b` phases exactly; others through `f64` positions.
    let exact = (src_fs.fract() == 0.0 && dst_fs.fract() == 0.0).then(|| {
        let (a, b) = (src_fs as i64, dst_fs as i64);
        let g = gcd(a, b);
        (a / g, b / g)
    });
    let span = match exact {
        Some((a, b)) => last * b / a,
        None => (last as f64 * dst_fs / src_fs).floor() as i64,
    };
    let mut table: Vec<Option<Vec<f64>>> = match exact {
        Some((_, b)) if b as u64 <= MAX_PHASES => vec![None; b as usize],
        _ => Vec::new(),
    };
    let mut out = Vec::with_capacity((span + 2 * lead + 1) as usize);
    for m in -lead..=span + lead {
        let (base, frac, phase) = match exact {
            Some((a, b)) => {
                let p = m * a;
                (
                    p.div_euclid(b),
                    p.rem_euclid(b) as f64 / b as f64,
                    p.rem_euclid(b) as usize,
                )
            }
            None => {
                let x = m as f64 * src_fs / dst_fs;
                (x.floor() as i64, x - x.floor(), usize::MAX)
            }
        };
        let computed;
        let taps: &[f64] = match table.get_mut(phase) {
            Some(slot) => slot.get_or_insert_with(|| kernel.row(frac)),
            None => {
                computed = kernel.row(frac);
                &computed
            }
        };
        // Taps `base - reach ..= base + reach`, inside the response.
        let first = base - kernel.reach;
        let mut acc = 0.0f64;
        for (j, &k) in taps.iter().enumerate() {
            let n = first + j as i64;
            if (0..=last).contains(&n) {
                acc += f64::from(ir[n as usize]) * k;
            }
        }
        out.push(acc as f32);
    }
    Ok(out)
}

struct Kernel {
    /// Cutoff in cycles per input sample.
    nu: f64,
    /// Half the window in input samples, and the same rounded up (taps each side).
    half: f64,
    reach: i64,
    /// `2 nu` (unit gain at DC) times `src_fs / dst_fs` (the response keeps its gain).
    scale: f64,
    i0_beta: f64,
}

impl Kernel {
    fn new(src_fs: f64, dst_fs: f64) -> Self {
        let slow = src_fs.min(dst_fs);
        let nu = 0.5 * (PASS + STOP) * slow / src_fs;
        let half = HALF * src_fs / slow;
        Self {
            nu,
            half,
            reach: half.ceil() as i64,
            scale: 2.0 * nu * src_fs / dst_fs,
            i0_beta: bessel_i0(BETA),
        }
    }

    /// Weights of the input taps `base - reach ..= base + reach` for an output `frac` past `base`.
    fn row(&self, frac: f64) -> Vec<f64> {
        (-self.reach..=self.reach)
            .map(|k| {
                let u = frac + k as f64;
                let x = u / self.half;
                if x.abs() >= 1.0 {
                    return 0.0;
                }
                let arg = 2.0 * core::f64::consts::PI * self.nu * u;
                let sinc = if u == 0.0 { 1.0 } else { libm::sin(arg) / arg };
                self.scale * sinc * bessel_i0(BETA * libm::sqrt(1.0 - x * x)) / self.i0_beta
            })
            .rev()
            .collect()
    }
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
