// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2016-2026 Dan Casarin / KFR (Kaiser Bessel I_0 window foundation, GPL-2.0-or-later)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! **AureliaEq** FIR Synthesis Engine (`#![forbid(unsafe_code)]`):
//! Type-I WLS Householder QR, Power/Fractional Kaiser window, minimum phase by an analytically
//! sized `f64` discrete Hilbert transform (DHilbT), Arbitrary Phase synthesis (group-delay blend),
//! and Orchard-Willson / Cholesky Spectral Factorization.
//!
//! "DHT" in names here is the discrete **Hilbert** transform of the log magnitude, which gives the
//! minimum phase (Kolmogorov; Damera-Venkata, Evans and McCaslin 2000), never Bracewell's discrete
//! Hartley transform.

use core::f64::consts::PI;

use aurelia_core::eq::{EqBand, ParametricEqBank};
use timeless_fft::Rfft;

mod factor;
mod wls;

pub use factor::spectral_factorize_minphase;
pub use wls::{
    WlsError, WlsResourceEstimate, WlsSolution, design_eq_wls_fir, estimate_wls_resources, fit_wls_type1_qr,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqPhaseMode {
    ZeroLatencyIir,
    LinearPhaseFir,
    MinimumPhaseFir,
    ArbitraryPhaseFir,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirWindow {
    pub beta: f64,
    pub gamma: f64,
}

impl FirWindow {
    pub fn kaiser_from_attenuation_db(atten_db: f64) -> Self {
        let a = atten_db.max(21.0);
        let beta = if a > 50.0 {
            0.1102 * (a - 8.7)
        } else {
            0.5842 * libm::pow(a - 21.0, 0.4) + 0.07886 * (a - 21.0)
        };
        Self { beta, gamma: 1.0 }
    }

    pub fn power_kaiser(beta: f64, gamma: f64) -> Self {
        Self {
            beta: beta.clamp(0.0, 20.0),
            gamma: gamma.clamp(0.25, 4.0),
        }
    }

    #[inline]
    pub fn eval(self, u: f64) -> f64 {
        let u = u.clamp(-1.0, 1.0);
        let arg = self.beta * libm::sqrt((1.0 - u * u).max(0.0));
        let base = (bessel_i0(arg) / bessel_i0(self.beta)).clamp(0.0, 1.0);
        if (self.gamma - 1.0).abs() < 1e-12 {
            base
        } else {
            libm::pow(base, self.gamma)
        }
    }
}

/// Modified Bessel function of the first kind, order zero, by its power series.
pub(crate) fn bessel_i0(x: f64) -> f64 {
    let half_x = 0.5 * x;
    let half_x2 = half_x * half_x;
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    for k in 1..48 {
        let kf = k as f64;
        term *= half_x2 / (kf * kf);
        sum += term;
        if term < sum * 1e-16 {
            break;
        }
    }
    sum
}

fn rfft_plan(n: usize) -> Rfft<f64> {
    Rfft::try_new(n.trailing_zeros() as usize).expect("a power of two in 2..=2^26")
}

/// Real signal of `2 * (re.len() - 1)` samples from its Hermitian half spectrum, scaled by `1 / N`.
fn irfft_f64(re: &[f64], im: &[f64]) -> Vec<f64> {
    let n = 2 * (re.len() - 1);
    let mut out = vec![0.0; n];
    rfft_plan(n)
        .try_backward_soa_normalized(re, im, &mut out)
        .expect("buffers sized from the plan");
    out
}

/// Half spectrum (`N / 2 + 1` bins) of a real signal, unscaled, `e^{-j 2 pi k n / N}`.
fn rfft_f64(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let bins = x.len() / 2 + 1;
    let (mut re, mut im) = (vec![0.0; bins], vec![0.0; bins]);
    rfft_plan(x.len())
        .try_forward_soa(x, &mut re, &mut im)
        .expect("buffers sized from the plan");
    (re, im)
}

/// FFT length of the discrete Hilbert transform (DHilbT, not Hartley) behind
/// [`design_eq_minimum_phase_fir`]: `8 ir_len` rounded up to a power of two, within 512..=32768.
#[inline]
pub fn analytical_dht_fft_len(ir_len: usize) -> usize {
    (ir_len.saturating_mul(8)).next_power_of_two().clamp(512, 32768)
}

/// Window for responses whose energy is not centred in the IR: flat over the first three
/// quarters of the way from the main energy (`r = 0`) to an edge (`r = 1`), tapered after.
fn edge_taper(window: FirWindow, r: f64) -> f64 {
    window.eval(((r - 0.75) / 0.25).clamp(0.0, 1.0))
}

pub fn design_eq_linear_phase_fir(fs: f64, bands: &[EqBand], ir_len: usize, window: FirWindow) -> Vec<f32> {
    let ir_len = ir_len.clamp(65, 16383) | 1;
    let fft_len = (ir_len * 2).next_power_of_two().clamp(256, 32768);
    let mut bank = ParametricEqBank::new();
    bank.configure_bands(fs, bands);

    let half_fft = fft_len / 2;
    let mags: Vec<f64> = (0..=half_fft)
        .map(|k| bank.combined_magnitude_at(fs, (k as f64) * fs / (fft_len as f64)))
        .collect();
    let re = irfft_f64(&mags, &vec![0.0; half_fft + 1]);

    let half = (ir_len - 1) / 2;
    let mut ir = vec![0.0_f32; ir_len];
    ir[half] = re[0] as f32;
    for k in 1..=half {
        let u = (k as f64) / (half as f64);
        let val = (re[k] * window.eval(u)) as f32;
        ir[half + k] = val;
        ir[half - k] = val;
    }
    ir
}

/// Magnitude of the EQ on the `fft_len / 2 + 1` bins and its minimum phase: the periodic discrete
/// Hilbert transform (DHilbT) of the log magnitude, computed as Kolmogorov's real cepstrum folded
/// onto its causal half. Magnitudes are floored at -140 dB so the logarithm stays finite.
fn kolmogorov_minimum_phase(fs: f64, bands: &[EqBand], fft_len: usize) -> (Vec<f64>, Vec<f64>) {
    let mut bank = ParametricEqBank::new();
    bank.configure_bands(fs, bands);

    let half_fft = fft_len / 2;
    let floor = 1e-7_f64;
    let mags: Vec<f64> = (0..=half_fft)
        .map(|k| bank.combined_magnitude_at(fs, (k as f64) * fs / (fft_len as f64)))
        .collect();
    let log_mags: Vec<f64> = mags.iter().map(|m| m.max(floor).ln()).collect();

    // Real cepstrum, folded onto its causal half.
    let mut cepstrum = irfft_f64(&log_mags, &vec![0.0; half_fft + 1]);
    for v in &mut cepstrum[1..half_fft] {
        *v *= 2.0;
    }
    cepstrum[half_fft + 1..].fill(0.0);

    let (_, im) = rfft_f64(&cepstrum);
    let mut phi_min = vec![0.0_f64; half_fft + 1];
    phi_min[1..half_fft].copy_from_slice(&im[1..half_fft]);
    (mags, phi_min)
}

/// Minimum-phase FIR of the EQ curve: its magnitude with Kolmogorov's minimum phase (the discrete
/// Hilbert transform of the log magnitude), back to time on [`analytical_dht_fft_len`] points, cut
/// to `ir_len` (64..=4096) taps under an edge taper.
pub fn design_eq_minimum_phase_fir(fs: f64, bands: &[EqBand], ir_len: usize, window: FirWindow) -> Vec<f32> {
    let ir_len = ir_len.clamp(64, 4096);
    let fft_len = analytical_dht_fft_len(ir_len);
    let half_fft = fft_len / 2;
    let (mags, phi_min) = kolmogorov_minimum_phase(fs, bands, fft_len);

    let mut re = vec![0.0_f64; half_fft + 1];
    let mut im = vec![0.0_f64; half_fft + 1];
    re[0] = mags[0];
    re[half_fft] = mags[half_fft];
    for k in 1..half_fft {
        let (s, c) = phi_min[k].sin_cos();
        re[k] = mags[k] * c;
        im[k] = mags[k] * s;
    }
    let re = irfft_f64(&re, &im);

    let denom = (ir_len - 1).max(1) as f64;
    let mut ir = vec![0.0_f32; ir_len];
    for (i, out) in ir.iter_mut().enumerate() {
        *out = (re[i] * edge_taper(window, (i as f64) / denom)) as f32;
    }
    ir
}

#[derive(Clone, Copy, Debug)]
pub struct ArbitraryPhaseSpec {
    pub split_hz: f64,
    pub transition_octaves: f64,
    pub linear_delay_samples: f64,
}

impl ArbitraryPhaseSpec {
    pub fn low_min_high_linear(ir_len: usize, split_hz: f64) -> Self {
        Self {
            split_hz: split_hz.clamp(20.0, 4000.0),
            transition_octaves: 1.0,
            linear_delay_samples: ((ir_len.saturating_sub(1)) as f64) * 0.5,
        }
    }
}

pub fn design_eq_arbitrary_phase_fir(
    fs: f64,
    bands: &[EqBand],
    ir_len: usize,
    spec: ArbitraryPhaseSpec,
    excess_phase_rad: Option<&dyn Fn(f64) -> f64>,
    window: FirWindow,
) -> Vec<f32> {
    let ir_len = ir_len.clamp(65, 4096) | 1;
    let fft_len = analytical_dht_fft_len(ir_len);
    let half_fft = fft_len / 2;
    let (mags, phi_min) = kolmogorov_minimum_phase(fs, bands, fft_len);

    let log_split = spec.split_hz.max(1.0).log2();
    let half_bw = (spec.transition_octaves.max(0.1)) * 0.5;
    let tau = spec.linear_delay_samples.clamp(0.0, (ir_len - 1) as f64);
    let alpha: Vec<f64> = (0..=half_fft)
        .map(|k| {
            let f_hz = (k as f64) * fs / (fft_len as f64);
            let x = ((f_hz.max(1.0).log2() - log_split) / half_bw).clamp(-1.0, 1.0);
            0.5 * (1.0 + (PI * 0.5 * x).sin())
        })
        .collect();

    // Blend group delay, not phase (the Arbitrary Phase definition):
    // integrate (1 - alpha) * d(phi_min) down from Nyquist. Blending phase directly adds a
    // spurious phi_min * d(alpha)/dw delay across the transition.
    let mut phi_blend = vec![0.0_f64; half_fft + 1];
    for k in (0..half_fft).rev() {
        let weight = 1.0 - 0.5 * (alpha[k] + alpha[k + 1]);
        phi_blend[k] = phi_blend[k + 1] - weight * (phi_min[k + 1] - phi_min[k]);
    }
    // A real FIR needs a multiple of pi at DC; the correction is a constant delay <= 0.5 sample.
    let excess_dc = phi_blend[0] - PI * (phi_blend[0] / PI).round();
    for (k, phi) in phi_blend.iter_mut().enumerate() {
        *phi -= excess_dc * (1.0 - (k as f64) / (half_fft as f64));
    }

    let mut re = vec![0.0_f64; half_fft + 1];
    let mut im = vec![0.0_f64; half_fft + 1];
    re[0] = mags[0] * phi_blend[0].cos();
    re[half_fft] = mags[half_fft]
        * (if (tau.round() as usize).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        });

    for k in 1..half_fft {
        let f_hz = (k as f64) * fs / (fft_len as f64);
        let w = 2.0 * PI * f_hz / fs;
        let extra = excess_phase_rad.map_or(0.0, |f| f(f_hz));
        let phi_causal = -w * tau + phi_blend[k] + extra;
        let (s, c) = phi_causal.sin_cos();
        re[k] = mags[k] * c;
        im[k] = mags[k] * s;
    }
    let re = irfft_f64(&re, &im);

    let mut ir = vec![0.0_f32; ir_len];
    for (i, out) in ir.iter_mut().enumerate() {
        let offset = (i as f64) - tau;
        let span = if offset < 0.0 { tau } else { (ir_len - 1) as f64 - tau };
        *out = (re[i] * edge_taper(window, offset.abs() / span.max(1.0))) as f32;
    }
    ir
}
