// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! AureliaEq FIR synthesis checked against the analytic IIR response it is designed from.

#![forbid(unsafe_code)]

use core::f64::consts::PI;

use aurelia_core::eq::{EqBand, EqMode, FilterFamily, FilterOrder, ParametricEqBank};
use aurelia_host::{
    ArbitraryPhaseSpec, FirWindow, WlsError, design_eq_arbitrary_phase_fir,
    design_eq_minimum_phase_fir, fit_wls_type1_qr,
};

const FS: f64 = 48_000.0;
const SPLIT_HZ: f64 = 200.0;

fn band(mode: EqMode, freq_hz: f64, q: f64, gain_db: f64, order: FilterOrder) -> EqBand {
    EqBand {
        enabled: true,
        mode,
        family: FilterFamily::Butterworth,
        freq_hz,
        q,
        gain_db,
        order,
    }
}

/// The bands of the `aurelia-cli` demonstration (without its magnitude-neutral all-pass).
fn steep_bands() -> Vec<EqBand> {
    vec![
        band(EqMode::Highpass, 200.0, 0.707, 0.0, FilterOrder::Order12),
        band(EqMode::Peak, 1000.0, 1.4, 4.0, FilterOrder::Order2),
        band(EqMode::HighShelf, 8000.0, 0.707, 3.0, FilterOrder::Order2),
    ]
}

/// All sections minimum phase and non-zero at DC, so the IIR phase is the analytic reference.
fn smooth_bands() -> Vec<EqBand> {
    vec![
        band(EqMode::LowShelf, 150.0, 0.707, 9.0, FilterOrder::Order2),
        band(EqMode::Peak, 250.0, 2.0, -6.0, FilterOrder::Order2),
        band(EqMode::Peak, 3000.0, 1.0, 4.0, FilterOrder::Order2),
    ]
}

fn bank(bands: &[EqBand]) -> ParametricEqBank {
    let mut b = ParametricEqBank::new();
    b.configure_bands(FS, bands);
    b
}

/// `(H(e^jw), group delay in samples)` of an FIR by direct DTFT.
fn fir_at(h: &[f32], f: f64) -> (f64, f64) {
    let w = 2.0 * PI * f / FS;
    let (mut re, mut im, mut dre, mut dim) = (0.0, 0.0, 0.0, 0.0);
    for (n, &v) in h.iter().enumerate() {
        let (s, c) = (w * n as f64).sin_cos();
        let v = f64::from(v);
        re += v * c;
        im -= v * s;
        dre += n as f64 * v * c;
        dim -= n as f64 * v * s;
    }
    (re.hypot(im), (dre * re + dim * im) / (re * re + im * im))
}

fn log_grid(lo: f64, hi: f64) -> impl Iterator<Item = f64> {
    (0..300).map(move |i| lo * (hi / lo).powf(f64::from(i) / 299.0))
}

fn worst_passband_error_db(h: &[f32], bands: &[EqBand]) -> f64 {
    let eq = bank(bands);
    log_grid(20.0, 20_000.0)
        .filter_map(|f| {
            let target = 20.0 * eq.combined_magnitude_at(FS, f).log10();
            (target > -3.0).then(|| (20.0 * fir_at(h, f).0.log10() - target).abs())
        })
        .fold(0.0, f64::max)
}

/// Group delay of the analytic minimum-phase IIR, in samples.
fn iir_group_delay(eq: &ParametricEqBank, f: f64) -> f64 {
    let df = 0.01;
    let (ar, ai) = eq.combined_response_at(FS, f - df);
    let (br, bi) = eq.combined_response_at(FS, f + df);
    let dphi = (bi * ar - br * ai).atan2(br * ar + bi * ai);
    -dphi / (2.0 * PI * 2.0 * df / FS)
}

#[test]
fn minimum_phase_fir_follows_the_target_in_the_passband() {
    for (bands, limit) in [(steep_bands(), 0.2), (smooth_bands(), 0.05)] {
        let h = design_eq_minimum_phase_fir(FS, &bands, 2048, FirWindow::power_kaiser(10.0, 1.25));
        let err = worst_passband_error_db(&h, &bands);
        assert!(err < limit, "minimum-phase passband error {err:.3} dB");
    }
}

#[test]
fn arbitrary_phase_blends_group_delay_without_damaging_magnitude() {
    let spec = ArbitraryPhaseSpec::low_min_high_linear(2047, SPLIT_HZ);
    let window = FirWindow::power_kaiser(10.0, 1.25);
    for (bands, limit) in [(steep_bands(), 0.5), (smooth_bands(), 0.05)] {
        let h = design_eq_arbitrary_phase_fir(FS, &bands, 2047, spec, None, window);
        let err = worst_passband_error_db(&h, &bands);
        assert!(err < limit, "arbitrary-phase passband error {err:.3} dB");
    }

    // tau(f) = D + (1 - alpha(f)) tau_min(f)
    let bands = smooth_bands();
    let h = design_eq_arbitrary_phase_fir(FS, &bands, 2047, spec, None, window);
    let eq = bank(&bands);
    for f in log_grid(40.0, 12_000.0) {
        let x = ((f.log2() - SPLIT_HZ.log2()) / 0.5).clamp(-1.0, 1.0);
        let alpha = 0.5 * (1.0 + (PI * 0.5 * x).sin());
        let want = spec.linear_delay_samples + (1.0 - alpha) * iir_group_delay(&eq, f);
        let got = fir_at(&h, f).1;
        assert!(
            (got - want).abs() < 1.0,
            "{f:.1} Hz: delay {got:.2}, want {want:.2} samples"
        );
    }
}

fn grid_257() -> (Vec<f64>, Vec<f64>) {
    let omega: Vec<f64> = (0..257).map(|i| PI * f64::from(i) / 256.0).collect();
    let ones = vec![1.0; omega.len()];
    (omega, ones)
}

#[test]
fn wls_rejects_invalid_input() {
    let (omega, ones) = grid_257();
    let mut nan = ones.clone();
    nan[3] = f64::NAN;
    let mut negative = ones.clone();
    negative[3] = -1.0;
    let invalid = |r: Result<_, WlsError>| matches!(r, Err(WlsError::InvalidInput(_)));
    assert!(invalid(fit_wls_type1_qr(
        &omega, &nan, &ones, 63, None, None
    )));
    assert!(invalid(fit_wls_type1_qr(
        &nan, &ones, &ones, 63, None, None
    )));
    assert!(invalid(fit_wls_type1_qr(
        &omega, &ones, &negative, 63, None, None
    )));
    for limit in [f64::NAN, 0.0] {
        for (bytes, flops) in [(Some(limit), None), (None, Some(limit))] {
            let r = fit_wls_type1_qr(&omega, &ones, &ones, 63, bytes, flops);
            assert!(
                matches!(r, Err(WlsError::ResourceLimitExceeded(_))),
                "limit {limit}"
            );
        }
    }
}
