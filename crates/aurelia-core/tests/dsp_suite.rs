// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Scientific & real-time DSP verification suite for `aurelia-core`.

#![forbid(unsafe_code)]

use aurelia_core::{
    AnalogSaturator, BiquadQ31, Bs2bCrossfeed, Bs2bPreset, DitherProfile, EqBand, EqMode,
    FdnReverb, FilterFamily, FilterOrder, ParametricEqBank, StereoDither, StereoWidener,
    TruePeakLimiter, fdn_workspace_len, hadamard8_in_place, householder_in_place,
};

fn measure_sine_gain_db(mut process: impl FnMut(&mut [f32], &mut [f32]), fs: f64, freq: f64) -> f64 {
    let n = 8192usize;
    let mut l: Vec<f32> = (0..n)
        .map(|i| (2.0 * core::f64::consts::PI * freq * (i as f64) / fs).sin() as f32)
        .collect();
    let mut r = l.clone();
    process(&mut l, &mut r);
    let half = &l[n / 2..];
    let rms = (half.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (half.len() as f64))
        .sqrt();
    20.0 * (rms / core::f64::consts::FRAC_1_SQRT_2).max(1e-12).log10()
}

#[test]
fn true_peak_limiter_enforces_ceiling_on_intersample_peaks() {
    let fs = 48_000.0;
    let mut lim = TruePeakLimiter::new(fs);
    lim.configure(fs, -1.0, 50.0, 3.0);
    let n = 8192;
    let mut l: Vec<f32> = (0..n)
        .map(|i| {
            let phase = (i as f32) * core::f32::consts::FRAC_PI_2 + core::f32::consts::FRAC_PI_4;
            1.4 * phase.sin()
        })
        .collect();
    let mut r = l.clone();
    let in_tp = TruePeakLimiter::measure_true_peak_db(&l);
    assert!(in_tp > 2.5, "expected inter-sample peak > +2.5 dBTP, got {in_tp}");
    lim.process_in_place(&mut l, &mut r, 1.0);
    let out_tp = TruePeakLimiter::measure_true_peak_db(&l[lim.latency_samples()..]);
    assert!(
        out_tp <= -0.95,
        "true-peak limiter exceeded -1.00 dBTP ceiling: {out_tp:.2} dBTP"
    );
}

#[test]
fn aurelia_eq_butterworth_12th_order_and_rbj_allpass() {
    let fs = 48_000.0;
    let bands = [
        EqBand {
            enabled: true,
            mode: EqMode::Highpass,
            family: FilterFamily::Butterworth,
            freq_hz: 200.0,
            q: 0.707,
            gain_db: 0.0,
            order: FilterOrder::Order12,
        },
        EqBand {
            enabled: true,
            mode: EqMode::Peak,
            family: FilterFamily::Butterworth,
            freq_hz: 1000.0,
            q: 1.4,
            gain_db: 4.0,
            order: FilterOrder::Order2,
        },
        EqBand {
            enabled: true,
            mode: EqMode::Allpass,
            family: FilterFamily::Butterworth,
            freq_hz: 2000.0,
            q: 1.0,
            gain_db: 0.0,
            order: FilterOrder::Order2,
        },
        EqBand {
            enabled: true,
            mode: EqMode::Allpass1,
            family: FilterFamily::Butterworth,
            freq_hz: 500.0,
            q: 0.707,
            gain_db: 0.0,
            order: FilterOrder::Order2,
        },
    ];
    let mut eq = ParametricEqBank::new();
    let sos = eq.configure_bands(fs, &bands);
    assert_eq!(sos, 9);

    let g100 = measure_sine_gain_db(|l, r| { eq.reset(); eq.process_in_place(l, r); }, fs, 100.0);
    let g1k = measure_sine_gain_db(|l, r| { eq.reset(); eq.process_in_place(l, r); }, fs, 1000.0);
    assert!(g100 < -65.0, "12th-order HPF expected ~-72 dB at 100 Hz, got {g100:.2} dB");
    assert!((g1k - 4.0).abs() < 0.35, "1 kHz peak expected +4.0 dB, got {g1k:.2} dB");
}

#[test]
fn linkwitz_riley_lr4_and_lr8_sum_flat_at_crossover() {
    let fs = 48_000.0;
    for order in [FilterOrder::Order4, FilterOrder::Order8] {
        let mut lp = ParametricEqBank::new();
        let mut hp = ParametricEqBank::new();
        lp.configure_bands(
            fs,
            &[EqBand {
                enabled: true,
                mode: EqMode::Lowpass,
                family: FilterFamily::LinkwitzRiley,
                freq_hz: 1000.0,
                q: 0.707,
                gain_db: 0.0,
                order,
            }],
        );
        hp.configure_bands(
            fs,
            &[EqBand {
                enabled: true,
                mode: EqMode::Highpass,
                family: FilterFamily::LinkwitzRiley,
                freq_hz: 1000.0,
                q: 0.707,
                gain_db: 0.0,
                order,
            }],
        );
        let (lpr, lpi) = lp.combined_response_at(fs, 1000.0);
        let (hpr, hpi) = hp.combined_response_at(fs, 1000.0);
        let lp_db = 20.0 * lpr.hypot(lpi).log10();
        let sum_db = 20.0 * (lpr + hpr).hypot(lpi + hpi).log10();
        assert!((lp_db + 6.02).abs() < 0.05, "{order:?} LP(fc)={lp_db:.3} dB");
        assert!(sum_db.abs() < 0.02, "{order:?} |LP+HP|(fc)={sum_db:.4} dB");
    }
}

#[test]
fn bessel_order4_and_q31_biquad_are_stable() {
    let fs = 48_000.0;
    let mut eq = ParametricEqBank::new();
    eq.configure_bands(
        fs,
        &[EqBand {
            enabled: true,
            mode: EqMode::Lowpass,
            family: FilterFamily::Bessel,
            freq_hz: 2000.0,
            q: 0.707,
            gain_db: 0.0,
            order: FilterOrder::Order4,
        }],
    );
    let g_dc = eq.combined_magnitude_at(fs, 20.0);
    let g_fc = 20.0 * eq.combined_magnitude_at(fs, 2000.0).log10();
    assert!((g_dc - 1.0).abs() < 0.01);
    assert!((g_fc + 3.0).abs() < 0.5, "Bessel4 at fc={g_fc:.2} dB");

    let mut q31 = BiquadQ31::from_f64_coeffs(0.5, 0.25, 0.0, -0.25, 0.0);
    for _ in 0..256 {
        let _ = q31.process_sample(i32::MAX / 2);
    }
}

#[test]
fn fdn_orthogonal_matrices_preserve_energy() {
    let orig = [0.5f32, -0.3, 0.7, -0.1, 0.2, 0.9, -0.4, 0.6];
    let e0: f32 = orig.iter().map(|x| x * x).sum();

    let mut h = orig;
    hadamard8_in_place(&mut h);
    let eh: f32 = h.iter().map(|x| x * x).sum();
    assert!((eh - e0).abs() < 1e-4, "Hadamard energy mismatch: {eh} vs {e0}");

    let mut hh = orig;
    householder_in_place(&mut hh);
    let ehh: f32 = hh.iter().map(|x| x * x).sum();
    assert!((ehh - e0).abs() < 1e-4, "Householder energy mismatch: {ehh} vs {e0}");

    let fs = 48_000.0;
    let mut ws = vec![0.0f32; fdn_workspace_len(fs)];
    let mut rv = FdnReverb::prepare(fs, &mut ws).unwrap();
    let mut l = vec![0.0f32; 512];
    let mut r = vec![0.0f32; 512];
    l[0] = 1.0;
    rv.process_in_place(&mut l, &mut r);
    assert!(l.iter().all(|v| v.is_finite()));
    assert!(r.iter().all(|v| v.is_finite()));
}

#[test]
fn crossfeed_analog_widener_and_dither_stay_finite() {
    let fs = 48_000.0;
    let mut cf = Bs2bCrossfeed::new(fs, Bs2bPreset::JMeier);
    let mut sat = AnalogSaturator::new(fs);
    sat.set_params(6.0, 0.4);
    let mut wid = StereoWidener::new(fs);
    wid.configure(fs, 1.3, 120.0);
    let mut dither = StereoDither::new(24, DitherProfile::Gesemann48);

    let mut l = vec![0.4f32; 512];
    let mut r = vec![-0.4f32; 512];
    sat.process_in_place(&mut l, &mut r);
    cf.process_in_place(&mut l, &mut r);
    wid.process_in_place(&mut l, &mut r);
    dither.process_in_place(&mut l, &mut r);

    assert!(l.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    assert!(r.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
}
