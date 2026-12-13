// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Dynamics against the standards: EBU Tech 3341 true-peak cases on the ITU-R BS.1770-5 Annex 2
//! detector, the limiter's ceiling, AES17 dynamic range of the dither and THD+N of the limiter,
//! and high-frequency aliasing of the limiter and the saturator. See `common/mod.rs` for units.
//! BS.1770 loudness and gating tests are in `loudness.rs`.

#![forbid(unsafe_code)]

mod common;

use common::*;

// ---------------------------------------------------------------- ITU-R BS.1770 / EBU Tech 3341

#[test]
fn ebu_tech3341_true_peak_cases_15_to_23() {
    let steady = |freq: f64, amp: f64, deg: f64| {
        let mut x = tone(4800, freq, amp, deg.to_radians());
        fade(&mut x, 480);
        x
    };
    let cases = [
        (15, steady(0.25, 0.5, 0.0), -6.0),
        (16, steady(0.25, 0.5, 45.0), -6.0),
        (17, steady(1.0 / 6.0, 0.5, 60.0), -6.0),
        (18, steady(0.125, 0.5, 67.5), -6.0),
        (19, steady(0.25, 1.41, 45.0), 3.0),
        (20, ebu_burst(0), 0.0),
        (21, ebu_burst(1), 0.0),
        (22, ebu_burst(2), 0.0),
        (23, ebu_burst(3), 0.0),
    ];
    let mut failed = Vec::new();
    for (id, x, expected) in cases {
        let meter = f64::from(TruePeakLimiter::measure_true_peak_db(&x));
        let reference = reference_true_peak_db(&x);
        let err = meter - expected;
        println!("3341 #{id}: expected {expected:+.1}, meter {meter:+.2}, 32x reference {reference:+.2} dBTP");
        if !(-0.4..=0.2).contains(&err) {
            failed.push(format!("#{id}: {err:+.2} dB"));
        }
    }
    assert!(failed.is_empty(), "outside +0.2/-0.4 dB: {failed:?}");
}

#[test]
fn limiter_holds_the_ceiling_under_plus_6_dbfs_overloads() {
    let n = 9600;
    let mut ebu19 = tone(n, 0.25, 2.82, PI / 4.0);
    fade(&mut ebu19, 480);
    let burst: Vec<f32> = ebu_burst(0).iter().map(|v| 2.0 * v).collect();
    let mut sweep = log_sweep(n, 20.0, 20_000.0, 2.0);
    fade(&mut sweep, 480);
    let square: Vec<f32> = tone(n, 997.0 / FS, 1.0, 0.1).iter().map(|v| 2.0 * v.signum()).collect();
    let step: Vec<f32> = (0..n).map(|i| if i < 1000 { 0.0 } else { 2.0 }).collect();
    let impulse: Vec<f32> = (0..n).map(|i| if i == 1000 { 2.0 } else { 0.0 }).collect();
    let nyquist: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 2.0 } else { -2.0 }).collect();
    // (name, signal, band-limited enough for the 32x reference to be meaningful)
    let stimuli = [
        ("3341 #19 +6 dB", ebu19, true),
        ("3341 #20 +6 dB", burst, true),
        ("log sweep +6 dB", sweep, true),
        ("997 Hz square +6 dB", square, false),
        ("step +6 dB", step, false),
        ("impulse +6 dB", impulse, false),
        ("fs/2 alternation +6 dB", nyquist, false),
        ("white noise +-2", noise(n, 77, 2.0), false),
    ];
    let mut failed = Vec::new();
    for fs in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        for (name, x, band_limited) in &stimuli {
            let mut worst_meter = f64::MIN;
            let mut worst_ref = f64::MIN;
            for lookahead in [0.5, 2.5, 5.0] {
                let mut lim = TruePeakLimiter::new(fs);
                lim.configure(fs, -1.0, 50.0, lookahead);
                let mut l = x.clone();
                l.resize(x.len() + 512, 0.0);
                let mut r = l.clone();
                lim.process_in_place(&mut l, &mut r, 1.0);
                let metered = f64::from(TruePeakLimiter::measure_true_peak_db(&l));
                worst_meter = worst_meter.max(metered);
                if metered > -1.0 {
                    failed.push(format!("{name} @ {fs} Hz, {lookahead} ms: {metered:+.3} dBTP"));
                }
                if fs == 48_000.0 {
                    worst_ref = worst_ref.max(reference_true_peak_db(&l));
                }
            }
            if fs == 48_000.0 {
                println!("limiter -1 dBTP, {name}: BS.1770 {worst_meter:+.2}, 32x reference {worst_ref:+.2} dBTP");
                if *band_limited && worst_ref > -0.65 {
                    failed.push(format!("{name}: reference {worst_ref:+.3} dBTP"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

// ---------------------------------------------------------------- AES17 metrology

#[test]
fn aes17_dynamic_range_matches_tpdf_theory() {
    // Flat TPDF leaves LSB/2 rms of total error over 0..fs/2.
    for bits in [16u32, 24] {
        let mut l = tone(96_000, TONE, 0.001, 0.0); // -60 dBFS
        let mut r = l.clone();
        StereoDither::new(bits, DitherProfile::FlatTpdf).process_in_place(&mut l, &mut r);
        let (residual, _) = residual_after_sine(&l, TONE);
        let range = -dbfs(residual);
        let theory = -dbfs(0.5 / f64::from(1u32 << (bits - 1)));
        println!("AES17 dynamic range, {bits}-bit TPDF, 0..24 kHz unweighted: {range:.1} dB (theory {theory:.1})");
        assert!((range - theory).abs() < 0.2);
    }
}

#[test]
fn aes17_thd_n_of_the_limiter_below_and_at_threshold() {
    for (level, limit) in [(-20.0, -130.0), (-1.0, -80.0), (6.0, -60.0)] {
        let mut l = tone(96_000, TONE, 10f64.powf(level / 20.0), 0.0);
        let mut r = l.clone();
        TruePeakLimiter::new(FS).process_in_place(&mut l, &mut r, 1.0);
        let (residual, amp) = residual_after_sine(&l[48_000..], TONE);
        let v = 20.0 * (residual / (amp * FRAC_1_SQRT_2)).log10();
        println!("AES17 THD+N 997 Hz {level:+.0} dBFS, limiter: {v:.1} dB");
        assert!(v < limit, "limiter at {level}: {v:.1} dB");
    }
}

fn hf_residue_dbfs(process: impl Fn(&mut [f32], &mut [f32]), freq_hz: f64, level_db: f64) -> f64 {
    let f = freq_hz / FS;
    let mut l = tone(96_000, f, 10f64.powf(level_db / 20.0), 0.3);
    let mut r = l.clone();
    process(&mut l, &mut r);
    // Above fs/4 every harmonic lands back in band, so all that is left is aliasing and noise.
    dbfs(residual_after_sine(&l[48_000..], f).0)
}

#[test]
fn high_frequency_aliasing_of_the_limiter() {
    for freq in [15_001.0, 17_003.0, 19_001.0, 19_997.0] {
        let v = hf_residue_dbfs(|l, r| TruePeakLimiter::new(FS).process_in_place(l, r, 1.0), freq, 6.0);
        println!("limiter +6 dBFS {freq} Hz: spurious {v:.1} dBFS");
        assert!(v < -50.0, "{freq}: {v:.1} dBFS");
    }
}

/// Limits of the 4x oversampled shaper, 3 dB or more above what it measures. Without any
/// antialiasing the same cases read -76, -27 and -22 dBFS.
#[test]
fn high_frequency_aliasing_of_the_saturator() {
    for (drive, level, limit) in [(0.0, -20.0, -120.0), (0.0, -1.0, -88.0), (6.0, -1.0, -60.0)] {
        for freq in [15_001.0, 17_003.0, 19_001.0, 19_997.0] {
            let v = hf_residue_dbfs(
                |l, r| {
                    let mut s = AnalogSaturator::new(FS);
                    s.set_params(drive, 0.2);
                    s.process_in_place(l, r);
                },
                freq,
                level,
            );
            println!("saturator drive {drive} dB, {level} dBFS {freq} Hz: alias {v:.1} dBFS");
            assert!(v < limit, "drive {drive}, {level} dBFS, {freq} Hz: {v:.1} dBFS");
        }
    }
}
