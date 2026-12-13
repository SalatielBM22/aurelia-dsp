// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Linear stages against AES17 THD+N and an independent `f64` oracle (Audio EQ Cookbook filters,
//! direct convolution), latency and DC step gain of the stages. See `common/mod.rs` for units.

#![forbid(unsafe_code)]

mod common;

use common::*;

fn thd_n_db(stage: &str, level_db: f64) -> f64 {
    // A reverb (RT60 1.8 s) is only in steady state once its onset transient has died.
    let n = if stage == "reverb" { 480_000 } else { 96_000 };
    let mut l = tone(n, TONE, 10f64.powf(level_db / 20.0), 0.0);
    let mut r = l.clone();
    run_stage(stage, &mut l, &mut r, 512);
    let (residual, amp) = residual_after_sine(&l[n - 48_000..], TONE);
    20.0 * (residual / (amp * FRAC_1_SQRT_2)).log10()
}

#[test]
fn aes17_thd_n_of_the_linear_stages() {
    for stage in [
        "eq-bank",
        "svf-peak",
        "svf-allpass1",
        "crossfeed",
        "widener",
        "reverb",
        "convolver",
    ] {
        for level in [-1.0, -20.0] {
            let v = thd_n_db(stage, level);
            println!("AES17 THD+N 997 Hz {level:+.0} dBFS, {stage}: {v:.1} dB");
            assert!(v < -110.0, "{stage} at {level}: {v:.1} dB");
        }
    }
    for stage in ["saturator", "core-f32"] {
        for level in [-1.0, -20.0] {
            println!(
                "AES17 THD+N 997 Hz {level:+.0} dBFS, {stage} (nonlinear/dithered): {:.1} dB",
                thd_n_db(stage, level)
            );
        }
    }
}

// ---------------------------------------------------------------- f64 golden oracle

fn direct_form_1(c: [f64; 5], x: &[f32]) -> Vec<f64> {
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    x.iter()
        .map(|&v| {
            let x0 = f64::from(v);
            let y = c[0] * x0 + c[1] * x1 + c[2] * x2 - c[3] * y1 - c[4] * y2;
            (x2, x1, y2, y1) = (x1, x0, y1, y);
            y
        })
        .collect()
}

fn snr_db(out: impl Iterator<Item = f64>, oracle: &[f64]) -> f64 {
    let (mut s, mut e) = (0.0, 0.0);
    for (a, &b) in out.zip(oracle) {
        s += b * b;
        e += (a - b).powi(2);
    }
    10.0 * (s / e.max(1e-300)).log10()
}

#[test]
fn filters_match_an_f64_oracle() {
    let mut x = noise(48_000, 31, 0.1);
    x.extend(log_sweep(48_000, 20.0, 20_000.0, 0.1));
    // At 30 Hz the Q31 figure is set by 32-bit coefficient quantization, not by round-off.
    for (freq, q, min_biquad, min_svf, min_q31) in [
        (30.0, 2.0, 130.0, 60.0, 80.0),
        (1000.0, 0.707, 135.0, 110.0, 130.0),
        (15_000.0, 2.0, 135.0, 120.0, 130.0),
    ] {
        for (kind, mode, gain) in [
            (Rbj::Lowpass, EqMode::Lowpass, 0.0),
            (Rbj::Peak(6.0), EqMode::Peak, 6.0),
        ] {
            let oracle = direct_form_1(rbj(kind, freq, q), &x);

            let mut biquad = RbjBiquadStereo::default();
            biquad.set_params(FS, mode, freq, q, gain);
            let (mut l, mut r) = (x.clone(), x.clone());
            biquad.process_in_place(&mut l, &mut r);
            let a = snr_db(l.iter().map(|&v| f64::from(v)), &oracle);

            let mut svf = TptSvfStereo::default();
            svf.set_params(FS, mode, freq, q, gain);
            let (mut l, mut r) = (x.clone(), x.clone());
            svf.process_in_place(&mut l, &mut r);
            let b = snr_db(l.iter().map(|&v| f64::from(v)), &oracle);

            let [b0, b1, b2, a1, a2] = rbj(kind, freq, q);
            let mut fixed = BiquadQ31::from_f64_coeffs(b0, b1, b2, a1, a2);
            let q_in: Vec<f32> = x
                .iter()
                .map(|&v| aurelia_core::q31_to_f32(aurelia_core::f32_to_q31(v)))
                .collect();
            let q_oracle = direct_form_1(rbj(kind, freq, q), &q_in);
            let out = x
                .iter()
                .map(|&v| f64::from(fixed.process_sample(aurelia_core::f32_to_q31(v))) / 2_147_483_648.0);
            let c = snr_db(out, &q_oracle);

            println!("f64 oracle {mode:?} {freq} Hz Q {q}: biquad {a:.0} dB, SVF (f32) {b:.0} dB, Q31 {c:.0} dB SNR");
            assert!(
                a > min_biquad && b > min_svf && c > min_q31,
                "{mode:?} {freq}: {a:.0}/{b:.0}/{c:.0}"
            );
        }
    }
}

#[test]
fn convolver_matches_f64_direct_convolution() {
    let x = noise(16_384, 41, 0.5);
    let backend = SimdBackend::detect_or_baseline();
    for len in [1usize, 63, 64, 65, 96, 97, 500, 4097] {
        let ir = demo_ir(len);
        let req = HybridNupcConvolver::memory_requirements(len, 64, 256, &MicroFft).unwrap();
        let mut ws = vec![0.0; req.total_f32];
        let mut c = HybridNupcConvolver::prepare(&ir, 64, 256, &mut ws, backend, MicroFft).unwrap();
        let mut y = vec![0.0f32; x.len()];
        for (a, b) in x.chunks(256).zip(y.chunks_mut(256)) {
            c.process_block(a, b).unwrap();
        }
        let oracle: Vec<f64> = (0..x.len())
            .map(|n| {
                (0..len.min(n + 1))
                    .map(|k| f64::from(ir[k]) * f64::from(x[n - k]))
                    .sum()
            })
            .collect();
        let snr = snr_db(y.iter().map(|&v| f64::from(v)), &oracle);
        println!("convolver IR {len}: {snr:.0} dB SNR against f64 direct convolution, latency 0");
        assert!(snr > 110.0, "IR {len}: {snr:.0} dB");
    }
}

#[test]
fn impulse_latency_and_step_gain() {
    let mut lim = TruePeakLimiter::new(FS);
    let (mut l, mut r) = (vec![0.0f32; 1024], vec![0.0f32; 1024]);
    l[0] = 0.5;
    r[0] = 0.5;
    lim.process_in_place(&mut l, &mut r, 1.0);
    assert_eq!(l.iter().position(|&v| v != 0.0), Some(lim.latency_samples()));
    assert_eq!(l[lim.latency_samples()], 0.5);

    for (stage, expected) in [("crossfeed", 0.5), ("widener", 0.5), ("saturator", 0.0)] {
        let (mut l, mut r) = (vec![0.5f32; 96_000], vec![0.5f32; 96_000]);
        run_stage(stage, &mut l, &mut r, 512);
        let end = f64::from(l[95_999]);
        println!("DC step 0.5 through {stage}: settles at {end:.6}");
        assert!((end - expected).abs() < 1e-4, "{stage}: {end}");
    }
}
