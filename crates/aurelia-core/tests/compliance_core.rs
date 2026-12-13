// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Numerical stress of every stage and of the core: block-size independence, silence, recovery
//! from NaN and infinity, non-finite parameters, a poisoning live node, report rounding. See `common/mod.rs` for units.

#![forbid(unsafe_code)]

mod common;

use common::*;

// ---------------------------------------------------------------- determinism and stress

#[test]
fn every_stage_is_independent_of_the_block_size() {
    let (l0, r0) = program(16_384);
    for stage in STAGES {
        let (mut rl, mut rr) = (l0.clone(), r0.clone());
        run_stage(stage, &mut rl, &mut rr, 4096 * 4);
        let mut worst = 0.0f32;
        for chunk in CHUNKS {
            let (mut l, mut r) = (l0.clone(), r0.clone());
            run_stage(stage, &mut l, &mut r, chunk);
            for (a, b) in l.iter().chain(&r).zip(rl.iter().chain(&rr)) {
                worst = worst.max((a - b).abs());
            }
        }
        println!("block-size determinism, {stage}: max difference {worst:.1e}");
        assert!(worst < 1e-5, "{stage} depends on the block size: {worst:.1e}");
    }
}

#[test]
fn ten_seconds_of_silence_leave_no_subnormals_or_residue() {
    const N: usize = 480_000;
    for stage in STAGES {
        // Dither keeps emitting its noise on silence by design.
        if stage == "dither16" || stage.starts_with("core-") {
            continue;
        }
        let mut l = noise(N, 5, 0.5);
        l[1000..].fill(0.0);
        let mut r = l.clone();
        run_stage(stage, &mut l, &mut r, 512);
        let subnormal = l.iter().chain(&r).filter(|v| v.is_subnormal()).count();
        let tail = l[N - 48_000..]
            .iter()
            .chain(&r[N - 48_000..])
            .fold(0.0f32, |m, v| m.max(v.abs()));
        println!("silence tail, {stage}: last second peak {tail:.1e}, subnormal outputs {subnormal}");
        assert_eq!(subnormal, 0, "{stage} emits subnormals");
        assert!(tail < 1e-10, "{stage} does not decay: {tail:.1e}");
    }
}

#[test]
fn q31_biquad_comes_to_rest_after_the_input_stops() {
    let mut worst = Vec::new();
    for (freq, q) in [(20.0, 0.707), (20.0, 10.0), (100.0, 4.0), (1000.0, 0.707)] {
        for mode in [Rbj::Lowpass, Rbj::Peak(12.0)] {
            let [b0, b1, b2, a1, a2] = rbj(mode, freq, q);
            let mut f = BiquadQ31::from_f64_coeffs(b0, b1, b2, a1, a2);
            for &v in &noise(1000, 9, 0.1) {
                f.process_sample(aurelia_core::f32_to_q31(v));
            }
            let mut peak = 0i64;
            for i in 0..480_000 {
                let y = f.process_sample(0);
                if i >= 432_000 {
                    peak = peak.max(i64::from(y).abs());
                }
            }
            println!(
                "Q31 {mode:?} {freq} Hz Q {q}: zero-input residue {peak} LSB ({:.0} dBFS peak)",
                20.0 * (peak.max(1) as f64 / 2_147_483_648.0).log10()
            );
            if peak > 1 {
                worst.push(format!("{mode:?} {freq} Hz Q {q}: {peak} LSB"));
            }
        }
    }
    assert!(worst.is_empty(), "zero-input limit cycles: {worst:?}");
}

#[test]
fn every_stage_recovers_from_nan_and_infinity() {
    let (l0, r0) = program(96_000);
    let bad = [(4000usize, f32::NAN), (4001, f32::INFINITY), (4002, f32::NEG_INFINITY)];
    let mut failed = Vec::new();
    for stage in STAGES {
        let (mut l, mut r) = (l0.clone(), r0.clone());
        let (mut zl, mut zr) = (l0.clone(), r0.clone());
        for (i, v) in bad {
            l[i] = v;
            zl[i] = 0.0;
        }
        run_stage(stage, &mut l, &mut r, 256);
        run_stage(stage, &mut zl, &mut zr, 256);
        // A bare stage may pass the bad sample itself through; nothing after it may be touched,
        // and the assembled core must never emit a non-finite value.
        let non_finite = l
            .iter()
            .enumerate()
            .chain(r.iter().enumerate())
            .filter(|(i, v)| !v.is_finite() && (stage.starts_with("core") || !(4000..4003).contains(i)))
            .count();
        // After one second the damage must be gone (the dither differs only by quantization).
        let late = l[52_000..]
            .iter()
            .zip(&zl[52_000..])
            .chain(r[52_000..].iter().zip(&zr[52_000..]))
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        println!("NaN/Inf, {stage}: unwanted non-finite outputs {non_finite}, deviation after 1 s {late:.1e}");
        if !(late < 1e-3 && non_finite == 0) {
            failed.push(format!("{stage}: non-finite {non_finite}, late {late:.1e}"));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// Processes the buffers, first pushing non-finite parameters when `true`.
type Poisonable<'a> = &'a dyn Fn(bool, &mut [f32], &mut [f32]);

#[test]
fn non_finite_parameters_are_ignored() {
    const NAN: f64 = f64::NAN;
    const NANF: f32 = f32::NAN;
    let (l0, r0) = program(4096);
    let compare = |name: &str, run: Poisonable, failed: &mut Vec<String>| {
        let (mut l, mut r) = (l0.clone(), r0.clone());
        let (mut gl, mut gr) = (l0.clone(), r0.clone());
        run(true, &mut l, &mut r);
        run(false, &mut gl, &mut gr);
        if l != gl || r != gr {
            failed.push(name.to_owned());
        }
    };
    let mut failed = Vec::new();
    compare(
        "limiter",
        &|inject, l, r| {
            let mut x = TruePeakLimiter::new(FS);
            if inject {
                x.configure(FS, NANF, NANF, NANF);
            }
            x.process_in_place(l, r, 4.0);
        },
        &mut failed,
    );
    compare(
        "rbj biquad",
        &|inject, l, r| {
            let mut x = RbjBiquadStereo::default();
            x.set_params(FS, EqMode::Peak, 1000.0, 1.0, 6.0);
            if inject {
                x.set_params(FS, EqMode::Peak, NAN, 1.0, 6.0);
                x.set_params(FS, EqMode::Peak, 1000.0, NAN, 6.0);
                x.set_params(FS, EqMode::Peak, 1000.0, 1.0, NAN);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "svf",
        &|inject, l, r| {
            let mut x = TptSvfStereo::default();
            x.set_params(FS, EqMode::Peak, 1000.0, 1.0, 6.0);
            if inject {
                x.set_params(FS, EqMode::Peak, NAN, NAN, NAN);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "eq bank band",
        &|inject, l, r| {
            let mut x = ParametricEqBank::new();
            let mut bands = demo_bands().to_vec();
            if inject {
                bands.insert(
                    0,
                    EqBand {
                        enabled: true,
                        freq_hz: NAN,
                        ..EqBand::default()
                    },
                );
            }
            x.configure_bands(FS, &bands);
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "widener",
        &|inject, l, r| {
            let mut x = StereoWidener::new(FS);
            x.configure(FS, 1.5, 120.0);
            if inject {
                x.configure(FS, NANF, NAN);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "saturator",
        &|inject, l, r| {
            let mut x = AnalogSaturator::new(FS);
            x.set_params(6.0, 0.5);
            if inject {
                x.set_params(NANF, NANF);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    compare(
        "compressor",
        &|inject, l, r| {
            let mut ws = vec![0.0; compressor_workspace_len(FS)];
            let mut x = Compressor3::prepare(FS, &mut ws).unwrap();
            if inject {
                let bad = aurelia_core::CompressorBand {
                    ratio: NANF,
                    ..Default::default()
                };
                x.set_band(1, bad);
                x.set_band(9, Default::default());
                x.set_times(NANF, NANF);
                x.set_time_constant_ms(NANF);
            }
            x.process_in_place_with_fft(&MicroFft, l, r);
        },
        &mut failed,
    );
    compare(
        "leveler",
        &|inject, l, r| {
            let mut x = Leveler::new(FS);
            if inject {
                x.set_params(NANF, NANF);
            }
            x.process_in_place(l, r, true);
        },
        &mut failed,
    );
    compare(
        "reverb",
        &|inject, l, r| {
            let mut ws = vec![0.0; fdn_workspace_len(FS)];
            let mut x = FdnReverb::prepare(FS, &mut ws).unwrap();
            if inject {
                x.set_params(NANF, NANF, NANF);
            }
            x.process_in_place(l, r);
        },
        &mut failed,
    );
    assert!(failed.is_empty(), "NaN parameters changed the output of: {failed:?}");

    // A limiter built with a nonsense rate must still pass audio, not mute it.
    let mut lim = TruePeakLimiter::new(f64::INFINITY);
    let (mut l, mut r) = (vec![0.5f32; 512], vec![0.5f32; 512]);
    lim.process_in_place(&mut l, &mut r, 1.0);
    assert_eq!(l[511], 0.5);

    // What sizes memory by the rate refuses a nonsense one, without panicking or asking for a
    // workspace the size of the address space.
    for fs in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -48_000.0, 1e12] {
        for len in [
            core_workspace_len(fs),
            compressor_workspace_len(fs),
            fdn_workspace_len(fs),
        ] {
            assert!(len <= core_workspace_len(384_000.0), "{fs}: {len}");
        }
        let mut ws = vec![0.0; core_workspace_len(384_000.0)];
        assert!(AureliaCore::prepare(fs, &mut ws).is_none(), "{fs}");
        assert!(Compressor3::prepare(fs, &mut ws).is_none(), "{fs}");
        assert!(FdnReverb::prepare(fs, &mut ws).is_none(), "{fs}");
    }
}

#[test]
fn core_never_emits_what_a_live_node_poisons() {
    struct Poison;
    impl aurelia_core::LiveDspNode for Poison {
        fn set_sample_rate(&mut self, _: f64) {}
        fn reset(&mut self) {}
        fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
            left[0] = f32::NAN;
            right[1] = f32::INFINITY;
        }
    }
    let mut ws = vec![0.0; core_workspace_len(FS)];
    let mut core = AureliaCore::prepare(FS, &mut ws).unwrap();
    core.params.limiter_enabled = false;
    core.params.stages.set(Stage::Live, true);
    let (mut l, mut r) = program(64);
    core.process_f32_planar::<MicroFft, _>(&mut l, &mut r, None, Some(&mut Poison), &MicroFft);
    assert!(l.iter().chain(&r).all(|v| v.is_finite()));
}

#[test]
fn report_rounding_is_ties_to_even() {
    // ABNT NBR 5891: an exact half goes to the even digit.
    assert_eq!(
        format!("{:.2} {:.2} {:.0} {:.0}", 0.125, 0.375, 2.5, 3.5),
        "0.12 0.38 2 4"
    );
}
