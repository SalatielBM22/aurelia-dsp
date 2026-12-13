// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Verification suite & ARM64 NEON real-time benchmark for **AureliaDSP**.

#![forbid(unsafe_code)]

use std::time::Instant;

use aurelia_core::{
    AureliaCore, Bs2bPreset, Compressor3, CoreParams, DEFAULT_HEAD_LEN, EqBand, EqMode, FilterFamily, FilterOrder,
    HybridNupcConvolver, ParametricEqBank, Stage, StageSet, TruePeakLimiter, core_workspace_len, db_to_lin,
};
use aurelia_host::{
    ArbitraryPhaseSpec, AtomicCoreParams, FaustBackend, FaustLiveNode, FirWindow, TimeLessFftBackend,
    analytical_dht_fft_len, design_eq_arbitrary_phase_fir, design_eq_linear_phase_fir, design_eq_minimum_phase_fir,
    design_eq_wls_fir,
};
use rtconv_simd::fft::Backend as SimdBackend;

fn measure_sine_gain_db(mut process: impl FnMut(&mut [f32], &mut [f32]), fs: f64, freq: f64) -> f64 {
    let n = 8192usize;
    let mut l: Vec<f32> = (0..n)
        .map(|i| (2.0 * core::f64::consts::PI * freq * (i as f64) / fs).sin() as f32)
        .collect();
    let mut r = l.clone();
    process(&mut l, &mut r);
    let half = &l[n / 2..];
    let rms = (half.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (half.len() as f64)).sqrt();
    20.0 * (rms / core::f64::consts::FRAC_1_SQRT_2).max(1e-12).log10()
}

fn main() {
    let fs = 48_000.0;
    println!("=== AureliaDSP Verification & ARM64 NEON Benchmark ===");

    let mut lim = TruePeakLimiter::new(fs);
    lim.configure(fs, -1.0, 50.0, 3.0);
    let n = 8192;
    let mut tp_l: Vec<f32> = (0..n)
        .map(|i| {
            let phase = (i as f32) * core::f32::consts::FRAC_PI_2 + core::f32::consts::FRAC_PI_4;
            1.4 * phase.sin()
        })
        .collect();
    let mut tp_r = tp_l.clone();
    let in_tp_db = TruePeakLimiter::measure_true_peak_db(&tp_l);
    lim.process_in_place(&mut tp_l, &mut tp_r, 1.0);
    let out_tp_db = TruePeakLimiter::measure_true_peak_db(&tp_l[lim.latency_samples()..]);
    println!(
        "[PASS] TruePeakLimiter (ITU-R BS.1770-5 4x): in={:+.2} dBTP -> out={:+.2} dBTP (lat {} smp)",
        in_tp_db,
        out_tp_db,
        lim.latency_samples(),
    );
    assert!(out_tp_db <= -0.95);

    let eq_bands = [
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
            mode: EqMode::HighShelf,
            family: FilterFamily::Butterworth,
            freq_hz: 8000.0,
            q: 0.707,
            gain_db: 3.0,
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
    ];

    let mut iir_eq = ParametricEqBank::new();
    let used_sos = iir_eq.configure_bands(fs, &eq_bands);
    let g_100 = measure_sine_gain_db(
        |l, r| {
            iir_eq.reset();
            iir_eq.process_in_place(l, r);
        },
        fs,
        100.0,
    );
    let g_1k = measure_sine_gain_db(
        |l, r| {
            iir_eq.reset();
            iir_eq.process_in_place(l, r);
        },
        fs,
        1000.0,
    );
    let g_12k = measure_sine_gain_db(
        |l, r| {
            iir_eq.reset();
            iir_eq.process_in_place(l, r);
        },
        fs,
        12_000.0,
    );
    println!(
        "[PASS] AureliaEq ZeroLatencyIir (BW Order12 HPF@200Hz + Peak + HighShelf + RBJ Allpass, {} SOS): 100Hz={:+.2} dB, 1kHz={:+.2} dB, 12kHz={:+.2} dB",
        used_sos, g_100, g_1k, g_12k
    );
    assert!(g_100 < -65.0);
    assert!((g_1k - 4.0).abs() < 0.35);

    let mut lr_lp = ParametricEqBank::new();
    let mut lr_hp = ParametricEqBank::new();
    lr_lp.configure_bands(
        fs,
        &[EqBand {
            enabled: true,
            mode: EqMode::Lowpass,
            family: FilterFamily::LinkwitzRiley,
            freq_hz: 1000.0,
            q: 0.707,
            gain_db: 0.0,
            order: FilterOrder::Order4,
        }],
    );
    lr_hp.configure_bands(
        fs,
        &[EqBand {
            enabled: true,
            mode: EqMode::Highpass,
            family: FilterFamily::LinkwitzRiley,
            freq_hz: 1000.0,
            q: 0.707,
            gain_db: 0.0,
            order: FilterOrder::Order4,
        }],
    );
    let (lr_lp_re, lr_lp_im) = lr_lp.combined_response_at(fs, 1000.0);
    let (lr_hp_re, lr_hp_im) = lr_hp.combined_response_at(fs, 1000.0);
    let sum_mag_db = 20.0 * ((lr_lp_re + lr_hp_re).hypot(lr_lp_im + lr_hp_im)).log10();
    let lp_at_fc_db = 20.0 * lr_lp_re.hypot(lr_lp_im).log10();
    println!(
        "[PASS] Linkwitz-Riley LR4 Crossover @1kHz: LP(fc)={:+.2} dB, |LP+HP|(fc)={:+.4} dB",
        lp_at_fc_db, sum_mag_db
    );
    assert!(sum_mag_db.abs() < 0.02);

    let wls_ir = design_eq_wls_fir(fs, &eq_bands, 127).expect("WLS QR failed");
    let wls_asym = (0..wls_ir.len() / 2)
        .map(|k| (wls_ir[k] - wls_ir[wls_ir.len() - 1 - k]).abs())
        .fold(0.0f32, f32::max);
    assert!(wls_asym < 1e-6);
    println!(
        "[PASS] AureliaEq WLS Householder QR (127 taps): max_asym={:.2e}",
        wls_asym
    );

    let win = FirWindow::power_kaiser(10.0, 1.25);
    let lp_ir = design_eq_linear_phase_fir(fs, &eq_bands, 2047, win);
    let lp_asym = (0..lp_ir.len() / 2)
        .map(|k| (lp_ir[k] - lp_ir[lp_ir.len() - 1 - k]).abs())
        .fold(0.0f32, f32::max);
    assert!(lp_asym < 1e-6);
    println!(
        "[PASS] AureliaEq LinearPhaseFir (Power-Kaiser beta=10, gamma=1.25, {} taps): max_asym={:.2e}",
        lp_ir.len(),
        lp_asym
    );

    let mp_ir = design_eq_minimum_phase_fir(fs, &eq_bands, 2048, win);
    let total_e: f64 = mp_ir.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let head_e: f64 = mp_ir[..512].iter().map(|&x| (x as f64) * (x as f64)).sum();
    let head_pct = 100.0 * head_e / total_e.max(1e-18);
    assert!(head_pct > 99.0);
    println!(
        "[PASS] AureliaEq MinimumPhaseFir (f64 DHilbT N_fft={}, {} taps): first 512 taps energy={:.2}%",
        analytical_dht_fft_len(2048),
        mp_ir.len(),
        head_pct
    );

    let arb_spec = ArbitraryPhaseSpec::low_min_high_linear(2047, 200.0);
    let arb_ir = design_eq_arbitrary_phase_fir(fs, &eq_bands, 2047, arb_spec, None, win);
    assert!(arb_ir.iter().all(|v| v.is_finite()));
    println!(
        "[PASS] AureliaEq ArbitraryPhaseFir (min-phase <200Hz -> linear-phase >200Hz, {} taps): finite & ready",
        arb_ir.len()
    );

    let fft_l = TimeLessFftBackend::new();
    let fft_r = TimeLessFftBackend::new();

    let req = HybridNupcConvolver::memory_requirements(arb_ir.len(), DEFAULT_HEAD_LEN, 256, &fft_l).unwrap();
    let mut conv_ws_l = vec![0.0f32; req.total_f32];
    let mut conv_ws_r = vec![0.0f32; req.total_f32];
    let backend = SimdBackend::detect_or_baseline();
    let mut conv_l =
        HybridNupcConvolver::prepare(&arb_ir, DEFAULT_HEAD_LEN, 256, &mut conv_ws_l, backend, fft_l).unwrap();
    let mut conv_r =
        HybridNupcConvolver::prepare(&arb_ir, DEFAULT_HEAD_LEN, 256, &mut conv_ws_r, backend, fft_r).unwrap();

    let faust_src = r#"
        drive = hslider("drive", 1.5, 0.5, 6.0, 0.01);
        tone  = hslider("tone", 0.25, 0.01, 0.99, 0.01);
        gain  = hslider("gain", 0.85, 0.0, 2.0, 0.01);
        lp = *(tone) : + ~ *(1.0 - tone);
        sat(x) = ((2.0 / 3.14159265) * atan(x * drive)) : lp : *(gain);
        process = sat, sat;
    "#;
    let t_faust = Instant::now();
    let (mut faust_node, faust_backend_name) =
        match FaustLiveNode::from_source("aurelia_sat", faust_src, fs, 256, FaustBackend::Cranelift) {
            Ok(node) => (node, "Cranelift JIT"),
            Err(_) => (
                FaustLiveNode::from_source("aurelia_sat", faust_src, fs, 256, FaustBackend::Interp)
                    .expect("Faust Interp failed"),
                "Interp VM",
            ),
        };
    let faust_compile_ms = t_faust.elapsed().as_secs_f64() * 1000.0;
    faust_node.set_param("drive", 2.0).unwrap();
    faust_node.set_param("gain", 0.9).unwrap();
    println!(
        "[PASS] FaustLiveNode ({}): compiled in {:.2} ms, I/O = {}->{}",
        faust_backend_name,
        faust_compile_ms,
        faust_node.num_inputs(),
        faust_node.num_outputs(),
    );

    let mut rv_ws = vec![0.0f32; core_workspace_len(fs)];
    let mut core = AureliaCore::prepare(fs, &mut rv_ws).unwrap();
    core.analog.set_params(3.0, 0.35);
    core.eq.configure_bands(fs, &eq_bands);
    core.crossfeed.configure(fs, Bs2bPreset::JMeier);
    core.widener.configure(fs, 1.25, 120.0);
    core.reverb.set_params(1.6, 6000.0, 0.2);
    core.limiter.configure(fs, -1.0, 60.0, 2.5);

    let atomic_params = AtomicCoreParams::new(CoreParams {
        stages: StageSet::of(&Stage::ALL),
        leveler_enabled: true,
        limiter_enabled: true,
        dither_enabled: true,
        post_gain_lin: db_to_lin(1.5),
        ..CoreParams::default()
    });

    let block = 256usize;
    let iters = 48_000 / block;
    let mut l = vec![0.3f32; block];
    let mut r = vec![-0.3f32; block];
    let mut tmp_l = vec![0.0f32; block];
    let mut tmp_r = vec![0.0f32; block];

    let spectral_fft = TimeLessFftBackend::for_sizes(Compressor3::spectral_fft_sizes(fs));

    for _ in 0..8 {
        core.params = atomic_params.load();
        core.process_f32_planar(
            &mut l,
            &mut r,
            Some((&mut conv_l, &mut conv_r, &mut tmp_l, &mut tmp_r)),
            Some(&mut faust_node),
            &spectral_fft,
        );
    }

    let t0 = Instant::now();
    for _ in 0..iters {
        core.params = atomic_params.load();
        core.process_f32_planar(
            &mut l,
            &mut r,
            Some((&mut conv_l, &mut conv_r, &mut tmp_l, &mut tmp_r)),
            Some(&mut faust_node),
            &spectral_fft,
        );
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(l.iter().all(|v| v.is_finite()));
    assert!(r.iter().all(|v| v.is_finite()));
    println!(
        "[PASS] Full AureliaDSP Zero-Alloc Chain (AureliaEq + ArbitraryPhase Hybrid NUPC + Faust {} + TruePeak + FDN + Dither): {:.2} ms for 1.0s audio ({:.2}% CPU, {:.1}x RT)",
        faust_backend_name,
        ms,
        ms / 10.0,
        1000.0 / ms
    );
}
