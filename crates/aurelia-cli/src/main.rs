// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Verification suite & ARM64 NEON real-time benchmark for **AureliaDSP**.

#![forbid(unsafe_code)]

use std::time::Instant;

use aurelia_core::{
    AureliaCore, Bs2bPreset, CoreParams, DEFAULT_HEAD_LEN, FilterOrder, HybridNupcConvolver,
    ParametricEqBank, ProQBand, SvfMode, TruePeakLimiter, db_to_lin, fdn_workspace_len,
};
use aurelia_host::{
    AtomicCoreParams, FaustBackend, FaustLiveNode, FirWindow, ZldspFftBackend,
    design_proq_linear_phase_fir, design_proq_minimum_phase_fir,
};
use rtconv_simd::SimdBackend;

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
        "[PASS] TruePeakLimiter (-1.00 dBTP target): in = {:+.2} dBTP -> out = {:+.2} dBTP (latency {} smp, GR {:.2} dB)",
        in_tp_db,
        out_tp_db,
        lim.latency_samples(),
        lim.gain_reduction_db()
    );
    assert!(
        out_tp_db <= -0.95,
        "True-peak limiter exceeded ceiling: {:.2} dBTP",
        out_tp_db
    );

    let proq_bands = [
        ProQBand {
            enabled: true,
            mode: SvfMode::Highpass,
            freq_hz: 200.0,
            q: 0.707,
            gain_db: 0.0,
            order: FilterOrder::Order12,
        },
        ProQBand {
            enabled: true,
            mode: SvfMode::Peak,
            freq_hz: 1000.0,
            q: 1.4,
            gain_db: 4.0,
            order: FilterOrder::Order2,
        },
        ProQBand {
            enabled: true,
            mode: SvfMode::HighShelf,
            freq_hz: 8000.0,
            q: 0.707,
            gain_db: 3.0,
            order: FilterOrder::Order2,
        },
    ];

    let mut iir_eq = ParametricEqBank::new();
    let used_sos = iir_eq.configure_proq(fs, &proq_bands);
    let g_100 = measure_sine_gain_db(|l, r| { iir_eq.reset(); iir_eq.process_in_place(l, r); }, fs, 100.0);
    let g_1k = measure_sine_gain_db(|l, r| { iir_eq.reset(); iir_eq.process_in_place(l, r); }, fs, 1000.0);
    let g_12k = measure_sine_gain_db(|l, r| { iir_eq.reset(); iir_eq.process_in_place(l, r); }, fs, 12_000.0);
    println!(
        "[PASS] Pro-Q ZeroLatencyIir (Order12 72 dB/oct HPF @200Hz +4dB@1kHz +3dB@8kHz, {} SOS): 100Hz={:+.2} dB, 1kHz={:+.2} dB, 12kHz={:+.2} dB",
        used_sos, g_100, g_1k, g_12k
    );
    assert!(g_100 < -65.0, "12th-order HPF expected ~-72 dB at 1 octave below fc, got {:.2} dB", g_100);
    assert!((g_1k - 4.0).abs() < 0.35, "1 kHz bell expected +4 dB, got {:.2} dB", g_1k);

    let win = FirWindow::kaiser_from_attenuation_db(100.0);
    let lp_ir = design_proq_linear_phase_fir(fs, &proq_bands, 4095, win);
    let max_asym = (0..lp_ir.len() / 2)
        .map(|k| (lp_ir[k] - lp_ir[lp_ir.len() - 1 - k]).abs())
        .fold(0.0f32, f32::max);
    assert!(max_asym < 1e-6, "Linear-phase FIR not symmetric: max_asym={}", max_asym);
    println!(
        "[PASS] Pro-Q LinearPhaseFir (KFR Kaiser -100dB, {} taps): max_asymmetry = {:.2e}, group_delay = {} smp",
        lp_ir.len(),
        max_asym,
        lp_ir.len() / 2
    );

    let mp_ir = design_proq_minimum_phase_fir(fs, &proq_bands, 4096, win);
    let total_e: f64 = mp_ir.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let head_e: f64 = mp_ir[..512].iter().map(|&x| (x as f64) * (x as f64)).sum();
    let head_pct = 100.0 * head_e / total_e.max(1e-18);
    assert!(head_pct > 95.0, "Min-phase FIR energy not front-loaded: {:.2}%", head_pct);
    println!(
        "[PASS] Pro-Q MinimumPhaseFir (Cepstral DHT + half-Kaiser, {} taps): first 512 taps energy = {:.2}% (total E={:.4})",
        mp_ir.len(),
        head_pct,
        total_e
    );

    let fft_l = ZldspFftBackend::new();
    let fft_r = ZldspFftBackend::new();
    fft_l.prewarm_all();
    fft_r.prewarm_all();

    let req = HybridNupcConvolver::memory_requirements(mp_ir.len(), DEFAULT_HEAD_LEN, 256, &fft_l)
        .unwrap();
    let mut conv_ws_l = vec![0.0f32; req.total_f32];
    let mut conv_ws_r = vec![0.0f32; req.total_f32];
    let backend = SimdBackend::detect_or_baseline();
    let mut conv_l = HybridNupcConvolver::prepare(
        &mp_ir,
        DEFAULT_HEAD_LEN,
        256,
        &mut conv_ws_l,
        backend,
        fft_l,
    )
    .unwrap();
    let mut conv_r = HybridNupcConvolver::prepare(
        &mp_ir,
        DEFAULT_HEAD_LEN,
        256,
        &mut conv_ws_r,
        backend,
        fft_r,
    )
    .unwrap();

    let faust_src = r#"
        drive = hslider("drive", 1.5, 0.5, 6.0, 0.01);
        tone  = hslider("tone", 0.25, 0.01, 0.99, 0.01);
        gain  = hslider("gain", 0.85, 0.0, 2.0, 0.01);
        lp = *(tone) : + ~ *(1.0 - tone);
        sat(x) = ((2.0 / 3.14159265) * atan(x * drive)) : lp : *(gain);
        process = sat, sat;
    "#;
    let t_faust = Instant::now();
    let (mut faust_node, faust_backend_name) = match FaustLiveNode::from_source(
        "aurelia_sat",
        faust_src,
        fs,
        256,
        FaustBackend::Cranelift,
    ) {
        Ok(node) => (node, "Cranelift JIT"),
        Err(e) => {
            println!("[INFO] Faust Cranelift unavailable ({}), falling back to Interp VM", e);
            (
                FaustLiveNode::from_source("aurelia_sat", faust_src, fs, 256, FaustBackend::Interp)
                    .expect("Faust Interp backend failed"),
                "Interp VM",
            )
        }
    };
    let faust_compile_ms = t_faust.elapsed().as_secs_f64() * 1000.0;
    faust_node.set_param("drive", 2.0).unwrap();
    faust_node.set_param("gain", 0.9).unwrap();
    println!(
        "[PASS] FaustLiveNode ({}): compiled in {:.2} ms, I/O = {}->{}, params = {:?}",
        faust_backend_name,
        faust_compile_ms,
        faust_node.num_inputs(),
        faust_node.num_outputs(),
        faust_node.params().map(|p| p.label.as_str()).collect::<Vec<_>>()
    );

    let mut rv_ws = vec![0.0f32; fdn_workspace_len(fs)];
    let mut core = AureliaCore::prepare(fs, &mut rv_ws).unwrap();
    core.analog.set_params(3.0, 0.35);
    core.eq.configure_proq(fs, &proq_bands);
    core.crossfeed.configure(fs, Bs2bPreset::JMeier);
    core.widener.configure(fs, 1.25, 120.0);
    core.reverb.set_params(1.6, 6000.0, 0.2);
    core.limiter.configure(fs, -1.0, 60.0, 2.5);

    let atomic_params = AtomicCoreParams::new(CoreParams {
        analog_enabled: true,
        eq_enabled: true,
        convolver_enabled: true,
        live_enabled: true,
        crossfeed_enabled: true,
        widener_enabled: true,
        reverb_enabled: true,
        limiter_enabled: true,
        dither_enabled: true,
        post_gain_lin: db_to_lin(1.5),
    });

    let block = 256usize;
    let iters = 48_000 / block;
    let mut l = vec![0.3f32; block];
    let mut r = vec![-0.3f32; block];
    let mut tmp_l = vec![0.0f32; block];
    let mut tmp_r = vec![0.0f32; block];

    for _ in 0..8 {
        core.params = atomic_params.load();
        core.process_f32_planar(
            &mut l,
            &mut r,
            Some((&mut conv_l, &mut conv_r, &mut tmp_l, &mut tmp_r)),
            Some(&mut faust_node),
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
        );
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(l.iter().all(|v| v.is_finite()));
    assert!(r.iter().all(|v| v.is_finite()));
    println!(
        "[PASS] Full AureliaDSP Zero-Alloc Chain (Pro-Q Order12 + 4096-tap Hybrid NUPC + Faust {} + BS2B + Widener + FDN + TruePeak + Dither): {:.2} ms for 1.0s audio ({:.2}% CPU, {:.1}x RT)",
        faust_backend_name,
        ms,
        ms / 10.0,
        1000.0 / ms
    );
}
