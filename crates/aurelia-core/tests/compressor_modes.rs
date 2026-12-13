// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Verification suite for `Compressor3`:
//! - `TimeLr4`: 4th-order Linkwitz-Riley (24 dB/oct) + AP2 phase-aligned sum (`±0.001 dB`, 20 Hz–20 kHz).
//! - `SpectralTightWola`, `SpectralPseudoMr`, `SpectralDualRes`: `> 120 dB` unity reconstruction SNR
//!   across all 4 granularities, 4 sample rates, and arbitrary block sizes.
//! - Giannoulis 2012 log-domain ballistics with configurable `time constant` (0 ms instant vs 10 ms RMS).
//! - Dual-resolution HF transient selectivity, click-free crossover/mode transitions, and reset.

#![forbid(unsafe_code)]

use std::f64::consts::TAU;

use aurelia_core::{
    AureliaCore, BypassLiveNode, Compressor3, CompressorBand, Granularity, Stage, StageSet, TransformMode,
    compressor_workspace_len, core_workspace_len,
};
use rtconv_simd::fft::MicroFft;

const FS: f64 = 48_000.0;
const TIME_LR4: f32 = 0.0;
const TIGHT_WOLA: f32 = 1.0;
const PSEUDO_MR: f32 = 2.0;
const DUAL_RES: f32 = 3.0;

fn with_core<R>(fs: f64, f: impl FnOnce(&mut AureliaCore<'_>) -> R) -> R {
    let mut workspace = vec![0.0; core_workspace_len(fs)];
    let mut core = AureliaCore::prepare(fs, &mut workspace).unwrap();
    core.params.stages = StageSet::of(&[Stage::Compressor]);
    core.params.limiter_enabled = false;
    f(&mut core)
}

fn set(core: &mut AureliaCore<'_>, name: &str, value: f32) {
    let index = Stage::Compressor
        .param_index(name)
        .unwrap_or_else(|| panic!("no control {name}"));
    assert!(core.set_param(Stage::Compressor, index, value));
}

fn neutral(core: &mut AureliaCore<'_>) {
    for name in [
        "low ratio",
        "mid ratio",
        "high ratio",
        "low lift ratio",
        "mid lift ratio",
        "high lift ratio",
    ] {
        set(core, name, 1.0);
    }
}

fn run(core: &mut AureliaCore<'_>, left: &mut [f32], right: &mut [f32], block: usize) {
    for (l, r) in left.chunks_mut(block).zip(right.chunks_mut(block)) {
        core.process_f32_planar::<MicroFft, BypassLiveNode>(l, r, None, None, &MicroFft);
    }
}

fn sine(fs: f64, hz: f64, amplitude: f64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (amplitude * (TAU * hz * i as f64 / fs).sin()) as f32)
        .collect()
}

fn noise(seed_init: u32, len: usize) -> Vec<f32> {
    let mut state = seed_init;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state as i32) as f32 / i32::MAX as f32 * 0.4
        })
        .collect()
}

fn amplitude(signal: &[f32], hz: f64) -> f64 {
    let tail = &signal[signal.len() - 48_000..];
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &x) in tail.iter().enumerate() {
        let phase = TAU * hz * i as f64 / FS;
        re += f64::from(x) * phase.cos();
        im += f64::from(x) * phase.sin();
    }
    2.0 * (re * re + im * im).sqrt() / tail.len() as f64
}

fn db(ratio: f64) -> f64 {
    20.0 * ratio.max(1e-12).log10()
}

fn roughness(signal: &[f32]) -> f32 {
    signal
        .windows(3)
        .fold(0.0, |m, w| m.max((w[2] - 2.0 * w[1] + w[0]).abs()))
}

fn snr_db(reference: &[f32], measured: &[f32]) -> (f64, f64) {
    let mut sig_e = 0.0f64;
    let mut err_e = 0.0f64;
    let mut max_err = 0.0f64;
    let mut max_sig = 0.0f64;
    for (&r, &m) in reference.iter().zip(measured.iter()) {
        let d = f64::from(m) - f64::from(r);
        sig_e += f64::from(r) * f64::from(r);
        err_e += d * d;
        max_err = max_err.max(d.abs());
        max_sig = max_sig.max(f64::from(r).abs());
    }
    let snr = 10.0 * (sig_e / err_e.max(1e-30)).log10();
    let rel = max_err / max_sig.max(1e-12);
    (snr, rel)
}

#[test]
fn lr4_ap2_time_bank_is_flat_within_0_001_db_and_rolls_off_at_24_db_per_octave() {
    let probe_freqs = [
        20.0, 35.0, 60.0, 100.0, 150.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 12_000.0, 16_000.0, 20_000.0,
    ];
    for fs in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        let mut ws = vec![0.0; compressor_workspace_len(fs)];
        let mut comp = Compressor3::prepare(fs, &mut ws).unwrap();
        comp.set_crossovers(150.0, 4_000.0);
        // Unity sum magnitude across 20 Hz..20 kHz must stay within ±0.001 dB.
        for f in probe_freqs {
            let [low, mid, high] = comp.time_lr4_band_responses_at(f);
            let sum_re = low.0 + mid.0 + high.0;
            let sum_im = low.1 + mid.1 + high.1;
            let mag_db = db(sum_re.hypot(sum_im));
            assert!(
                mag_db.abs() < 1e-3,
                "LR4+AP2 sum deviation at {fs} Hz / {f} Hz: {mag_db:+.6} dB"
            );
        }
        // Check 24 dB/oct stopband slope on low band (600 Hz -> 1200 Hz) and high band (1000 Hz -> 500 Hz).
        let low_600 = db({
            let r = comp.time_lr4_band_responses_at(600.0)[0];
            r.0.hypot(r.1)
        });
        let low_1200 = db({
            let r = comp.time_lr4_band_responses_at(1_200.0)[0];
            r.0.hypot(r.1)
        });
        let low_slope = low_600 - low_1200;
        assert!(
            (low_slope - 24.0).abs() < 1.2,
            "LR4 low stopband slope at {fs} Hz: {low_slope:.2} dB/oct"
        );
        let high_1000 = db({
            let r = comp.time_lr4_band_responses_at(1_000.0)[2];
            r.0.hypot(r.1)
        });
        let high_500 = db({
            let r = comp.time_lr4_band_responses_at(500.0)[2];
            r.0.hypot(r.1)
        });
        let high_slope = high_1000 - high_500;
        assert!(
            (high_slope - 24.0).abs() < 1.5,
            "LR4 high stopband slope at {fs} Hz: {high_slope:.2} dB/oct"
        );
    }

    // Time-domain streaming verification at 48 kHz: unity gain steady sine within ±0.001 dB.
    for hz in [50.0, 150.0, 1_000.0, 4_000.0, 12_000.0] {
        let out_db = with_core(FS, |core| {
            neutral(core);
            set(core, "transform", TIME_LR4);
            let mut l = sine(FS, hz, 0.25, 72_000);
            let mut r = l.clone();
            run(core, &mut l, &mut r, 256);
            db(amplitude(&l, hz) / 0.25)
        });
        assert!(out_db.abs() < 1e-3, "LR4+AP2 streamed sine at {hz} Hz: {out_db:+.6} dB");
    }
}

#[test]
fn all_spectral_modes_and_granularities_reconstruct_above_120_db_snr() {
    let modes = [
        TransformMode::SpectralTightWola,
        TransformMode::SpectralPseudoMr,
        TransformMode::SpectralDualRes,
    ];
    let grans = [
        Granularity::G512,
        Granularity::G1024,
        Granularity::G2048,
        Granularity::G4096,
    ];
    let unity = CompressorBand {
        ratio: 1.0,
        lift_ratio: 1.0,
        makeup_db: 0.0,
        ..CompressorBand::default()
    };

    // Matrix 1: all 3 spectral modes x all 4 granularities at 48 kHz.
    let src_48 = noise(7, 16_384);
    for mode in modes {
        for gran in grans {
            let mut ws = vec![0.0; compressor_workspace_len(FS)];
            let mut comp = Compressor3::prepare(FS, &mut ws).unwrap();
            for b in 0..3 {
                comp.set_band(b, unity);
            }
            comp.set_transform(mode);
            comp.set_granularity(gran);
            let expected_lat = gran.base_len();
            assert_eq!(comp.target_latency_samples(), expected_lat);
            let (mut l, mut r) = (src_48.clone(), src_48.clone());
            for (cl, cr) in l.chunks_mut(192).zip(r.chunks_mut(192)) {
                comp.process_in_place_with_fft(&MicroFft, cl, cr);
            }
            assert_eq!(comp.latency_samples(), expected_lat);
            let (snr, rel) = snr_db(&src_48[..src_48.len() - expected_lat], &l[expected_lat..]);
            println!("48kHz {mode:?} {gran:?} (lat {expected_lat}): SNR={snr:.2} dB, rel={rel:.2e}");
            assert!(
                snr > 120.0 && rel < 1e-6,
                "48kHz {mode:?} {gran:?}: SNR={snr:.2} dB, rel={rel:.2e}"
            );
            assert_eq!(l, r);
        }
    }

    // Matrix 2: all 4 sample rates (44.1 / 48 / 96 / 192 kHz) x all 3 spectral modes (G512 & G2048).
    for (fs, scale) in [(44_100.0, 1usize), (48_000.0, 1), (96_000.0, 2), (192_000.0, 4)] {
        for gran in [Granularity::G512, Granularity::G2048] {
            let lat = (gran.base_len() * scale).min(16_384);
            let src = noise(11, lat * 2 + 1_024);
            for mode in modes {
                let mut ws = vec![0.0; compressor_workspace_len(fs)];
                let mut comp = Compressor3::prepare(fs, &mut ws).unwrap();
                for b in 0..3 {
                    comp.set_band(b, unity);
                }
                comp.set_transform(mode);
                comp.set_granularity(gran);
                let (mut l, mut r) = (src.clone(), src.clone());
                for (cl, cr) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
                    comp.process_in_place_with_fft(&MicroFft, cl, cr);
                }
                assert_eq!(comp.latency_samples(), lat);
                let (snr, rel) = snr_db(&src[..src.len() - lat], &l[lat..]);
                assert!(
                    snr > 120.0 && rel < 1e-6,
                    "{fs} Hz {mode:?} {gran:?}: SNR={snr:.2} dB, rel={rel:.2e}"
                );
            }
        }
    }

    // Matrix 3: block-size invariance across [1, 64, 192, 256, 512] for all 3 spectral modes.
    let src_blk = noise(19, 4_096);
    for mode in modes {
        let render = |block: usize| {
            let mut ws = vec![0.0; compressor_workspace_len(FS)];
            let mut comp = Compressor3::prepare(FS, &mut ws).unwrap();
            for b in 0..3 {
                comp.set_band(b, unity);
            }
            comp.set_transform(mode);
            comp.set_granularity(Granularity::G512);
            let (mut l, mut r) = (src_blk.clone(), src_blk.clone());
            for (cl, cr) in l.chunks_mut(block).zip(r.chunks_mut(block)) {
                comp.process_in_place_with_fft(&MicroFft, cl, cr);
            }
            (l, r)
        };
        let reference = render(512);
        let (snr, rel) = snr_db(&src_blk[..src_blk.len() - 512], &reference.0[512..]);
        assert!(snr > 120.0 && rel < 1e-6, "{mode:?} block 512: SNR={snr:.2} dB");
        for block in [1, 64, 192, 256] {
            assert_eq!(render(block), reference, "{mode:?} block {block} differed");
        }
    }
}

#[test]
fn time_constant_zero_preserves_fast_0_5_ms_attack() {
    let measure_after_0_5_ms = |time_constant_ms: f32| -> f32 {
        let mut ws = vec![0.0; compressor_workspace_len(FS)];
        let mut comp = Compressor3::prepare(FS, &mut ws).unwrap();
        comp.set_transform(TransformMode::TimeLr4);
        comp.set_times(0.5, 150.0);
        comp.set_time_constant_ms(time_constant_ms);
        let band = CompressorBand {
            threshold_db: -24.0,
            ratio: 4.0,
            lift_ratio: 1.0,
            ..CompressorBand::default()
        };
        for b in 0..3 {
            comp.set_band(b, band);
        }
        // Full-scale DC step enters the low band (LR4_LP(150Hz) -> AP2(4000Hz) -> steady 1.0),
        // or a 1 kHz burst into the mid band. Let's drive a 10 kHz burst into high band so LR4
        // settles in < 0.1 ms, then check high-band gain after 0.5 ms (24 samples) + 0.5 ms settle.
        // Better: drive a 12 kHz 0 dBFS stereo sine where LR4_HP(4 kHz) settles within ~4 samples.
        let n = 32; // 0.67 ms total (including ~8 samples LR4_HP settle)
        let mut l = sine(FS, 12_000.0, 1.0, n);
        let mut r = l.clone();
        comp.process_in_place_with_fft(&MicroFft, &mut l, &mut r);
        comp.gain_db(2)
    };
    let fast_gr = measure_after_0_5_ms(0.0);
    let rms_gr = measure_after_0_5_ms(10.0);
    // At 0 dBFS, -24 dB threshold, 4:1 -> static target = -18 dB.
    // With time_constant = 0 ms, after ~0.5 ms it must already have passed half of target (< -9 dB),
    // and react markedly faster than time_constant = 10 ms RMS pre-smoothing!
    assert!(
        fast_gr < -9.0 && fast_gr < rms_gr - 4.0,
        "instant GR={fast_gr:.2} dB vs 10 ms RMS GR={rms_gr:.2} dB"
    );
}

#[test]
fn dual_res_reacts_faster_to_hf_transients_than_tight_wola() {
    let measure_hf_gr = |mode: TransformMode| -> f32 {
        let mut ws = vec![0.0; compressor_workspace_len(FS)];
        let mut comp = Compressor3::prepare(FS, &mut ws).unwrap();
        comp.set_transform(mode);
        comp.set_granularity(Granularity::G2048); // N_long = 2048 (hop 512), N_short = 512 (hop 128)
        comp.set_times(0.5, 150.0);
        comp.set_time_constant_ms(0.0);
        let band = CompressorBand {
            threshold_db: -24.0,
            ratio: 8.0,
            lift_ratio: 1.0,
            ..CompressorBand::default()
        };
        for b in 0..3 {
            comp.set_band(b, band);
        }
        // 2048 samples of silence, then a 300-sample (~6.25 ms) 10 kHz transient burst.
        let mut l = vec![0.0f32; 2_304];
        for (i, s) in l[2_048..].iter_mut().enumerate() {
            *s = (0.8 * (TAU * 10_000.0 * i as f64 / FS).sin()) as f32;
        }
        let mut r = l.clone();
        comp.process_in_place_with_fft(&MicroFft, &mut l, &mut r);
        comp.gain_db(2)
    };
    let dual_gr = measure_hf_gr(TransformMode::SpectralDualRes);
    let wola_gr = measure_hf_gr(TransformMode::SpectralTightWola);
    // In the first 256 samples after onset, DualRes (hop=128) has already updated 2 short hops
    // while TightWola (hop=512) has not even completed one hop yet!
    assert!(
        dual_gr < -8.0 && dual_gr < wola_gr - 6.0,
        "DualRes HF GR={dual_gr:.2} dB vs TightWola HF GR={wola_gr:.2} dB"
    );
}

#[test]
fn all_four_modes_hit_calibrated_aes17_steady_compression() {
    for mode in [TIME_LR4, TIGHT_WOLA, PSEUDO_MR, DUAL_RES] {
        for (band, hz) in [(0, 40.0), (1, 1_000.0), (2, 12_000.0)] {
            let (out_db, gain_db) = with_core(FS, |core| {
                set(core, "transform", mode);
                set(core, "time constant", 10.0);
                for name in ["low", "mid", "high"] {
                    set(core, &format!("{name} lift ratio"), 1.0);
                    set(core, &format!("{name} threshold"), -24.0);
                    set(core, &format!("{name} ratio"), 4.0);
                }
                let mut l = sine(FS, hz, 0.5, 96_000);
                let mut r = l.clone();
                run(core, &mut l, &mut r, 256);
                (db(amplitude(&l, hz) / 0.5), core.compressor.gain_db(band))
            });
            // -6 dBFS sine against -24 dB threshold at 4:1 -> -13.5 dB.
            assert!(
                (out_db + 13.5).abs() < 0.5 && (gain_db + 13.5).abs() < 0.5,
                "mode {mode}, {hz} Hz: out={out_db:.2} dB, meter={gain_db:.2} dB"
            );
        }
    }
}

#[test]
fn moving_crossovers_and_switching_transform_or_granularity_do_not_click() {
    for mode in [TIME_LR4, TIGHT_WOLA, PSEUDO_MR, DUAL_RES] {
        with_core(FS, |core| {
            neutral(core);
            set(core, "transform", mode);
            set(core, "mid makeup", 12.0);
            let mut l = sine(FS, 500.0, 0.2, 144_000);
            let mut r = l.clone();
            run(core, &mut l[..60_007], &mut r[..60_007], 64);
            set(core, "low crossover", 1_000.0);
            run(core, &mut l[60_007..], &mut r[60_007..], 64);
            let before = roughness(&l[50_000..60_000]);
            let during = roughness(&l[60_000..70_000]);
            assert!(
                during < 1.5 * before,
                "mode {mode}: crossover roughness {during} vs {before}"
            );
            let (was, is) = (amplitude(&l[..60_000], 500.0), amplitude(&l, 500.0));
            assert!(is < 0.6 * was, "mode {mode}: {was} -> {is}");
        });
    }

    // Pending/adopt across transform and granularity changes updates latency cleanly.
    with_core(FS, |core| {
        neutral(core);
        let input = sine(FS, 375.0, 0.2, 48_000);
        let (mut l, mut r) = (input.clone(), input.clone());
        for (from, to, mode, gran, expected_comp_lat) in [
            (0, 8_000, TIME_LR4, 2.0, 0),
            (8_000, 18_000, TIGHT_WOLA, 0.0, 512),
            (18_000, 28_000, DUAL_RES, 1.0, 1_024),
            (28_000, 38_000, PSEUDO_MR, 2.0, 2_048),
            (38_000, 48_000, TIME_LR4, 2.0, 0),
        ] {
            set(core, "transform", mode);
            set(core, "granularity", gran);
            run(core, &mut l[from..to], &mut r[from..to], 64);
            assert_eq!(core.compressor.latency_samples(), expected_comp_lat);
        }
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
    });
}

#[test]
fn reset_forgets_spectral_and_dual_res_history() {
    for mode in [TIME_LR4, TIGHT_WOLA, PSEUDO_MR, DUAL_RES] {
        with_core(FS, |core| {
            set(core, "transform", mode);
            let tone = sine(FS, 440.0, 0.4, 4_096);
            let (mut first, mut r1) = (tone.clone(), tone.clone());
            run(core, &mut first, &mut r1, 64);
            core.reset();
            let (mut again, mut r2) = (tone.clone(), tone.clone());
            run(core, &mut again, &mut r2, 64);
            assert_eq!(first, again, "mode {mode} reset mismatch");
        });
    }
}
