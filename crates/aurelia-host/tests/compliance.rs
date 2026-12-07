// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Host side of the battery: FFT backend and partitioned convolution against `f64` oracles,
//! minimum-phase spectral factorization, GraphicEQ synthesis, parameter publishing and Faust.

#![forbid(unsafe_code)]

use core::f64::consts::TAU;

use aurelia_core::{ChainOrder, CoreParams, HybridNupcConvolver, LiveDspNode};
use aurelia_host::{
    AtomicCoreParams, FaustBackend, FaustLiveNode, RtFftBackend, design_minimum_phase_fir,
    parse_graphic_eq, spectral_factorize_minphase,
};
use rtconv_simd::{FftBackend, FftSize, SimdBackend};

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 8_388_608.0) - 1.0
        })
        .collect()
}

fn db(ratio: f64) -> f64 {
    10.0 * ratio.max(1e-300).log10()
}

#[test]
fn fft_backend_matches_an_f64_dft_at_every_size() {
    let backend = RtFftBackend::new();
    for size in FftSize::ALL {
        let n = size.len();
        let bins = size.spectrum_bins();
        let x = noise(n, 3);
        let (mut re, mut im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
        let mut scratch = vec![0.0f32; backend.scratch_len_f32(size)];
        backend.rfft_forward(size, &x, &mut re, &mut im, &mut scratch).unwrap();

        let table: Vec<(f64, f64)> = (0..n).map(|i| (TAU * i as f64 / n as f64).sin_cos()).collect();
        let (mut error, mut power) = (0.0, 0.0);
        for k in 0..bins {
            let (mut a, mut b) = (0.0f64, 0.0f64);
            for (i, &v) in x.iter().enumerate() {
                let (s, c) = table[(k * i) % n];
                a += f64::from(v) * c;
                b -= f64::from(v) * s;
            }
            error += (f64::from(re[k]) - a).powi(2) + (f64::from(im[k]) - b).powi(2);
            power += a * a + b * b;
        }

        let mut back = vec![0.0f32; n];
        backend.rfft_inverse(size, &re, &im, &mut back, &mut scratch).unwrap();
        let round: f64 = x.iter().zip(&back).map(|(a, b)| f64::from(a - b).powi(2)).sum();
        let energy: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum();
        let (forward, roundtrip) = (db(error / power), db(round / energy));
        println!("rtfft N={n}: forward {forward:.1} dB, roundtrip {roundtrip:.1} dB relative error");
        assert!(forward < -130.0 && roundtrip < -125.0, "N={n}: {forward:.1}/{roundtrip:.1} dB");
    }
}

#[test]
fn staged_matches_monolithic_through_the_adapter() {
    let fft = RtFftBackend::new();
    assert!(fft.supports_staged_fft());
    let relative = |a: &[f32], b: &[f32]| {
        let error: f64 = a.iter().zip(b).map(|(&x, &y)| f64::from(x - y).powi(2)).sum();
        let power: f64 = a.iter().map(|&x| f64::from(x).powi(2)).sum();
        db(error / power)
    };
    for size in FftSize::ALL {
        let (n, bins) = (size.len(), size.spectrum_bins());
        let x = noise(n, 11);
        let mut scratch = vec![0.0f32; fft.scratch_len_f32(size)];
        let (mut re, mut im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
        fft.rfft_forward(size, &x, &mut re, &mut im, &mut scratch).unwrap();
        let (mut sre, mut sim) = (vec![0.0f32; bins], vec![0.0f32; bins]);
        for step in 0..fft.staged_forward_steps(size) {
            fft.rfft_forward_step(size, step, &x, &mut sre, &mut sim, &mut scratch).unwrap();
        }
        let forward = relative(&re, &sre).max(relative(&im, &sim));

        let (mut y, mut sy) = (vec![0.0f32; n], vec![0.0f32; n]);
        fft.rfft_inverse(size, &re, &im, &mut y, &mut scratch).unwrap();
        for step in 0..fft.staged_inverse_steps(size) {
            fft.rfft_inverse_step(size, step, &mut sre, &mut sim, &mut sy, &mut scratch).unwrap();
        }
        let inverse = relative(&y, &sy);
        println!("staged vs monolithic N={n}: forward {forward:.1} dB, inverse {inverse:.1} dB");
        assert!(forward < -120.0 && inverse < -120.0, "N={n}");
    }
}

#[test]
fn rtfft_convolver_matches_f64_direct_convolution() {
    let x = noise(24_576, 7);
    for len in [65usize, 4097, 20_000] {
        let ir: Vec<f32> = noise(len, 99)
            .iter()
            .enumerate()
            .map(|(i, v)| 0.05 * v * (-(i as f32) / (len as f32 / 4.0)).exp())
            .collect();
        let oracle: Vec<f64> = (0..x.len())
            .map(|n| ir.iter().take(n + 1).enumerate().map(|(k, &h)| f64::from(h) * f64::from(x[n - k])).sum())
            .collect();
        for block in [1usize, 64, 480, 4096] {
            let fft = RtFftBackend::new();
            let req = HybridNupcConvolver::memory_requirements(len, 64, 4096, &fft).unwrap();
            let mut ws = vec![0.0; req.total_f32];
            let mut c =
                HybridNupcConvolver::prepare(&ir, 64, 4096, &mut ws, SimdBackend::detect_or_baseline(), fft)
                    .unwrap();
            let mut y = vec![0.0f32; x.len()];
            for (a, b) in x.chunks(block).zip(y.chunks_mut(block)) {
                c.process_block(a, b).unwrap();
            }
            let error: f64 = y.iter().zip(&oracle).map(|(&a, &b)| (f64::from(a) - b).powi(2)).sum();
            let power: f64 = oracle.iter().map(|b| b * b).sum();
            let snr = -db(error / power);
            println!("NUPC + rtfft, IR {len}, block {block}: {snr:.1} dB SNR");
            assert!(snr > 120.0, "IR {len} block {block}: {snr:.1} dB");
        }
    }
}

// ---------------------------------------------------------------- spectral factorization

fn autocorrelation(h: &[f64]) -> Vec<f64> {
    (0..h.len()).map(|k| h.iter().zip(&h[k..]).map(|(a, b)| a * b).sum()).collect()
}

/// Multiplies out second-order factors with the zero pair `radius * exp(+-j angle)`.
fn from_zero_pairs(pairs: &[(f64, f64)]) -> Vec<f64> {
    pairs.iter().fold(vec![1.0], |h, &(radius, angle)| {
        let f = [1.0, -2.0 * radius * angle.cos(), radius * radius];
        let mut out = vec![0.0; h.len() + 2];
        for (i, a) in h.iter().enumerate() {
            for (j, b) in f.iter().enumerate() {
                out[i + j] += a * b;
            }
        }
        out
    })
}

fn worst_residual(h: &[f64], r: &[f64]) -> f64 {
    autocorrelation(h).iter().zip(r).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / r[0]
}

/// Schur-Cohn step-down: every reflection coefficient below one means all zeros are inside.
fn is_minimum_phase(h: &[f64]) -> bool {
    let mut a: Vec<f64> = h.iter().map(|v| v / h[0]).collect();
    while a.len() > 1 {
        let k = a[a.len() - 1];
        if k.abs() >= 1.0 {
            return false;
        }
        let m = a.len() - 1;
        a = (0..m).map(|i| (a[i] - k * a[m - i]) / (1.0 - k * k)).collect();
    }
    true
}

#[test]
fn spectral_factorization_recovers_random_minimum_phase_filters() {
    let u: Vec<f64> = noise(4096, 17).iter().map(|&v| (f64::from(v) + 1.0) / 2.0).collect();
    let mut draws = u.iter().copied().cycle();
    let (mut worst_h, mut worst_r) = (0.0f64, 0.0f64);
    for trial in 0..200 {
        let pairs: Vec<(f64, f64)> = (0..1 + trial % 6)
            .map(|_| (0.9 * draws.next().unwrap(), TAU / 2.0 * draws.next().unwrap()))
            .collect();
        let h = from_zero_pairs(&pairs);
        let r = autocorrelation(&h);
        let (est, _) = spectral_factorize_minphase(&r, 60).expect("factorable input");
        assert!(is_minimum_phase(&est), "trial {trial} not minimum phase");
        worst_r = worst_r.max(worst_residual(&est, &r));
        worst_h = worst_h.max(h.iter().zip(&est).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())));
    }
    println!("spectral factorization, 200 filters up to order 12: coefficient error {worst_h:.1e}, residual {worst_r:.1e}");
    assert!(worst_r < 1e-12 && worst_h < 1e-6);
}

#[test]
fn spectral_factorization_reaches_machine_precision_once_lifted() {
    // Zeros on the unit circle make R only positive semi-definite; Olivier & Barnard (2022,
    // doi:10.1049/sil2.12166) show the Orchard-Willson equations are exactly solvable after the
    // centre tap is lifted to make it positive definite.
    let h = from_zero_pairs(&[(1.0, 2.0), (1.0, 2.6), (0.5, 0.4)]);
    let mut r = autocorrelation(&h);
    r[0] += 1e-4 * r[0];
    let (est, reported) = spectral_factorize_minphase(&r, 60).expect("positive definite input");
    let residual = worst_residual(&est, &r);
    println!("lifted double zeros: residual {residual:.1e} (reported {reported:.1e})");
    assert!(residual < 1e-13 && is_minimum_phase(&est));
}

#[test]
fn spectral_factorization_rejects_what_has_no_factor() {
    // R(w) = 1 + 1.8 cos w is negative near Nyquist: no real filter has this autocorrelation.
    assert_eq!(spectral_factorize_minphase(&[1.0, 0.9], 60), None);
    assert_eq!(spectral_factorize_minphase(&[1.0, f64::NAN], 60), None);
    // Too few iterations to converge must not pass for a result.
    let r = autocorrelation(&from_zero_pairs(&[(0.99, 0.3), (0.99, 0.35), (0.99, 0.4)]));
    if let Some((est, _)) = spectral_factorize_minphase(&r, 1) {
        assert!(worst_residual(&est, &r) < 1e-8, "unconverged factor returned");
    }
}

// ---------------------------------------------------------------- GraphicEQ, parameters, Faust

#[test]
fn graphic_eq_minimum_phase_fir_follows_its_nodes() {
    const FS: f32 = 48_000.0;
    let nodes = parse_graphic_eq("GraphicEQ: 20 6; 100 4; 1000 -3; 5000 2; 20000 -6");
    let ir = design_minimum_phase_fir(FS, 4096, &nodes);
    let mut worst = 0.0f64;
    for node in &nodes {
        let w = TAU * f64::from(node.freq_hz) / f64::from(FS);
        let (re, im) = ir.iter().enumerate().fold((0.0, 0.0), |(re, im), (n, &h)| {
            let (s, c) = (w * n as f64).sin_cos();
            (re + f64::from(h) * c, im - f64::from(h) * s)
        });
        let error = 20.0 * f64::hypot(re, im).log10() - f64::from(node.gain_db);
        println!("GraphicEQ node {} Hz: {error:+.3} dB", node.freq_hz);
        worst = worst.max(error.abs());
    }
    assert!(worst < 0.5, "worst node error {worst:.2} dB");
}

#[test]
fn published_parameters_survive_the_atomic_round_trip() {
    let cell = AtomicCoreParams::default();
    for flags in 0u32..512 {
        let on = |bit: u32| flags & (1 << bit) != 0;
        let p = CoreParams {
            analog_enabled: on(0),
            eq_enabled: on(1),
            convolver_enabled: on(2),
            live_enabled: on(3),
            crossfeed_enabled: on(4),
            widener_enabled: on(5),
            reverb_enabled: on(6),
            limiter_enabled: on(7),
            dither_enabled: on(8),
            post_gain_lin: flags as f32 / 100.0,
            order: ChainOrder::default().moved(flags as usize % 7, flags as usize / 7 % 7),
        };
        cell.store(p);
        assert_eq!(format!("{:?}", cell.load()), format!("{p:?}"));
    }
}

#[test]
fn faust_node_is_independent_of_the_block_size_on_both_backends() {
    let source = "lp = *(0.2) : + ~ *(0.8); process = lp, lp;";
    let x = noise(8192, 21);
    for backend in [FaustBackend::Interp, FaustBackend::Cranelift] {
        let name = format!("{backend:?}");
        let run = |block: usize| {
            let mut node = FaustLiveNode::from_source("lp", source, 48_000.0, 4096, backend)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let (mut l, mut r) = (x.clone(), x.clone());
            for (a, b) in l.chunks_mut(block).zip(r.chunks_mut(block)) {
                node.process_in_place(a, b);
            }
            l
        };
        let reference = run(8192);
        // y[n] = 0.2 x[n] + 0.8 y[n-1], computed independently.
        let mut state = 0.0f64;
        let worst = x.iter().zip(&reference).fold(0.0f64, |m, (&v, &y)| {
            state = 0.2 * f64::from(v) + 0.8 * state;
            m.max((state - f64::from(y)).abs())
        });
        for block in [1usize, 32, 64, 512, 5000] {
            assert_eq!(run(block), reference, "{name} block {block}");
        }
        println!("Faust {name}: block independent, max error against f64 {worst:.1e}");
        assert!(worst < 1e-5);
    }
}
