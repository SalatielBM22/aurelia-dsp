// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Three-band compressor. Levels are AES17 dBFS: a full-scale sine reads 0 dB.

#![forbid(unsafe_code)]

use aurelia_core::{Compressor3, CompressorBand, TransformMode, compressor_workspace_len};
use rtconv_simd::fft::MicroFft;

const FS: f64 = 48_000.0;

fn tone(freq: f64, level_db: f64, n: usize) -> Vec<f32> {
    let amp = 10f64.powf(level_db / 20.0);
    (0..n)
        .map(|i| (amp * (core::f64::consts::TAU * freq * i as f64 / FS).sin()) as f32)
        .collect()
}

fn level_db(x: &[f32]) -> f64 {
    10.0 * (2.0 * x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64).log10()
}

/// Output level of a one-second tone, once the gains have settled.
fn settled(c: &mut Compressor3<'_>, freq: f64, input_db: f64) -> f64 {
    let mut l = tone(freq, input_db, 96_000);
    let mut r = l.clone();
    c.process_in_place_with_fft(&MicroFft, &mut l, &mut r);
    level_db(&l[48_000..])
}

fn every_band(c: &mut Compressor3<'_>, band: CompressorBand) {
    for i in 0..3 {
        c.set_band(i, band);
    }
}

const NEUTRAL: CompressorBand = CompressorBand {
    threshold_db: 0.0,
    ratio: 1.0,
    lift_below_db: -60.0,
    lift_ratio: 1.0,
    makeup_db: 0.0,
};

#[test]
fn with_unit_ratios_the_three_bands_add_up_to_the_input() {
    let mut seed = 1u32;
    let x: Vec<f32> = (0..48_000)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.0 - 0.5
        })
        .collect();

    // TimeLr4: all-pass sum (LR4 + AP2) preserves steady-state tones across bands to < 0.001 dB.
    let mut ws = vec![0.0; compressor_workspace_len(FS)];
    let mut c_time = Compressor3::prepare(FS, &mut ws).unwrap();
    every_band(&mut c_time, NEUTRAL);
    for hz in [60.0, 150.0, 1_000.0, 4_000.0, 12_000.0] {
        let out = settled(&mut c_time, hz, -12.0);
        assert!((out + 12.0).abs() < 1e-3, "TimeLr4 {hz} Hz: {out:.5} dB");
        c_time.reset();
    }

    // SpectralTightWola: exact linear-phase delay with sample-by-sample difference < 1e-6.
    let mut ws2 = vec![0.0; compressor_workspace_len(FS)];
    let mut c_spec = Compressor3::prepare(FS, &mut ws2).unwrap();
    every_band(&mut c_spec, NEUTRAL);
    c_spec.set_transform(TransformMode::SpectralTightWola);
    let (mut l, mut r) = (x.clone(), x.clone());
    c_spec.process_in_place_with_fft(&MicroFft, &mut l, &mut r);
    let late = c_spec.latency_samples();
    let worst = x.iter().zip(&l[late..]).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    println!("compressor SpectralTightWola at unit ratios: largest difference {worst:.1e}");
    assert!(worst < 1e-6, "{worst:e}");
}

/// The static curve of Giannoulis, Massberg & Reiss (2012), checked away from the knees on the
/// band that carries the tone: a 700 Hz tone sits in the middle band, its neighbours neutral.
#[test]
fn loud_tones_come_down_and_quiet_ones_up_by_the_ratio() {
    let mut ws = vec![0.0; compressor_workspace_len(FS)];
    let mut c = Compressor3::prepare(FS, &mut ws).unwrap();
    every_band(&mut c, NEUTRAL);
    c.set_band(
        1,
        CompressorBand {
            threshold_db: -30.0,
            ratio: 4.0,
            lift_below_db: -45.0,
            lift_ratio: 2.0,
            makeup_db: 0.0,
        },
    );
    // The split leaks into the neutral bands, so the whole-signal change is smaller than the
    // middle band's gain; bounds below allow for that.
    let loud = settled(&mut c, 700.0, -6.0);
    println!("compressor, 700 Hz at -6 dBFS: out {loud:.2} dB (curve for the whole level: -24)");
    assert!((-25.0..-16.0).contains(&loud), "{loud}");
    c.reset();
    let quiet = settled(&mut c, 700.0, -60.0);
    println!("compressor, 700 Hz at -60 dBFS: out {quiet:.2} dB (curve for the whole level: -52.5)");
    assert!((-56.0..-51.0).contains(&quiet), "{quiet}");
    c.reset();
    let untouched = settled(&mut c, 700.0, -38.0);
    println!("compressor, 700 Hz at -38 dBFS (between the thresholds): out {untouched:.2} dB");
    assert!((untouched + 38.0).abs() < 0.3, "{untouched}");
}

#[test]
fn nothing_below_the_floor_is_lifted() {
    let mut ws = vec![0.0; compressor_workspace_len(FS)];
    let mut c = Compressor3::prepare(FS, &mut ws).unwrap();
    every_band(
        &mut c,
        CompressorBand {
            lift_below_db: -40.0,
            lift_ratio: 10.0,
            ..NEUTRAL
        },
    );
    for input in [-80.0, -100.0] {
        let out = settled(&mut c, 700.0, input);
        assert!((out - input).abs() < 0.01, "{input} dB came out at {out}");
        c.reset();
    }
    assert!(settled(&mut c, 700.0, -50.0) > -45.0, "above the floor the lift acts");
}

#[test]
fn the_gain_attacks_fast_and_releases_slowly() {
    let mut ws = vec![0.0; compressor_workspace_len(FS)];
    let mut c = Compressor3::prepare(FS, &mut ws).unwrap();
    every_band(
        &mut c,
        CompressorBand {
            threshold_db: -30.0,
            ratio: 4.0,
            ..NEUTRAL
        },
    );
    c.set_times(5.0, 200.0);
    let mut run = |level: f64, ms: f64| {
        let mut l = tone(700.0, level, (FS * ms / 1000.0) as usize);
        let mut r = l.clone();
        c.process_in_place_with_fft(&MicroFft, &mut l, &mut r);
        c.gain_db(1)
    };
    let settled = run(-6.0, 1000.0);
    assert!(settled < -12.0, "{settled}");
    c.reset();
    // 10 ms detector plus 5 ms attack: most of the way down after 50 ms.
    let early = {
        let mut l = tone(700.0, -6.0, 2_400);
        let mut r = l.clone();
        c.process_in_place_with_fft(&MicroFft, &mut l, &mut r);
        c.gain_db(1)
    };
    assert!(early < 0.8 * settled, "attack: {early} of {settled} after 50 ms");
    let mut quiet = vec![0.0f32; 2_400];
    let mut quiet_r = quiet.clone();
    c.process_in_place_with_fft(&MicroFft, &mut quiet, &mut quiet_r);
    assert!(
        c.gain_db(1) < 0.5 * early,
        "release must be slow: {} after 50 ms of silence",
        c.gain_db(1)
    );
}
