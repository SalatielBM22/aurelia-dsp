// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Strict 1x WCET proof and block-size invariance for Mute-Swap structural transitions.

#![forbid(unsafe_code)]

use std::f64::consts::TAU;

use aurelia_core::{
    AureliaCore, ChainOrder, CompressorBand, ConvolverNode, CoreParams, EqBand, HostSlots, LiveDspNode, Replacement,
    Stage, StageSet, core_workspace_len,
};
use rtconv_simd::ConvError;
use rtconv_simd::fft::MicroFft;

const FS: f64 = 48_000.0;
const TOTAL: usize = 18_432; // 12 * lcm(1, 64, 192, 256, 512)

struct CountingConv {
    gain: f32,
    samples: usize,
}

impl ConvolverNode for CountingConv {
    fn process_block(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        let n = input.len().min(output.len());
        for (dst, &src) in output[..n].iter_mut().zip(&input[..n]) {
            *dst = src * self.gain;
        }
        self.samples += n;
        Ok(())
    }

    fn reset(&mut self) {}
}

struct CountingLive {
    gain: f32,
    samples: usize,
}

impl LiveDspNode for CountingLive {
    fn set_sample_rate(&mut self, _fs: f64) {}
    fn reset(&mut self) {}
    fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        for (l, r) in left[..n].iter_mut().zip(&mut right[..n]) {
            *l *= self.gain;
            *r *= self.gain;
        }
        self.samples += n;
    }
}

fn run_instrumented_mute_swaps(block: usize) -> (Vec<f32>, usize, usize, usize) {
    let mut workspace = vec![0.0; core_workspace_len(FS)];
    let mut core = AureliaCore::prepare(FS, &mut workspace).unwrap();
    core.eq.configure_bands(
        FS,
        &[EqBand {
            enabled: true,
            freq_hz: 375.0,
            gain_db: 4.0,
            ..EqBand::default()
        }],
    );
    core.analog.set_params(3.0, 0.4);
    core.reverb.set_params(0.5, 6_000.0, 0.15);
    for band in 0..3 {
        core.compressor.set_band(
            band,
            CompressorBand {
                ratio: 1.0,
                lift_ratio: 1.0,
                ..CompressorBand::default()
            },
        );
    }
    core.params = CoreParams {
        stages: StageSet::of(&[
            Stage::Saturator,
            Stage::Eq,
            Stage::Convolver,
            Stage::Live,
            Stage::Reverb,
            Stage::Compressor,
        ]),
        limiter_enabled: false,
        ..CoreParams::default()
    };

    let mut reversed = Stage::ALL;
    reversed.reverse();
    let rev_order = ChainOrder::new(reversed).unwrap();
    let tr_idx = Stage::Compressor.param_index("transform").unwrap();
    let gr_idx = Stage::Compressor.param_index("granularity").unwrap();

    let mut conv_l = [
        CountingConv { gain: 0.9, samples: 0 },
        CountingConv { gain: 0.6, samples: 0 },
    ];
    let mut conv_r = [
        CountingConv { gain: 0.9, samples: 0 },
        CountingConv { gain: 0.6, samples: 0 },
    ];
    let mut live = [
        CountingLive { gain: 1.0, samples: 0 },
        CountingLive { gain: 0.7, samples: 0 },
    ];
    let (mut cur_conv, mut cur_live) = (0usize, 0usize);
    let (mut pending_conv, mut pending_live) = (false, false);

    let mut left: Vec<f32> = (0..TOTAL)
        .map(|i| (0.25 * (TAU * 375.0 * i as f64 / FS).sin()) as f32)
        .collect();
    let mut right = left.clone();
    let (mut tl, mut tr) = (vec![0.0f32; 512], vec![0.0f32; 512]);
    let mut frame = 0usize;

    for (bl, br) in left.chunks_mut(block).zip(right.chunks_mut(block)) {
        if frame == 3_072 {
            core.params.order = rev_order;
        }
        if frame == 6_144 {
            core.set_param(Stage::Compressor, tr_idx, 1.0);
            core.set_param(Stage::Compressor, gr_idx, 0.0);
        }
        if frame == 10_752 {
            pending_conv = true;
        }
        if frame == 15_360 {
            pending_live = true;
        }
        let mut done = 0usize;
        while done < bl.len() {
            let mut wait: Option<usize> = None;
            if pending_conv {
                match core.replace(Stage::Convolver, 0) {
                    Replacement::Now => {
                        cur_conv = 1;
                        pending_conv = false;
                    }
                    Replacement::After(w) => wait = Some(wait.map_or(w, |c| c.min(w))),
                }
            }
            if pending_live {
                match core.replace(Stage::Live, 0) {
                    Replacement::Now => {
                        cur_live = 1;
                        pending_live = false;
                    }
                    Replacement::After(w) => wait = Some(wait.map_or(w, |c| c.min(w))),
                }
            }
            let step = wait.map_or(bl.len() - done, |w| w.clamp(1, bl.len() - done));
            let slots = HostSlots {
                convolver: Some((
                    &mut conv_l[cur_conv] as &mut dyn ConvolverNode,
                    &mut conv_r[cur_conv] as &mut dyn ConvolverNode,
                    &mut tl[..],
                    &mut tr[..],
                )),
                live: Some(&mut live[cur_live]),
                spectral_fft: &MicroFft,
            };
            core.process_with_spares(&mut bl[done..done + step], &mut br[done..done + step], slots);
            done += step;
        }
        frame += bl.len();
    }
    assert!(conv_l[0].samples > 0 && conv_l[1].samples > 0);
    assert!(live[0].samples > 0 && live[1].samples > 0);
    (
        left,
        conv_l[0].samples + conv_l[1].samples,
        conv_r[0].samples + conv_r[1].samples,
        live[0].samples + live[1].samples,
    )
}

#[test]
fn mute_swap_enforces_strict_1x_wcet_and_block_size_invariance() {
    let (reference, cl, cr, lv) = run_instrumented_mute_swaps(1);
    assert_eq!((cl, cr, lv), (TOTAL, TOTAL, TOTAL), "nodes must run exactly 1x");

    // Verify smooth dip to silence at every structural transition window and recovery after.
    for window in [3_072..4_200, 6_144..7_800, 10_752..11_800, 15_360..16_500] {
        let dip = reference[window.clone()]
            .windows(3)
            .map(|w| w.iter().fold(0.0f32, |m, v| m.max(v.abs())))
            .fold(f32::MAX, f32::min);
        assert!(dip <= 1e-4, "window {window:?}: expected dip to silence, got {dip}");
    }
    let steady_rough = reference[1_000..3_000]
        .windows(3)
        .fold(0.0f32, |m, w| m.max((w[2] - 2.0 * w[1] + w[0]).abs()));
    let all_rough = reference[1_000..]
        .windows(3)
        .fold(0.0f32, |m, w| m.max((w[2] - 2.0 * w[1] + w[0]).abs()));
    assert!(
        all_rough < 1.3 * steady_rough,
        "roughness {all_rough} vs steady {steady_rough}"
    );
    let tail_peak = reference[TOTAL - 512..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(tail_peak > 0.05, "expected steady output after swaps, got {tail_peak}");

    for block in [64, 192, 256, 512] {
        let (out, cl, cr, lv) = run_instrumented_mute_swaps(block);
        assert_eq!((cl, cr, lv), (TOTAL, TOTAL, TOTAL), "block {block} must run 1x");
        assert_eq!(out, reference, "block {block} differed from block 1");
    }
}
