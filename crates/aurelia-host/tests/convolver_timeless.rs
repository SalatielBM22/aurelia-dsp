// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Correctness, block-size invariance, reset determinism, and zero-allocation tests for
//! [`aurelia_host::TimeLessNupcConvolver`].

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use aurelia_host::{PreparedIr, TimeLessNupcConvolver};
use rtconv_simd::ConvError;

thread_local! {
    static HEAP_CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: forwards every allocation unchanged to `System` while counting calls on the current thread.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        HEAP_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HEAP_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        HEAP_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn lcg_signal(seed_init: u32, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed_init;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 16_777_216.0 - 0.5) * scale
        })
        .collect()
}

fn make_ir(len: usize) -> Vec<f32> {
    let mut s = 0x9E37_79B9u32 ^ (len as u32);
    (0..len)
        .map(|i| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = (s >> 8) as f32 / 16_777_216.0 - 0.5;
            let decay = (-(i as f32) * 4.5 / len.max(1) as f32).exp();
            if i == 0 { 0.85 } else { 0.35 * decay * n }
        })
        .collect()
}

fn snr_db_pairs(reference: &[f64], measured: &[f32]) -> f64 {
    let mut sig_e = 0.0f64;
    let mut err_e = 0.0f64;
    for (&r, &m) in reference.iter().zip(measured.iter()) {
        let d = f64::from(m) - r;
        sig_e += r * r;
        err_e += d * d;
    }
    10.0 * (sig_e / err_e.max(1e-30)).log10()
}

fn run_chunked(conv: &mut TimeLessNupcConvolver, input: &[f32], block: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    for (src, dst) in input.chunks(block).zip(out.chunks_mut(block)) {
        conv.process_block(src, dst).expect("process_block");
    }
    out
}

#[test]
fn matches_f64_direct_convolution_across_all_lengths_at_zero_latency() {
    // 1..4096 taps: full dense sample-by-sample f64 direct convolution over broadband noise.
    for ir_len in [1usize, 32, 64, 65, 321, 1025, 4096] {
        let ir = make_ir(ir_len);
        let sig_len = ir_len + 1_024;
        let x = lcg_signal(0x1234_5678 ^ ir_len as u32, sig_len, 0.5);

        let mut conv = TimeLessNupcConvolver::new(&ir).expect("new convolver");
        assert_eq!(conv.latency_samples(), 0);
        assert_eq!(conv.ir_len(), ir_len);
        let y = run_chunked(&mut conv, &x, 192);

        // Exact f64 reference convolution y_ref[n] = sum_k ir[k] * x[n - k].
        let mut y_ref = vec![0.0f64; sig_len];
        for (n, dst) in y_ref.iter_mut().enumerate() {
            let max_k = ir_len.min(n + 1);
            let mut acc = 0.0f64;
            for k in 0..max_k {
                acc += f64::from(ir[k]) * f64::from(x[n - k]);
            }
            *dst = acc;
        }

        // Strict zero latency check on sample 0.
        assert!((f64::from(y[0]) - y_ref[0]).abs() < 1e-6, "ir_len={ir_len} sample 0");
        let snr = snr_db_pairs(&y_ref, &y);
        println!("TimeLessNupcConvolver ir_len={ir_len:5}: dense SNR={snr:.2} dB");
        assert!(snr >= 134.0, "ir_len={ir_len}: SNR={snr:.2} dB < 134 dB");
    }

    // 16385 and 65536 taps (all 7 FDL stages, up to 13 partitions in stage 6):
    // 1) Exact impulse test verifying every single tap 0..ir_len at zero latency.
    // 2) Full broadband noise test checked against exact f64 direct convolution across 512 probes
    //    spanning the entire steady-state convolution (including all 65536 taps active simultaneously).
    for ir_len in [16_385usize, 65_536] {
        let ir = make_ir(ir_len);
        let mut conv = TimeLessNupcConvolver::new(&ir).expect("new convolver");

        let mut imp = vec![0.0f32; ir_len + 512];
        imp[0] = 1.0;
        let imp_out = run_chunked(&mut conv, &imp, 192);
        let imp_ref: Vec<f64> = (0..imp.len())
            .map(|i| if i < ir_len { f64::from(ir[i]) } else { 0.0 })
            .collect();
        let imp_snr = snr_db_pairs(&imp_ref, &imp_out);
        println!("TimeLessNupcConvolver ir_len={ir_len:5}: impulse SNR={imp_snr:.2} dB");
        assert!(imp_snr >= 134.0, "ir_len={ir_len}: impulse SNR={imp_snr:.2} dB");

        conv.reset();
        let sig_len = ir_len + 4_096;
        let x = lcg_signal(0xCAFE_BABEu32 ^ ir_len as u32, sig_len, 0.5);
        let y = run_chunked(&mut conv, &x, 192);

        let stride = (sig_len / 512).max(1);
        let mut refs = Vec::with_capacity(520);
        let mut got = Vec::with_capacity(520);
        for n in (0..sig_len).step_by(stride) {
            let max_k = ir_len.min(n + 1);
            let mut acc = 0.0f64;
            for k in 0..max_k {
                acc += f64::from(ir[k]) * f64::from(x[n - k]);
            }
            refs.push(acc);
            got.push(y[n]);
        }
        let snr = snr_db_pairs(&refs, &got);
        println!("TimeLessNupcConvolver ir_len={ir_len:5}: broadband SNR={snr:.2} dB");
        assert!(snr >= 134.0, "ir_len={ir_len}: broadband SNR={snr:.2} dB < 134 dB");
    }
}

#[test]
fn output_is_bit_identical_across_arbitrary_block_sizes() {
    // Exercises head-only (37 taps) and multi-stage NUPC (4096 taps).
    for ir_len in [37usize, 4096] {
        let ir = make_ir(ir_len);
        let prep = PreparedIr::new(&ir).expect("prepared");
        let x = lcg_signal(0x55AA_1234 ^ ir_len as u32, 6_144, 0.4);

        let mut base = TimeLessNupcConvolver::from_prepared(prep.clone()).expect("base");
        let reference = run_chunked(&mut base, &x, 64);

        for block in [1usize, 17, 64, 192, 256, 512, 1024] {
            let mut conv = TimeLessNupcConvolver::from_prepared(prep.clone()).expect("conv");
            let got = run_chunked(&mut conv, &x, block);
            assert_eq!(got, reference, "ir_len={ir_len} block={block} differed");
        }
    }
}

#[test]
fn reset_reproduces_bit_exact_output_and_validation_rejects_bad_inputs() {
    assert_eq!(PreparedIr::new(&[]).err(), Some(ConvError::EmptyIr));
    assert_eq!(
        PreparedIr::new(&[1.0, f32::NAN, 0.5]).err(),
        Some(ConvError::NonFiniteCoefficient { index: 1 })
    );
    assert_eq!(
        PreparedIr::new(&[1.0, f32::INFINITY]).err(),
        Some(ConvError::NonFiniteCoefficient { index: 1 })
    );

    let ir = make_ir(2_048);
    let mut conv = TimeLessNupcConvolver::new(&ir).expect("convolver");
    let x = lcg_signal(0xDEAD_BEEF, 4_096, 0.5);
    let first = run_chunked(&mut conv, &x, 192);
    conv.reset();
    let second = run_chunked(&mut conv, &x, 192);
    assert_eq!(first, second, "reset did not reproduce bit-exact output");

    // Non-finite inputs are scrubbed without poisoning subsequent samples.
    let mut bad = vec![0.0f32; 256];
    bad[0] = f32::NAN;
    bad[17] = f32::INFINITY;
    bad[64] = f32::NEG_INFINITY;
    let out = run_chunked(&mut conv, &bad, 64);
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn process_block_performs_zero_heap_allocations_at_65536_taps() {
    let ir = make_ir(65_536);
    let mut conv = TimeLessNupcConvolver::new(&ir).expect("65536-tap convolver");
    for block in [64usize, 192] {
        conv.reset();
        let x = lcg_signal(0x1357_9BDF ^ block as u32, block, 0.4);
        let mut y = vec![0.0f32; block];
        // Warm up all 7 FDL stages past their first output tick.
        for _ in 0..300 {
            conv.process_block(&x, &mut y).unwrap();
        }
        let before = HEAP_CALLS.with(Cell::get);
        for _ in 0..400 {
            conv.process_block(&x, &mut y).unwrap();
        }
        let calls = HEAP_CALLS.with(Cell::get) - before;
        println!("TimeLessNupcConvolver 65536 taps, block {block}: {calls} heap calls in 400 blocks");
        assert_eq!(calls, 0);
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
