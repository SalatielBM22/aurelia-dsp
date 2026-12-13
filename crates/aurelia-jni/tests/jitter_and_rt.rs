// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Jitter buffer behavior (prefill, underrun, overrun, drift, saturation, 440 Hz tone)
//! and multi-threaded zero-allocation real-time audit of `AudioHalf::process_interleaved_from_ring`.
//!
//! The only `unsafe` here is the per-thread counting allocator forwarding to `System`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aurelia_core::{EqBand, Stage};
use aurelia_jni::{AureliaSession, JitterConfig};

thread_local! {
    static HEAP_CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: Forwards allocation calls directly to the global `System` allocator while counting per thread.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        HEAP_CALLS.with(|c| c.set(c.get() + 1));
        // SAFETY: Delegates directly to `std::alloc::System::alloc` with the caller's layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HEAP_CALLS.with(|c| c.set(c.get() + 1));
        // SAFETY: Delegates directly to `std::alloc::System::dealloc` with the caller's pointer/layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn jitter_prefill_underrun_fade_and_saturation() {
    let burst = 64;
    let cfg = JitterConfig::with_capacity(48_000.0, burst, 256);
    let mut session = AureliaSession::try_new_with_config(cfg).expect("session");
    let mut audio = session.take_audio().expect("take audio");
    let mut capture = session.take_capture().expect("take capture");

    // Push only 1 burst (< 2 * burst prefill): output must remain silence and ring stays filled.
    let one_burst = vec![0.4f32; burst * 2];
    assert_eq!(capture.push_interleaved(&one_burst), burst);
    let mut out = vec![1.0f32; burst * 2];
    audio.process_interleaved_from_ring(&mut out, burst);
    assert!(out.iter().all(|&s| s.abs() < 1e-6), "expected silence during prefill");
    assert_eq!(session.read_capture_stats()[3], burst as u32);

    // Push second burst -> hits 2 * burst prefill -> playback begins.
    assert_eq!(capture.push_interleaved(&one_burst), burst);
    // Run enough blocks through the engine (limiter + saturator latency is ~280 samples) with audio fed.
    let mut peak = 0.0f32;
    for _ in 0..8 {
        assert_eq!(capture.push_interleaved(&one_burst), burst);
        audio.process_interleaved_from_ring(&mut out, burst);
        for &s in &out {
            assert!(s.is_finite());
            peak = peak.max(s.abs());
        }
    }
    assert!(peak > 0.1, "expected audio after prefill, peak={peak}");
    assert_eq!(session.read_capture_stats()[0], 0, "no underruns yet");

    // Drain ring to trigger an underrun; verify smooth fade-out and underrun count increment.
    let mut triggered = false;
    for _ in 0..8 {
        audio.process_interleaved_from_ring(&mut out, burst);
        if session.read_capture_stats()[0] > 0 {
            triggered = true;
            break;
        }
    }
    assert!(triggered, "expected underrun when capture stops");
    // Verify no single-sample jump exceeds signal amplitude (click-free transition).
    for pair in out.as_chunks::<2>().0.windows(2) {
        assert!(
            (pair[1][0] - pair[0][0]).abs() < 0.5,
            "excessive click step on underrun"
        );
    }

    // Verify u32::MAX saturation (never wraps to 0).
    session.telemetry().seed_counters_for_test(u32::MAX, u32::MAX, u32::MAX);
    // Push full + 1 burst to trigger overrun at u32::MAX.
    let big = vec![0.2f32; 512 * 2];
    let _ = capture.push_interleaved(&big);
    assert_eq!(session.read_capture_stats()[1], u32::MAX);
    // Returning & re-taking audio must reset counters back to 0.
    session.return_audio(audio).ok().expect("return audio");
    let audio = session.take_audio().expect("re-take audio");
    let stats = session.read_capture_stats();
    assert_eq!(&stats[0..3], &[0, 0, 0]);

    session.return_audio(audio).ok().expect("return audio");
    session.return_capture(capture).ok().expect("return capture");
}

#[test]
fn jitter_overrun_drops_excess_without_blocking() {
    let burst = 64;
    let cap = 256;
    let cfg = JitterConfig::with_capacity(48_000.0, burst, cap);
    let mut session = AureliaSession::try_new_with_config(cfg).expect("session");
    let mut capture = session.take_capture().expect("take capture");

    let chunk = vec![0.25f32; 200 * 2];
    assert_eq!(capture.push_interleaved(&chunk), 200);
    assert_eq!(session.read_capture_stats()[1], 0);

    // Second push of 200 frames into 56 free slots writes 56, drops 144, counts 1 overrun.
    assert_eq!(capture.push_interleaved(&chunk), 56);
    let stats = session.read_capture_stats();
    assert_eq!(stats[1], 1);
    assert_eq!(stats[3], cap as u32);

    session.return_capture(capture).ok().expect("return capture");
}

#[test]
fn jitter_drift_drops_one_burst_after_one_second_above_three_bursts() {
    let fs = 8_000.0; // Low valid rate (8 kHz) keeps 1 second = 8000 frames fast in debug mode.
    let burst = 64;
    let cfg = JitterConfig::with_capacity(fs, burst, 1024);
    let mut session = AureliaSession::try_new_with_config(cfg).expect("session");
    let mut audio = session.take_audio().expect("take audio");
    let mut capture = session.take_capture().expect("take capture");

    // Preload 4.5 bursts (288 frames > 3 * 64 = 192 high-water mark).
    let preload = vec![0.1f32; 288 * 2];
    assert_eq!(capture.push_interleaved(&preload), 288);

    let one_burst = vec![0.1f32; burst * 2];
    let mut out = vec![0.0f32; burst * 2];
    // Run 1.25 seconds worth of callbacks while maintaining fill > 3 bursts.
    let total_callbacks = (fs as usize / burst) + 10;
    for _ in 0..total_callbacks {
        audio.process_interleaved_from_ring(&mut out, burst);
        let _ = capture.push_interleaved(&one_burst);
        if session.read_capture_stats()[2] > 0 {
            break;
        }
    }
    let stats = session.read_capture_stats();
    assert!(
        stats[2] >= 1,
        "expected >= 1 drift_drop after >1s above 3 bursts, stats={stats:?}"
    );
    assert_eq!(stats[0], 0, "drift drop must not trigger underrun");

    session.return_audio(audio).ok().expect("return audio");
    session.return_capture(capture).ok().expect("return capture");
}

#[test]
fn internal_440hz_test_tone_generates_audio_through_engine() {
    let mut session = AureliaSession::try_new(48_000.0).expect("session");
    let mut audio = session.take_audio().expect("take audio");
    session.set_test_tone(true);
    assert!(session.is_test_tone_enabled());

    let mut out = vec![0.0f32; 256 * 2];
    let mut peak = 0.0f32;
    for _ in 0..12 {
        audio.process_interleaved_from_ring(&mut out, 256);
        for &s in &out {
            assert!(s.is_finite());
            peak = peak.max(s.abs());
        }
    }
    // -18 dBFS is ~0.1259 linear peak.
    assert!(
        (0.08..=0.20).contains(&peak),
        "expected ~-18 dBFS (0.126) tone peak, got {peak}"
    );

    // Disable test tone and verify output decays back to silence.
    session.set_test_tone(false);
    for _ in 0..12 {
        audio.process_interleaved_from_ring(&mut out, 256);
    }
    let tail_peak = out.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(
        tail_peak < 1e-4,
        "expected silence after disabling test tone, got {tail_peak}"
    );

    session.return_audio(audio).ok().expect("return audio");
}

#[test]
fn multithread_ring_callback_performs_zero_heap_allocations() {
    const FS: f64 = 48_000.0;
    let mut session = AureliaSession::try_new(FS).expect("session");
    let mut audio = session.take_audio().expect("take audio");
    let mut capture = session.take_capture().expect("take capture");

    let stop = Arc::new(AtomicBool::new(false));
    let capture_thread = std::thread::spawn({
        let stop = Arc::clone(&stop);
        move || {
            let mut buf = vec![0.0f32; 256 * 2];
            let mut phase = 0usize;
            while !stop.load(Ordering::Acquire) {
                for (i, pair) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let s = 0.25 * ((phase + i) as f32 * 0.09).sin();
                    pair[0] = s;
                    pair[1] = -s;
                }
                phase = phase.wrapping_add(256);
                let _ = capture.push_interleaved(&buf);
                std::thread::yield_now();
            }
            capture
        }
    });

    let audio_thread = std::thread::spawn({
        let stop = Arc::clone(&stop);
        move || {
            // 768 > DEFAULT_MAX_BLOCK_FRAMES (512) exercises chunked scratch slicing too.
            let mut out = vec![0.0f32; 768 * 2];
            let mut calls = 0usize;
            let mut blocks = 0usize;
            while !stop.load(Ordering::Acquire) {
                let frames = if blocks.is_multiple_of(5) { 768 } else { 256 };
                let before = HEAP_CALLS.with(Cell::get);
                audio.process_interleaved_from_ring(&mut out[..frames * 2], frames);
                calls += HEAP_CALLS.with(Cell::get) - before;
                assert!(out[..frames * 2].iter().all(|v| v.is_finite()));
                blocks += 1;
            }
            (calls, blocks, audio)
        }
    });

    for stage in Stage::ALL {
        let _ = session.set_stage_enabled(stage, true);
    }
    for round in 0..8 {
        let _ = session.move_stage(round % 9, (round * 3) % 9);
        let _ = session.set_post_gain_db((round as f32) - 4.0);
        let _ = session.set_eq_bands(vec![EqBand {
            enabled: true,
            gain_db: round as f64 - 3.0,
            ..EqBand::default()
        }]);
        let _ = session.load_graphic_eq("GraphicEQ: 50 2.0; 1000 0.0; 8000 -2.0", 256);
        #[cfg(feature = "faust")]
        {
            let src = format!(
                "g = hslider(\"gain\", {:.2}, 0, 1, 0.01); process = *(g), *(g);",
                0.2 + 0.05 * round as f32
            );
            let _ = session.load_faust("g", &src);
            let _ = session.set_live_param_by_index(0, 0.5);
        }
        let _ = session.read_meters();
        let _ = session.read_capture_stats();
        std::thread::sleep(std::time::Duration::from_millis(12));
    }
    let _ = session.clear_ir();
    let _ = session.clear_faust();
    std::thread::sleep(std::time::Duration::from_millis(40));

    stop.store(true, Ordering::Release);
    let capture = capture_thread.join().expect("capture thread joined");
    let (calls, blocks, audio) = audio_thread.join().expect("audio thread joined");

    session.return_audio(audio).ok().expect("return audio");
    session.return_capture(capture).ok().expect("return capture");
    assert!(session.can_destroy());

    println!("aurelia-jni audio callback: {calls} heap calls in {blocks} blocks under live capture + control");
    assert!(blocks > 0);
    assert_eq!(calls, 0);
}
