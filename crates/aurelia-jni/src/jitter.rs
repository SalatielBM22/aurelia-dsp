// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wait-free SPSC stereo jitter buffer (`rtrb`) and real-time [`AudioHalf`] / [`CaptureHalf`].
//!
//! Implements `docs/FFI_CONTRACT.md` §4:
//! - Capacity `>= max(4 * burst_frames, 2 * capture_chunk)` (default 8192 stereo frames).
//! - Playback starts once `2 * burst_frames` are buffered (prefill); silence is delivered until then.
//! - Underrun consumes available frames with a short fade-out to avoid clicks, pads with `0.0`,
//!   re-enters prefill mode, and saturates `underruns`.
//! - Overrun drops excess frames without blocking or overwriting, and saturates `overruns`.
//! - Drift drops 1 burst when fill stays above `3 * burst_frames` continuously for `>= 1.0 s`,
//!   and saturates `drift_drops`.
//! - Optional 440 Hz `-18 dBFS` internal test tone runs through `Engine::process` for immediate
//!   playback verification without requiring a capturable external app.

use std::f64::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use aurelia_host::Engine;
use rtrb::{Consumer, Producer, RingBuffer};

/// Default ring capacity in stereo frames (16384 `f32` samples).
pub const DEFAULT_RING_FRAMES: usize = 8_192;
/// Default Oboe burst size in frames when none is supplied.
pub const DEFAULT_BURST_FRAMES: usize = 192;
/// Default maximum planar scratch block length in frames.
pub const DEFAULT_MAX_BLOCK_FRAMES: usize = 512;

/// Built-in diagnostic sine frequency in Hz.
const TEST_TONE_FREQ_HZ: f64 = 440.0;
/// `-18 dBFS` linear amplitude (`10^(-18/20)`).
const TEST_TONE_GAIN: f32 = 0.125_892_54;
/// Fade-out length in frames on underrun transition (16–32 samples).
const UNDERRUN_FADE_FRAMES: usize = 24;
/// Short fade-in length in frames when recovering from silence/prefill.
const RECOVERY_FADE_FRAMES: usize = 16;

/// Configuration for the capture-to-playback jitter buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JitterConfig {
    /// Engine sample rate in Hz.
    pub sample_rate: f64,
    /// Output stream burst size in frames (e.g. Oboe `getFramesPerBurst()`).
    pub burst_frames: usize,
    /// SPSC ring capacity in stereo frames (`>= 4 * burst_frames`).
    pub capacity_frames: usize,
    /// Pre-allocated planar scratch block size in frames.
    pub max_block_frames: usize,
}

impl JitterConfig {
    /// Builds a configuration with safe defaults (`>= max(8192, 4 * burst_frames)`).
    pub fn new(sample_rate: f64, burst_frames: usize) -> Self {
        let burst = burst_frames.max(16);
        let capacity = DEFAULT_RING_FRAMES.max(burst.saturating_mul(4));
        Self {
            sample_rate,
            burst_frames: burst,
            capacity_frames: capacity,
            max_block_frames: DEFAULT_MAX_BLOCK_FRAMES,
        }
    }

    /// Builds a configuration with an explicit ring capacity (clamped to `>= 4 * burst_frames`).
    pub fn with_capacity(sample_rate: f64, burst_frames: usize, capacity_frames: usize) -> Self {
        let burst = burst_frames.max(16);
        let capacity = capacity_frames.max(burst.saturating_mul(4));
        Self {
            sample_rate,
            burst_frames: burst,
            capacity_frames: capacity,
            max_block_frames: DEFAULT_MAX_BLOCK_FRAMES,
        }
    }
}

/// Wait-free atomic counters shared between capture, audio callback, and control threads.
#[derive(Default)]
pub struct CaptureTelemetry {
    underruns: AtomicU32,
    overruns: AtomicU32,
    drift_drops: AtomicU32,
    ring_fill_frames: AtomicU32,
    test_tone_enabled: AtomicBool,
}

impl CaptureTelemetry {
    /// Resets stream counters to 0 when the audio half is taken (`docs/FFI_CONTRACT.md` §4).
    pub fn reset_counters(&self) {
        self.underruns.store(0, Ordering::Relaxed);
        self.overruns.store(0, Ordering::Relaxed);
        self.drift_drops.store(0, Ordering::Relaxed);
    }

    /// Reads `[underruns, overruns, drift_drops, ring_fill_frames]`.
    pub fn snapshot(&self) -> [u32; 4] {
        [
            self.underruns.load(Ordering::Relaxed),
            self.overruns.load(Ordering::Relaxed),
            self.drift_drops.load(Ordering::Relaxed),
            self.ring_fill_frames.load(Ordering::Relaxed),
        ]
    }

    /// Enables or disables the internal 440 Hz `-18 dBFS` test tone generator.
    pub fn set_test_tone(&self, enabled: bool) {
        self.test_tone_enabled.store(enabled, Ordering::Release);
    }

    /// Returns whether the internal test tone generator is currently active.
    pub fn test_tone_enabled(&self) -> bool {
        self.test_tone_enabled.load(Ordering::Acquire)
    }

    /// Seeds the counters for saturation boundary tests.
    pub fn seed_counters_for_test(&self, underruns: u32, overruns: u32, drift_drops: u32) {
        self.underruns.store(underruns, Ordering::Relaxed);
        self.overruns.store(overruns, Ordering::Relaxed);
        self.drift_drops.store(drift_drops, Ordering::Relaxed);
    }
}

/// Saturating increment for single-writer relaxed counters (never wraps at `u32::MAX`).
#[inline]
pub fn saturating_inc_relaxed(counter: &AtomicU32) {
    let cur = counter.load(Ordering::Relaxed);
    counter.store(cur.saturating_add(1), Ordering::Relaxed);
}

/// Producer half owned exclusively by the capture thread (`AudioCaptureThread`).
pub struct CaptureHalf {
    session_id: u64,
    producer: Producer<[f32; 2]>,
    capacity_frames: usize,
    telemetry: Arc<CaptureTelemetry>,
}

impl CaptureHalf {
    /// Owning session identifier used to reject foreign handles at return time.
    pub(crate) fn session_id(&self) -> u64 {
        self.session_id
    }

    /// Pushes interleaved stereo `f32` samples (`[L0, R0, L1, R1, ...]`) without blocking.
    ///
    /// Returns the number of stereo frames written. Any trailing odd sample is ignored.
    /// When the ring cannot fit all frames, excess frames are dropped and `overruns` is
    /// saturated-incremented once for this push.
    pub fn push_interleaved(&mut self, interleaved: &[f32]) -> usize {
        let frames = interleaved.len() / 2;
        let free = self.producer.slots();
        let to_write = frames.min(free);
        for &pair in interleaved[..to_write * 2].as_chunks::<2>().0 {
            if self.producer.push(pair).is_err() {
                break;
            }
        }
        if to_write < frames {
            saturating_inc_relaxed(&self.telemetry.overruns);
        }
        let fill = self.capacity_frames.saturating_sub(self.producer.slots());
        self.telemetry
            .ring_fill_frames
            .store(fill.min(u32::MAX as usize) as u32, Ordering::Relaxed);
        to_write
    }

    /// Pushes interleaved stereo `f32` samples from native-endian bytes without blocking.
    ///
    /// Used as an alignment-safe fallback when a caller supplies an unaligned `DirectByteBuffer`.
    pub fn push_interleaved_bytes(&mut self, bytes: &[u8]) -> usize {
        let frames = bytes.len() / 8;
        let free = self.producer.slots();
        let to_write = frames.min(free);
        for pair in bytes[..to_write * 8].as_chunks::<8>().0 {
            let l = f32::from_ne_bytes([pair[0], pair[1], pair[2], pair[3]]);
            let r = f32::from_ne_bytes([pair[4], pair[5], pair[6], pair[7]]);
            if self.producer.push([l, r]).is_err() {
                break;
            }
        }
        if to_write < frames {
            saturating_inc_relaxed(&self.telemetry.overruns);
        }
        let fill = self.capacity_frames.saturating_sub(self.producer.slots());
        self.telemetry
            .ring_fill_frames
            .store(fill.min(u32::MAX as usize) as u32, Ordering::Relaxed);
        to_write
    }

    /// Current available free space in stereo frames.
    pub fn free_frames(&self) -> usize {
        self.producer.slots()
    }
}

/// Audio-thread half owned exclusively by the Oboe callback while the stream is active.
///
/// All processing methods perform zero heap allocations, zero locks, and zero panics.
pub struct AudioHalf {
    session_id: u64,
    engine: Engine,
    consumer: Consumer<[f32; 2]>,
    telemetry: Arc<CaptureTelemetry>,
    scratch_l: Vec<f32>,
    scratch_r: Vec<f32>,
    burst_frames: usize,
    prefill_frames: usize,
    high_water_frames: usize,
    one_second_frames: u64,
    prefilling: bool,
    fade_in_next: bool,
    high_fill_frames: u64,
    last_frame: [f32; 2],
    tone_phase: f64,
    tone_inc: f64,
}

impl AudioHalf {
    /// Owning session identifier used to reject foreign handles at return time.
    pub(crate) fn session_id(&self) -> u64 {
        self.session_id
    }

    /// Resets jitter playback state for a fresh stream start.
    pub(crate) fn prepare_for_stream(&mut self) {
        self.prefilling = true;
        self.fade_in_next = false;
        self.high_fill_frames = 0;
        self.last_frame = [0.0, 0.0];
        self.tone_phase = 0.0;
        self.telemetry.reset_counters();
        let fill = self.consumer.slots();
        self.telemetry
            .ring_fill_frames
            .store(fill.min(u32::MAX as usize) as u32, Ordering::Relaxed);
    }

    /// Processes planar stereo buffers directly through [`Engine::process`] without the jitter ring.
    pub fn process_planar(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.engine.process(left, right);
    }

    /// Pulls audio from the SPSC jitter ring (or generates the 440 Hz test tone when enabled),
    /// runs [`Engine::process`], and writes interleaved stereo frames to `out_interleaved`.
    ///
    /// Slices larger than the pre-allocated planar scratch buffer are processed in chunks so no
    /// heap allocation ever occurs in the audio callback.
    pub fn process_interleaved_from_ring(&mut self, out_interleaved: &mut [f32], frames: usize) {
        let total = frames.min(out_interleaved.len() / 2);
        let max_chunk = self.scratch_l.len().min(self.scratch_r.len());
        if total == 0 || max_chunk == 0 {
            return;
        }
        let mut offset = 0;
        while offset < total {
            let chunk = (total - offset).min(max_chunk);
            self.fill_planar_chunk(chunk);
            self.engine
                .process(&mut self.scratch_l[..chunk], &mut self.scratch_r[..chunk]);
            let out_slice = &mut out_interleaved[offset * 2..(offset + chunk) * 2];
            for (i, pair) in out_slice.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                pair[0] = self.scratch_l[i];
                pair[1] = self.scratch_r[i];
            }
            offset += chunk;
        }
    }

    fn fill_planar_chunk(&mut self, chunk: usize) {
        if self.telemetry.test_tone_enabled() {
            self.drain_ring_silently();
            self.fill_test_tone(chunk);
            return;
        }
        let mut avail = self.consumer.slots();
        if self.prefilling {
            if avail < self.prefill_frames || avail < chunk {
                self.write_silence_with_tail_fade(chunk);
                self.update_fill_metric(avail);
                return;
            }
            self.prefilling = false;
            self.fade_in_next = true;
            self.high_fill_frames = 0;
        }

        // Drift detection: fill continuously above 3 * burst_frames for >= 1.0 s drops 1 burst.
        if avail > self.high_water_frames {
            self.high_fill_frames = self.high_fill_frames.saturating_add(chunk as u64);
            if self.high_fill_frames >= self.one_second_frames {
                let droppable = avail.saturating_sub(chunk);
                let to_drop = self.burst_frames.min(droppable);
                if to_drop > 0 {
                    for _ in 0..to_drop {
                        if self.consumer.pop().is_err() {
                            break;
                        }
                    }
                    avail = self.consumer.slots();
                    saturating_inc_relaxed(&self.telemetry.drift_drops);
                    self.fade_in_next = true;
                }
                self.high_fill_frames = 0;
            }
        } else {
            self.high_fill_frames = 0;
        }

        if avail < chunk {
            self.handle_underrun(chunk, avail);
            self.update_fill_metric(self.consumer.slots());
            return;
        }

        let mut popped = 0;
        while popped < chunk {
            match self.consumer.pop() {
                Ok([l, r]) => {
                    self.scratch_l[popped] = l;
                    self.scratch_r[popped] = r;
                    popped += 1;
                }
                Err(_) => break,
            }
        }
        if popped < chunk {
            self.finish_underrun_tail(chunk, popped);
            self.update_fill_metric(self.consumer.slots());
            return;
        }

        if self.fade_in_next {
            apply_fade_in(&mut self.scratch_l[..chunk], &mut self.scratch_r[..chunk]);
            self.fade_in_next = false;
        }
        self.last_frame = [self.scratch_l[chunk - 1], self.scratch_r[chunk - 1]];
        self.update_fill_metric(self.consumer.slots());
    }

    fn handle_underrun(&mut self, chunk: usize, avail: usize) {
        let mut popped = 0;
        while popped < avail && popped < chunk {
            match self.consumer.pop() {
                Ok([l, r]) => {
                    self.scratch_l[popped] = l;
                    self.scratch_r[popped] = r;
                    popped += 1;
                }
                Err(_) => break,
            }
        }
        self.finish_underrun_tail(chunk, popped);
    }

    fn finish_underrun_tail(&mut self, chunk: usize, popped: usize) {
        if popped > 0 {
            let fade = popped.min(UNDERRUN_FADE_FRAMES);
            let start = popped - fade;
            let inv = 1.0 / (fade as f32);
            for k in 0..fade {
                let gain = 1.0 - (k + 1) as f32 * inv;
                self.scratch_l[start + k] *= gain;
                self.scratch_r[start + k] *= gain;
            }
            self.scratch_l[popped..chunk].fill(0.0);
            self.scratch_r[popped..chunk].fill(0.0);
            self.last_frame = [0.0, 0.0];
        } else {
            self.write_silence_with_tail_fade(chunk);
        }
        self.prefilling = true;
        self.high_fill_frames = 0;
        saturating_inc_relaxed(&self.telemetry.underruns);
    }

    fn write_silence_with_tail_fade(&mut self, chunk: usize) {
        self.scratch_l[..chunk].fill(0.0);
        self.scratch_r[..chunk].fill(0.0);
        if self.last_frame[0] != 0.0 || self.last_frame[1] != 0.0 {
            let fade = chunk.min(RECOVERY_FADE_FRAMES);
            let inv = 1.0 / (fade as f32);
            for k in 0..fade {
                let gain = 1.0 - (k + 1) as f32 * inv;
                self.scratch_l[k] = self.last_frame[0] * gain;
                self.scratch_r[k] = self.last_frame[1] * gain;
            }
            self.last_frame = [0.0, 0.0];
        }
    }

    fn fill_test_tone(&mut self, chunk: usize) {
        for i in 0..chunk {
            let sample = (self.tone_phase * TAU).sin() as f32 * TEST_TONE_GAIN;
            self.scratch_l[i] = sample;
            self.scratch_r[i] = sample;
            self.tone_phase += self.tone_inc;
            if self.tone_phase >= 1.0 {
                self.tone_phase -= 1.0;
            }
        }
        self.last_frame = [self.scratch_l[chunk - 1], self.scratch_r[chunk - 1]];
    }

    fn drain_ring_silently(&mut self) {
        let slots = self.consumer.slots();
        for _ in 0..slots {
            if self.consumer.pop().is_err() {
                break;
            }
        }
        self.update_fill_metric(self.consumer.slots());
    }

    #[inline]
    fn update_fill_metric(&self, fill: usize) {
        self.telemetry
            .ring_fill_frames
            .store(fill.min(u32::MAX as usize) as u32, Ordering::Relaxed);
    }
}

fn apply_fade_in(left: &mut [f32], right: &mut [f32]) {
    let fade = left.len().min(right.len()).min(RECOVERY_FADE_FRAMES);
    if fade == 0 {
        return;
    }
    let inv = 1.0 / (fade as f32);
    for k in 0..fade {
        let gain = (k + 1) as f32 * inv;
        left[k] *= gain;
        right[k] *= gain;
    }
}

/// Creates a connected `(AudioHalf, CaptureHalf, Arc<CaptureTelemetry>)` trio.
pub(crate) fn create_jitter_pair(
    session_id: u64,
    engine: Engine,
    config: JitterConfig,
) -> (AudioHalf, CaptureHalf, Arc<CaptureTelemetry>) {
    let (producer, consumer) = RingBuffer::<[f32; 2]>::new(config.capacity_frames);
    let telemetry = Arc::new(CaptureTelemetry::default());
    let prefill_frames = config.burst_frames.saturating_mul(2).min(config.capacity_frames);
    let high_water_frames = config.burst_frames.saturating_mul(3).min(config.capacity_frames);
    let one_second_frames = config.sample_rate.round().max(1.0) as u64;
    let max_block = config.max_block_frames.max(64);

    let audio = AudioHalf {
        session_id,
        engine,
        consumer,
        telemetry: Arc::clone(&telemetry),
        scratch_l: vec![0.0; max_block],
        scratch_r: vec![0.0; max_block],
        burst_frames: config.burst_frames,
        prefill_frames,
        high_water_frames,
        one_second_frames,
        prefilling: true,
        fade_in_next: false,
        high_fill_frames: 0,
        last_frame: [0.0, 0.0],
        tone_phase: 0.0,
        tone_inc: TEST_TONE_FREQ_HZ / config.sample_rate.max(1.0),
    };
    let capture = CaptureHalf {
        session_id,
        producer,
        capacity_frames: config.capacity_frames,
        telemetry: Arc::clone(&telemetry),
    };
    (audio, capture, telemetry)
}
