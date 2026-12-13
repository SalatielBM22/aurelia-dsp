// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! C ABI entrypoints matching `crates/aurelia-jni/include/aurelia_audio.h` and `docs/FFI_CONTRACT.md`.

use std::ptr;

use crate::ffi::{catch_status, with_session_ref};
use crate::jitter::{AudioHalf, CaptureHalf, DEFAULT_BURST_FRAMES, JitterConfig};
use crate::session::AureliaSession;
use crate::status::{
    CAPTURE_STATS_LEN, METERS_LEN, STATUS_AUDIO_TAKEN, STATUS_INVALID_ARGUMENT, STATUS_INVALID_HANDLE, STATUS_OK,
};

/// Creates a new AureliaDSP session at `sample_rate` Hz with default jitter burst sizing.
///
/// On error nothing is written to `out_handle`.
///
/// # Safety
/// `out_handle` must be a valid, aligned, writable pointer to a `*mut AureliaSession`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_create(sample_rate: f64, out_handle: *mut *mut AureliaSession) -> i32 {
    // SAFETY: Forwarded with the exact preconditions required by `aurelia_create_with_burst`.
    unsafe { aurelia_create_with_burst(sample_rate, DEFAULT_BURST_FRAMES as u32, out_handle) }
}

/// Creates a new AureliaDSP session sized for the device's real Oboe `burst_frames`.
///
/// On error nothing is written to `out_handle`.
///
/// # Safety
/// `out_handle` must be a valid, aligned, writable pointer to a `*mut AureliaSession`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_create_with_burst(
    sample_rate: f64,
    burst_frames: u32,
    out_handle: *mut *mut AureliaSession,
) -> i32 {
    catch_status(|| {
        if out_handle.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        let burst = if burst_frames == 0 {
            DEFAULT_BURST_FRAMES
        } else {
            burst_frames as usize
        };
        match AureliaSession::try_new_with_config(JitterConfig::new(sample_rate, burst)) {
            Ok(session) => {
                let raw = Box::into_raw(Box::new(session));
                // SAFETY: `out_handle` was checked non-null and caller guarantees it is writable.
                unsafe {
                    ptr::write(out_handle, raw);
                }
                STATUS_OK
            }
            Err(err) => err.code,
        }
    })
}

/// Moves the [`AudioHalf`] out of `handle` into `*out_audio` and resets capture counters to 0.
///
/// Returns `STATUS_AUDIO_TAKEN (-104)` if already taken.
///
/// # Safety
/// `handle` must be a live control-thread session pointer; `out_audio` must be valid and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_take_audio(handle: *mut AureliaSession, out_audio: *mut *mut AudioHalf) -> i32 {
    catch_status(|| {
        if handle.is_null() {
            return STATUS_INVALID_HANDLE;
        }
        if out_audio.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: `handle` is non-null and exclusively owned by the control thread.
        let session = unsafe { &mut *handle };
        match session.take_audio() {
            Ok(audio) => {
                let raw = Box::into_raw(audio);
                // SAFETY: `out_audio` was checked non-null and caller guarantees it is writable.
                unsafe {
                    ptr::write(out_audio, raw);
                }
                STATUS_OK
            }
            Err(err) => session.record_error(&err),
        }
    })
}

/// Processes planar stereo `f32` audio in place on the audio thread (zero locks, zero heap).
///
/// # Safety
/// `audio` must be a live pointer from `aurelia_take_audio` used exclusively on the audio thread.
/// `left` and `right` must be non-overlapping, valid, writable buffers of at least `frames` `f32`s
/// when `frames > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_process(audio: *mut AudioHalf, left: *mut f32, right: *mut f32, frames: usize) -> i32 {
    catch_status(|| {
        if audio.is_null() {
            return STATUS_INVALID_HANDLE;
        }
        if frames == 0 {
            return STATUS_OK;
        }
        if left.is_null() || right.is_null() || ptr::eq(left, right) {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: `audio` is exclusively owned by the audio thread until `aurelia_return_audio`.
        let half = unsafe { &mut *audio };
        // SAFETY: `left` and `right` are non-null, non-aliasing, and valid for `frames` `f32`s.
        let (l, r) = unsafe {
            (
                std::slice::from_raw_parts_mut(left, frames),
                std::slice::from_raw_parts_mut(right, frames),
            )
        };
        half.process_planar(l, r);
        STATUS_OK
    })
}

/// Pulls audio from the SPSC jitter ring (or internal 440 Hz tone), processes it through the
/// engine, and writes interleaved stereo `f32` frames to `interleaved` (zero locks, zero heap).
///
/// # Safety
/// `audio` must be a live pointer from `aurelia_take_audio` used exclusively on the audio thread.
/// `interleaved` must be valid and writable for `frames * 2` `f32` samples when `frames > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_process_interleaved_from_ring(
    audio: *mut AudioHalf,
    interleaved: *mut f32,
    frames: usize,
) -> i32 {
    catch_status(|| {
        if audio.is_null() {
            return STATUS_INVALID_HANDLE;
        }
        if frames == 0 {
            return STATUS_OK;
        }
        let Some(samples) = frames.checked_mul(2) else {
            return STATUS_INVALID_ARGUMENT;
        };
        if interleaved.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: `audio` is exclusively owned by the audio thread until `aurelia_return_audio`.
        let half = unsafe { &mut *audio };
        // SAFETY: `interleaved` is non-null and valid for `frames * 2` writable `f32`s.
        let out = unsafe { std::slice::from_raw_parts_mut(interleaved, samples) };
        half.process_interleaved_from_ring(out, frames);
        STATUS_OK
    })
}

/// Returns a previously taken [`AudioHalf`] back to `handle` after the audio stream has stopped.
///
/// # Safety
/// `handle` must be a live control-thread session pointer. `audio` must be the exact pointer
/// returned by `aurelia_take_audio` for `handle`, and no audio callback may access it anymore.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_return_audio(handle: *mut AureliaSession, audio: *mut AudioHalf) -> i32 {
    catch_status(|| {
        if handle.is_null() || audio.is_null() {
            return STATUS_INVALID_HANDLE;
        }
        // SAFETY: `handle` is non-null and owned exclusively by the control thread.
        let session = unsafe { &mut *handle };
        // SAFETY: `audio` was allocated via `Box::into_raw` in `aurelia_take_audio` and the
        // audio stream has stopped, so no other thread holds a reference to it.
        let boxed = unsafe { Box::from_raw(audio) };
        match session.return_audio(boxed) {
            Ok(()) => STATUS_OK,
            Err((err, returned)) => {
                // Re-leak foreign/duplicate handle instead of freeing memory we do not own.
                let _ = Box::into_raw(returned);
                session.record_error(&err)
            }
        }
    })
}

/// Moves the [`CaptureHalf`] out of `handle` into `*out_capture`.
///
/// Returns `STATUS_AUDIO_TAKEN (-104)` if already taken.
///
/// # Safety
/// `handle` must be a live control-thread session pointer; `out_capture` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_take_capture(handle: *mut AureliaSession, out_capture: *mut *mut CaptureHalf) -> i32 {
    catch_status(|| {
        if handle.is_null() {
            return STATUS_INVALID_HANDLE;
        }
        if out_capture.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: `handle` is non-null and owned exclusively by the control thread.
        let session = unsafe { &mut *handle };
        match session.take_capture() {
            Ok(capture) => {
                let raw = Box::into_raw(capture);
                // SAFETY: `out_capture` was checked non-null and caller guarantees it is writable.
                unsafe {
                    ptr::write(out_capture, raw);
                }
                STATUS_OK
            }
            Err(err) => session.record_error(&err),
        }
    })
}

/// Pushes interleaved stereo `f32` capture frames into the SPSC jitter ring without blocking.
///
/// If `out_written` is non-null, writes the number of stereo frames accepted.
///
/// # Safety
/// `capture` must be a live pointer from `aurelia_take_capture` used exclusively on the capture
/// thread. `interleaved` must be valid for `frames * 2` readable `f32`s when `frames > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_push_capture_interleaved(
    capture: *mut CaptureHalf,
    interleaved: *const f32,
    frames: usize,
    out_written: *mut usize,
) -> i32 {
    catch_status(|| {
        if capture.is_null() {
            return STATUS_INVALID_HANDLE;
        }
        let Some(samples) = frames.checked_mul(2) else {
            return STATUS_INVALID_ARGUMENT;
        };
        if frames > 0 && interleaved.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: `capture` is owned exclusively by the capture thread until returned.
        let half = unsafe { &mut *capture };
        let written = if frames == 0 {
            0
        } else {
            // SAFETY: `interleaved` is non-null and valid for `frames * 2` readable `f32`s.
            let slice = unsafe { std::slice::from_raw_parts(interleaved, samples) };
            half.push_interleaved(slice)
        };
        if !out_written.is_null() {
            // SAFETY: `out_written` was checked non-null and caller guarantees it is writable.
            unsafe {
                ptr::write(out_written, written);
            }
        }
        STATUS_OK
    })
}

/// Returns a previously taken [`CaptureHalf`] back to `handle` after the capture thread joined.
///
/// # Safety
/// `handle` must be a live control-thread session pointer. `capture` must be the pointer returned
/// by `aurelia_take_capture` for `handle`, and the capture thread must have stopped.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_return_capture(handle: *mut AureliaSession, capture: *mut CaptureHalf) -> i32 {
    catch_status(|| {
        if handle.is_null() || capture.is_null() {
            return STATUS_INVALID_HANDLE;
        }
        // SAFETY: `handle` is non-null and owned exclusively by the control thread.
        let session = unsafe { &mut *handle };
        // SAFETY: `capture` was allocated via `Box::into_raw` and the capture thread has joined.
        let boxed = unsafe { Box::from_raw(capture) };
        match session.return_capture(boxed) {
            Ok(()) => STATUS_OK,
            Err((err, returned)) => {
                let _ = Box::into_raw(returned);
                session.record_error(&err)
            }
        }
    })
}

/// Destroys `handle` if both audio and capture halves have been returned.
///
/// Refuses with `STATUS_AUDIO_TAKEN (-104)` without freeing anything if either half is still out.
///
/// # Safety
/// `handle` must be a valid live pointer from `aurelia_create` not yet destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_try_destroy(handle: *mut AureliaSession) -> i32 {
    catch_status(|| {
        if handle.is_null() {
            return STATUS_INVALID_HANDLE;
        }
        // SAFETY: `handle` is non-null and owned exclusively by the control thread.
        let can_free = unsafe { (*handle).can_destroy() };
        if !can_free {
            return STATUS_AUDIO_TAKEN;
        }
        // SAFETY: Both halves are inside the session and no audio/capture thread holds pointers
        // into it; reclaiming the `Box` drops all resources cleanly.
        let _ = unsafe { Box::from_raw(handle) };
        STATUS_OK
    })
}

/// Writes the 14 contract meter `f32` values into `out_meters[0..14]`.
///
/// # Safety
/// `handle` must be a live control-thread session pointer; `out_meters` must be valid for 14 `f32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_meters(handle: *const AureliaSession, out_meters: *mut f32) -> i32 {
    catch_status(|| {
        if out_meters.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: `handle` is checked for null inside `with_session_ref` and read on control thread.
        let Some(values) = (unsafe { with_session_ref(handle, AureliaSession::read_meters) }) else {
            return STATUS_INVALID_HANDLE;
        };
        // SAFETY: `out_meters` is non-null and caller guarantees room for `METERS_LEN` (14) `f32`s.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_meters, METERS_LEN) };
        dst.copy_from_slice(&values);
        STATUS_OK
    })
}

/// Writes the 4 contract capture/jitter `u32` counters into `out_stats[0..4]`.
///
/// # Safety
/// `handle` must be a live control-thread session pointer; `out_stats` must be valid for 4 `u32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_capture_stats(handle: *const AureliaSession, out_stats: *mut u32) -> i32 {
    catch_status(|| {
        if out_stats.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: `handle` is checked for null inside `with_session_ref` and read on control thread.
        let Some(values) = (unsafe { with_session_ref(handle, AureliaSession::read_capture_stats) }) else {
            return STATUS_INVALID_HANDLE;
        };
        // SAFETY: `out_stats` is non-null and caller guarantees room for `CAPTURE_STATS_LEN` (4) `u32`s.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_stats, CAPTURE_STATS_LEN) };
        dst.copy_from_slice(&values);
        STATUS_OK
    })
}

/// Enables (`enabled != 0`) or disables (`enabled == 0`) the internal 440 Hz `-18 dBFS` test tone.
///
/// # Safety
/// `handle` must be a live control-thread session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aurelia_set_test_tone(handle: *const AureliaSession, enabled: i32) -> i32 {
    catch_status(|| {
        // SAFETY: `handle` is checked for null inside `with_session_ref` and only stores an atomic.
        let Some(()) = (unsafe { with_session_ref(handle, |s| s.set_test_tone(enabled != 0)) }) else {
            return STATUS_INVALID_HANDLE;
        };
        STATUS_OK
    })
}
