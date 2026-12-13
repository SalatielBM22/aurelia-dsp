// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Android JNI lifecycle, wait-free capture push, telemetry, presets, and metadata entrypoints
//! for `com.smacoustics.aurelia.AureliaNative`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use jni::JNIEnv;
use jni::objects::{JByteBuffer, JClass, JFloatArray, JIntArray, JLongArray, JString};
use jni::sys::{jboolean, jdouble, jint, jlong, jstring};

use crate::ffi::c_api::{
    aurelia_create_with_burst, aurelia_return_audio, aurelia_return_capture, aurelia_set_test_tone, aurelia_take_audio,
    aurelia_take_capture, aurelia_try_destroy,
};
use crate::ffi::{catch_status, with_session_mut, with_session_ref};
use crate::jitter::{AudioHalf, CaptureHalf};
use crate::metadata::describe_stages_json;
use crate::session::AureliaSession;
use crate::status::{CAPTURE_STATS_LEN, METERS_LEN, STATUS_INVALID_ARGUMENT, STATUS_INVALID_HANDLE, STATUS_OK};

#[inline]
pub(crate) fn to_session(handle: jlong) -> *mut AureliaSession {
    handle as usize as *mut AureliaSession
}

#[inline]
pub(crate) fn to_jstring(env: &JNIEnv<'_>, text: &str) -> jstring {
    env.new_string(text).map(JString::into_raw).unwrap_or(ptr::null_mut())
}

#[inline]
pub(crate) fn catch_jstring<F: FnOnce() -> jstring>(f: F) -> jstring {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(ptr::null_mut())
}

pub(crate) fn read_jstring(env: &mut JNIEnv<'_>, s: &JString<'_>) -> Result<String, jint> {
    if s.is_null() {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    env.get_string(s).map(Into::into).map_err(|_| STATUS_INVALID_ARGUMENT)
}

fn write_handle_out(env: &JNIEnv<'_>, out: &JLongArray<'_>, value: jlong) -> jint {
    if out.is_null() {
        return STATUS_INVALID_ARGUMENT;
    }
    match env.get_array_length(out) {
        Ok(len) if len >= 1 => env
            .set_long_array_region(out, 0, &[value])
            .map_or(STATUS_INVALID_ARGUMENT, |_| STATUS_OK),
        _ => STATUS_INVALID_ARGUMENT,
    }
}

/// `AureliaNative.nativeCreate(sampleRate, burstFrames, outHandle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeCreate(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    sample_rate: jdouble,
    burst_frames: jint,
    out_handle: JLongArray<'_>,
) -> jint {
    catch_status(|| {
        if burst_frames < 0 || out_handle.is_null() || env.get_array_length(&out_handle).unwrap_or(0) < 1 {
            return STATUS_INVALID_ARGUMENT;
        }
        let mut raw: *mut AureliaSession = ptr::null_mut();
        // SAFETY: `&mut raw` is a valid aligned stack slot for `aurelia_create_with_burst`.
        let status = unsafe { aurelia_create_with_burst(sample_rate, burst_frames as u32, &mut raw) };
        if status != STATUS_OK {
            return status;
        }
        let wr = write_handle_out(&env, &out_handle, raw as usize as jlong);
        if wr != STATUS_OK {
            // SAFETY: `raw` was just created and has not been exposed anywhere else.
            let _ = unsafe { aurelia_try_destroy(raw) };
        }
        wr
    })
}

/// `AureliaNative.nativeTakeAudio(handle, outAudio)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeTakeAudio(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    out_audio: JLongArray<'_>,
) -> jint {
    catch_status(|| {
        if out_audio.is_null() || env.get_array_length(&out_audio).unwrap_or(0) < 1 {
            return STATUS_INVALID_ARGUMENT;
        }
        let mut raw: *mut AudioHalf = ptr::null_mut();
        // SAFETY: `handle` is validated for null in `aurelia_take_audio`; `&mut raw` is valid.
        let status = unsafe { aurelia_take_audio(to_session(handle), &mut raw) };
        if status != STATUS_OK {
            return status;
        }
        let wr = write_handle_out(&env, &out_audio, raw as usize as jlong);
        if wr != STATUS_OK {
            // SAFETY: `raw` was just taken from `handle` and has not started on any audio thread.
            let _ = unsafe { aurelia_return_audio(to_session(handle), raw) };
        }
        wr
    })
}

/// `AureliaNative.nativeReturnAudio(handle, audioHandle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeReturnAudio(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    audio_handle: jlong,
) -> jint {
    catch_status(|| {
        // SAFETY: Caller enforces stream stop/close before returning `audio_handle`.
        unsafe { aurelia_return_audio(to_session(handle), audio_handle as usize as *mut AudioHalf) }
    })
}

/// `AureliaNative.nativeTakeCapture(handle, outCapture)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeTakeCapture(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    out_capture: JLongArray<'_>,
) -> jint {
    catch_status(|| {
        if out_capture.is_null() || env.get_array_length(&out_capture).unwrap_or(0) < 1 {
            return STATUS_INVALID_ARGUMENT;
        }
        let mut raw: *mut CaptureHalf = ptr::null_mut();
        // SAFETY: `handle` is validated for null in `aurelia_take_capture`; `&mut raw` is valid.
        let status = unsafe { aurelia_take_capture(to_session(handle), &mut raw) };
        if status != STATUS_OK {
            return status;
        }
        let wr = write_handle_out(&env, &out_capture, raw as usize as jlong);
        if wr != STATUS_OK {
            // SAFETY: `raw` was just taken from `handle` and has not started on any capture thread.
            let _ = unsafe { aurelia_return_capture(to_session(handle), raw) };
        }
        wr
    })
}

/// `AureliaNative.nativePushCapture(captureHandle, directByteBuffer, frames)` (zero-copy/GC).
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativePushCapture(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    capture_handle: jlong,
    buffer: JByteBuffer<'_>,
    frames: jint,
) -> jint {
    catch_status(|| {
        if frames < 0 || buffer.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        let ptr = capture_handle as usize as *mut CaptureHalf;
        if ptr.is_null() {
            return STATUS_INVALID_HANDLE;
        }
        let frames_usize = frames as usize;
        let Some(bytes_needed) = frames_usize.checked_mul(2 * std::mem::size_of::<f32>()) else {
            return STATUS_INVALID_ARGUMENT;
        };
        let (Ok(raw_buf), Ok(cap)) = (
            env.get_direct_buffer_address(&buffer),
            env.get_direct_buffer_capacity(&buffer),
        ) else {
            return STATUS_INVALID_ARGUMENT;
        };
        if raw_buf.is_null() || cap < bytes_needed {
            return STATUS_INVALID_ARGUMENT;
        }
        if frames_usize == 0 {
            return STATUS_OK;
        }
        // SAFETY: `capture_handle` is owned exclusively by the capture thread until returned.
        let capture = unsafe { &mut *ptr };
        if (raw_buf as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            // SAFETY: `raw_buf` is non-null, `f32`-aligned, and valid for `frames_usize * 2` floats.
            let samples = unsafe { std::slice::from_raw_parts(raw_buf.cast::<f32>(), frames_usize * 2) };
            let _ = capture.push_interleaved(samples);
        } else {
            // SAFETY: `raw_buf` is non-null and valid for `bytes_needed` readable bytes.
            let bytes = unsafe { std::slice::from_raw_parts(raw_buf, bytes_needed) };
            let _ = capture.push_interleaved_bytes(bytes);
        }
        STATUS_OK
    })
}

/// `AureliaNative.nativeReturnCapture(handle, captureHandle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeReturnCapture(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    capture_handle: jlong,
) -> jint {
    catch_status(|| {
        // SAFETY: Caller joined `AudioCaptureThread` before returning `capture_handle`.
        unsafe { aurelia_return_capture(to_session(handle), capture_handle as usize as *mut CaptureHalf) }
    })
}

/// `AureliaNative.nativeTryDestroy(handle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeTryDestroy(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    catch_status(|| {
        // SAFETY: `aurelia_try_destroy` checks null and refuses with `-104` if halves are out.
        unsafe { aurelia_try_destroy(to_session(handle)) }
    })
}

/// `AureliaNative.nativeSetTestTone(handle, enabled)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeSetTestTone(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    enabled: jboolean,
) -> jint {
    // SAFETY: `aurelia_set_test_tone` checks null and updates an atomic flag.
    unsafe { aurelia_set_test_tone(to_session(handle), i32::from(enabled != 0)) }
}

/// `AureliaNative.nativeExportPreset(handle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeExportPreset(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jstring {
    catch_jstring(|| {
        // SAFETY: Single control thread owns `handle`.
        let Some(preset) = (unsafe { with_session_ref(to_session(handle), AureliaSession::export_preset) }) else {
            return ptr::null_mut();
        };
        to_jstring(&env, &preset)
    })
}

/// `AureliaNative.nativeImportPreset(handle, presetText)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeImportPreset(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    preset_text: JString<'_>,
) -> jint {
    catch_status(|| {
        let text = match read_jstring(&mut env, &preset_text) {
            Ok(v) => v,
            Err(code) => return code,
        };
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), |s| s.import_preset(&text)) }
    })
}

/// `AureliaNative.nativeReadMeters(handle, outMeters[14])`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeReadMeters(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    out_meters: JFloatArray<'_>,
) -> jint {
    catch_status(|| {
        if out_meters.is_null() || env.get_array_length(&out_meters).unwrap_or(0) < METERS_LEN as jint {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Single control thread owns `handle`.
        let Some(meters) = (unsafe { with_session_ref(to_session(handle), AureliaSession::read_meters) }) else {
            return STATUS_INVALID_HANDLE;
        };
        env.set_float_array_region(&out_meters, 0, &meters)
            .map_or(STATUS_INVALID_ARGUMENT, |_| STATUS_OK)
    })
}

/// `AureliaNative.nativeReadCaptureStats(handle, outStats[4])`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeReadCaptureStats(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    out_stats: JIntArray<'_>,
) -> jint {
    catch_status(|| {
        if out_stats.is_null() || env.get_array_length(&out_stats).unwrap_or(0) < CAPTURE_STATS_LEN as jint {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Single control thread owns `handle`.
        let Some(stats) = (unsafe { with_session_ref(to_session(handle), AureliaSession::read_capture_stats) }) else {
            return STATUS_INVALID_HANDLE;
        };
        let as_jint: [jint; CAPTURE_STATS_LEN] = stats.map(|v| v as jint);
        env.set_int_array_region(&out_stats, 0, &as_jint)
            .map_or(STATUS_INVALID_ARGUMENT, |_| STATUS_OK)
    })
}

/// `AureliaNative.nativeDescribeStages()`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeDescribeStages(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jstring {
    catch_jstring(|| to_jstring(&env, &describe_stages_json()))
}

/// `AureliaNative.nativeDescribeState(handle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeDescribeState(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jstring {
    catch_jstring(|| {
        // SAFETY: Single control thread owns `handle`.
        let Some(json) = (unsafe { with_session_ref(to_session(handle), AureliaSession::describe_state_json) }) else {
            return ptr::null_mut();
        };
        to_jstring(&env, &json)
    })
}

/// `AureliaNative.nativeDescribeFaustControls(handle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeDescribeFaustControls(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jstring {
    catch_jstring(|| {
        // SAFETY: Single control thread owns `handle`.
        let Some(json) =
            (unsafe { with_session_ref(to_session(handle), AureliaSession::describe_faust_controls_json) })
        else {
            return ptr::null_mut();
        };
        to_jstring(&env, &json)
    })
}

/// `AureliaNative.nativeLastError(handle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeLastError(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jstring {
    catch_jstring(|| {
        // SAFETY: Single control thread owns `handle`.
        let Some(msg) = (unsafe { with_session_ref(to_session(handle), |s| s.last_error().to_owned()) }) else {
            return ptr::null_mut();
        };
        to_jstring(&env, &msg)
    })
}
