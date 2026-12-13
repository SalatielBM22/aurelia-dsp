// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Android JNI control entrypoints (stages, parameters, EQ, dynamics, IR, GraphicEQ, Faust)
//! for `com.smacoustics.aurelia.AureliaNative`.

use aurelia_core::EqBand;
use jni::JNIEnv;
use jni::objects::{JByteArray, JClass, JDoubleArray, JFloatArray, JIntArray, JString};
use jni::sys::{jboolean, jdouble, jfloat, jint, jlong};

use crate::codes::{
    dither_profile_from_code, eq_mode_from_code, filter_family_from_code, filter_order_from_code, stage_from_index,
};
use crate::ffi::jni_api::{read_jstring, to_session};
use crate::ffi::{catch_status, with_session_mut};
use crate::session::AureliaSession;
use crate::status::{STATUS_INVALID_ARGUMENT, STATUS_OK};

/// `AureliaNative.nativeSetStageEnabled(handle, stageIndex, enabled)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeSetStageEnabled(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    stage_index: jint,
    enabled: jboolean,
) -> jint {
    catch_status(|| {
        // SAFETY: Single control thread owns `handle`.
        unsafe {
            with_session_mut(to_session(handle), |s| {
                let stage = stage_from_index(stage_index)?;
                s.set_stage_enabled(stage, enabled != 0)
            })
        }
    })
}

/// `AureliaNative.nativeMoveStage(handle, fromIndex, toIndex)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeMoveStage(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    from_index: jint,
    to_index: jint,
) -> jint {
    catch_status(|| {
        let (Ok(from), Ok(to)) = (usize::try_from(from_index), usize::try_from(to_index)) else {
            return STATUS_INVALID_ARGUMENT;
        };
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), |s| s.move_stage(from, to)) }
    })
}

/// `AureliaNative.nativeSetParam(handle, stageIndex, paramIndex, value)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeSetParam(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    stage_index: jint,
    param_index: jint,
    value: jfloat,
) -> jint {
    catch_status(|| {
        let Ok(index) = usize::try_from(param_index) else {
            return STATUS_INVALID_ARGUMENT;
        };
        // SAFETY: Single control thread owns `handle`.
        unsafe {
            with_session_mut(to_session(handle), |s| {
                let stage = stage_from_index(stage_index)?;
                s.set_param(stage, index, value)
            })
        }
    })
}

/// `AureliaNative.nativeSetPostGainDb(handle, gainDb)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeSetPostGainDb(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    gain_db: jfloat,
) -> jint {
    catch_status(|| {
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), |s| s.set_post_gain_db(gain_db)) }
    })
}

/// `AureliaNative.nativeSetEqBands(...)` taking parallel primitive arrays.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeSetEqBands(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    enabled: JIntArray<'_>,
    modes: JIntArray<'_>,
    families: JIntArray<'_>,
    orders: JIntArray<'_>,
    freqs_hz: JDoubleArray<'_>,
    qs: JDoubleArray<'_>,
    gains_db: JDoubleArray<'_>,
) -> jint {
    catch_status(|| {
        if enabled.is_null()
            || modes.is_null()
            || families.is_null()
            || orders.is_null()
            || freqs_hz.is_null()
            || qs.is_null()
            || gains_db.is_null()
        {
            return STATUS_INVALID_ARGUMENT;
        }
        let Ok(n) = env.get_array_length(&enabled) else {
            return STATUS_INVALID_ARGUMENT;
        };
        if n < 0
            || env.get_array_length(&modes).ok() != Some(n)
            || env.get_array_length(&families).ok() != Some(n)
            || env.get_array_length(&orders).ok() != Some(n)
            || env.get_array_length(&freqs_hz).ok() != Some(n)
            || env.get_array_length(&qs).ok() != Some(n)
            || env.get_array_length(&gains_db).ok() != Some(n)
        {
            return STATUS_INVALID_ARGUMENT;
        }
        let count = n as usize;
        let (mut en, mut md, mut fm, mut ord) = (
            vec![0i32; count],
            vec![0i32; count],
            vec![0i32; count],
            vec![0i32; count],
        );
        let (mut fr, mut qv, mut gn) = (vec![0.0f64; count], vec![0.0f64; count], vec![0.0f64; count]);
        if env.get_int_array_region(&enabled, 0, &mut en).is_err()
            || env.get_int_array_region(&modes, 0, &mut md).is_err()
            || env.get_int_array_region(&families, 0, &mut fm).is_err()
            || env.get_int_array_region(&orders, 0, &mut ord).is_err()
            || env.get_double_array_region(&freqs_hz, 0, &mut fr).is_err()
            || env.get_double_array_region(&qs, 0, &mut qv).is_err()
            || env.get_double_array_region(&gains_db, 0, &mut gn).is_err()
        {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Single control thread owns `handle`.
        unsafe {
            with_session_mut(to_session(handle), |s| {
                let mut bands = Vec::with_capacity(count);
                for i in 0..count {
                    bands.push(EqBand {
                        enabled: en[i] != 0,
                        mode: eq_mode_from_code(md[i])?,
                        family: filter_family_from_code(fm[i])?,
                        order: filter_order_from_code(ord[i])?,
                        freq_hz: fr[i],
                        q: qv[i],
                        gain_db: gn[i],
                    });
                }
                s.set_eq_bands(bands)
            })
        }
    })
}

/// `AureliaNative.nativeEvalEqMagnitude(handle, freqsHz, outMag)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeEvalEqMagnitude(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    freqs_hz: JFloatArray<'_>,
    out_mag: JFloatArray<'_>,
) -> jint {
    catch_status(|| {
        if freqs_hz.is_null() || out_mag.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        let (Ok(nf), Ok(nm)) = (env.get_array_length(&freqs_hz), env.get_array_length(&out_mag)) else {
            return STATUS_INVALID_ARGUMENT;
        };
        if nf < 0 || nf != nm {
            return STATUS_INVALID_ARGUMENT;
        }
        let mut freqs = vec![0.0f32; nf as usize];
        let mut mags = vec![0.0f32; nf as usize];
        if env.get_float_array_region(&freqs_hz, 0, &mut freqs).is_err() {
            return STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Single control thread owns `handle`.
        let status = unsafe { with_session_mut(to_session(handle), |s| s.eval_eq_magnitude(&freqs, &mut mags)) };
        if status != STATUS_OK {
            return status;
        }
        env.set_float_array_region(&out_mag, 0, &mags)
            .map_or(STATUS_INVALID_ARGUMENT, |_| STATUS_OK)
    })
}

/// `AureliaNative.nativeSetLeveler(handle, enabled, targetLufs, maxBoostDb)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeSetLeveler(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    enabled: jboolean,
    target_lufs: jfloat,
    max_boost_db: jfloat,
) -> jint {
    catch_status(|| {
        // SAFETY: Single control thread owns `handle`.
        unsafe {
            with_session_mut(to_session(handle), |s| {
                s.set_leveler(enabled != 0, target_lufs, max_boost_db)
            })
        }
    })
}

/// `AureliaNative.nativeResetLoudness(handle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeResetLoudness(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    catch_status(|| {
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), AureliaSession::reset_loudness) }
    })
}

/// `AureliaNative.nativeSetLimiter(handle, enabled, ceilingDb, releaseMs, lookaheadMs)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeSetLimiter(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    enabled: jboolean,
    ceiling_db: jfloat,
    release_ms: jfloat,
    lookahead_ms: jfloat,
) -> jint {
    catch_status(|| {
        // SAFETY: Single control thread owns `handle`.
        unsafe {
            with_session_mut(to_session(handle), |s| {
                s.set_limiter(enabled != 0, ceiling_db, release_ms, lookahead_ms)
            })
        }
    })
}

/// `AureliaNative.nativeSetDither(handle, enabled, bits, profileCode)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeSetDither(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    enabled: jboolean,
    bits: jint,
    profile_code: jint,
) -> jint {
    catch_status(|| {
        let Ok(bits_u32) = u32::try_from(bits) else {
            return STATUS_INVALID_ARGUMENT;
        };
        // SAFETY: Single control thread owns `handle`.
        unsafe {
            with_session_mut(to_session(handle), |s| {
                let profile = dither_profile_from_code(profile_code)?;
                s.set_dither(enabled != 0, bits_u32, profile)
            })
        }
    })
}

/// `AureliaNative.nativeLoadIrWavBytes(handle, wavBytes)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeLoadIrWavBytes(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    wav_bytes: JByteArray<'_>,
) -> jint {
    catch_status(|| {
        if wav_bytes.is_null() {
            return STATUS_INVALID_ARGUMENT;
        }
        let Ok(bytes) = env.convert_byte_array(wav_bytes) else {
            return STATUS_INVALID_ARGUMENT;
        };
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), |s| s.load_ir_wav_bytes(&bytes)) }
    })
}

/// `AureliaNative.nativeLoadGraphicEq(handle, text, irLen)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeLoadGraphicEq(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    text: JString<'_>,
    ir_len: jint,
) -> jint {
    catch_status(|| {
        let Ok(len) = usize::try_from(ir_len) else {
            return STATUS_INVALID_ARGUMENT;
        };
        let text = match read_jstring(&mut env, &text) {
            Ok(v) => v,
            Err(code) => return code,
        };
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), |s| s.load_graphic_eq(&text, len)) }
    })
}

/// `AureliaNative.nativeClearIr(handle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeClearIr(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    catch_status(|| {
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), AureliaSession::clear_ir) }
    })
}

/// `AureliaNative.nativeLoadFaust(handle, name, source)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeLoadFaust(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    name: JString<'_>,
    source: JString<'_>,
) -> jint {
    catch_status(|| {
        let name = match read_jstring(&mut env, &name) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let source = match read_jstring(&mut env, &source) {
            Ok(v) => v,
            Err(code) => return code,
        };
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), |s| s.load_faust(&name, &source)) }
    })
}

/// `AureliaNative.nativeClearFaust(handle)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeClearFaust(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    catch_status(|| {
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), AureliaSession::clear_faust) }
    })
}

/// `AureliaNative.nativeSetLiveParamByIndex(handle, index, value)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_smacoustics_aurelia_AureliaNative_nativeSetLiveParamByIndex(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    index: jint,
    value: jdouble,
) -> jint {
    catch_status(|| {
        let Ok(idx) = usize::try_from(index) else {
            return STATUS_INVALID_ARGUMENT;
        };
        // SAFETY: Single control thread owns `handle`.
        unsafe { with_session_mut(to_session(handle), |s| s.set_live_param_by_index(idx, value)) }
    })
}
