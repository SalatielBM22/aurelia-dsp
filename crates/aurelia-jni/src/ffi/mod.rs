// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Unsafe FFI boundary (`C ABI` and `Android JNI`) with `catch_unwind` panic guards.
//!
//! This module is the **only** location inside `crates/aurelia-jni/src/` permitted to use `unsafe`.

pub mod c_api;
pub mod jni_api;
pub mod jni_controls;

use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::session::AureliaSession;
use crate::status::{BridgeResult, STATUS_INVALID_HANDLE, STATUS_OK, STATUS_PANIC};

/// Runs a boundary closure returning an `i32` status code inside `catch_unwind`.
/// Any caught Rust panic maps to `STATUS_PANIC (-102)`.
#[inline]
pub(crate) fn catch_status<F: FnOnce() -> i32>(f: F) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(STATUS_PANIC)
}

/// Runs a session mutation through a raw pointer, recording any error message in `last_error`.
///
/// # Safety
/// `handle` must be either null or a valid, live pointer returned by `aurelia_create` /
/// `nativeCreate` and accessed exclusively from the single control thread.
pub(crate) unsafe fn with_session_mut<F>(handle: *mut AureliaSession, f: F) -> i32
where
    F: FnOnce(&mut AureliaSession) -> BridgeResult,
{
    if handle.is_null() {
        return STATUS_INVALID_HANDLE;
    }
    // SAFETY: Caller guarantees `handle` is a valid, non-aliased `AureliaSession` pointer
    // used strictly on the single control thread until `aurelia_try_destroy`.
    let session = unsafe { &mut *handle };
    match f(session) {
        Ok(()) => STATUS_OK,
        Err(err) => session.record_error(&err),
    }
}

/// Runs a read-only session query through a raw pointer.
///
/// # Safety
/// `handle` must be either null or a valid, live pointer returned by `aurelia_create` /
/// `nativeCreate` and accessed exclusively from the single control thread.
pub(crate) unsafe fn with_session_ref<R, F>(handle: *const AureliaSession, f: F) -> Option<R>
where
    F: FnOnce(&AureliaSession) -> R,
{
    if handle.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `handle` is a valid `AureliaSession` pointer accessed
    // exclusively from the single control thread.
    let session = unsafe { &*handle };
    Some(f(session))
}
