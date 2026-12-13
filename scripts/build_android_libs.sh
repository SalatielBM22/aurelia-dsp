#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Cross-compiles `crates/aurelia-jni` for `aarch64-linux-android` (--release, without `faust`
# by default) and stages `libaurelia_jni.so` + `aurelia_audio.h` inside `android/`.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="aarch64-linux-android"
API_LEVEL="${ANDROID_API_LEVEL:-29}"
EXTRA_ARGS=("$@")

cd "$ROOT_DIR"

if ! rustup target list --installed | grep -qx "$TARGET"; then
    echo "Installing Rust target $TARGET..."
    rustup target add "$TARGET"
fi

if command -v cargo-ndk >/dev/null 2>&1; then
    echo "Building aurelia-jni via cargo-ndk (arm64-v8a, platform $API_LEVEL)..."
    RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-soname,libaurelia_jni.so" \
    cargo ndk -t arm64-v8a -p "$API_LEVEL" -o android/app/src/main/jniLibs \
        build --release -p aurelia-jni "${EXTRA_ARGS[@]}"
else
    NDK_DIR="${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-${ANDROID_NDK_ROOT:-}}}"
    if [ -z "$NDK_DIR" ]; then
        echo "ERROR: Set ANDROID_NDK_HOME (or install cargo-ndk) to cross-compile for $TARGET." >&2
        exit 1
    fi
    HOST_TAG=""
    for candidate in linux-x86_64 darwin-x86_64 darwin-arm64; do
        if [ -d "$NDK_DIR/toolchains/llvm/prebuilt/$candidate/bin" ]; then
            HOST_TAG="$candidate"
            break
        fi
    done
    if [ -z "$HOST_TAG" ]; then
        echo "ERROR: Could not locate NDK LLVM toolchain inside $NDK_DIR." >&2
        exit 1
    fi
    TOOLCHAIN_BIN="$NDK_DIR/toolchains/llvm/prebuilt/$HOST_TAG/bin"
    LINKER="$TOOLCHAIN_BIN/aarch64-linux-android${API_LEVEL}-clang"
    AR="$TOOLCHAIN_BIN/llvm-ar"
    if [ ! -x "$LINKER" ]; then
        echo "ERROR: Expected NDK linker at $LINKER." >&2
        exit 1
    fi

    echo "Building aurelia-jni with NDK linker $LINKER..."
    RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-soname,libaurelia_jni.so" \
    CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$LINKER" \
    CC_aarch64_linux_android="$LINKER" \
    AR_aarch64_linux_android="$AR" \
    cargo build --release -p aurelia-jni --target "$TARGET" "${EXTRA_ARGS[@]}"

    mkdir -p android/app/src/main/jniLibs/arm64-v8a
    cp "target/$TARGET/release/libaurelia_jni.so" \
        android/app/src/main/jniLibs/arm64-v8a/libaurelia_jni.so
fi

mkdir -p android/app/src/main/jniLibs/include
cp crates/aurelia-jni/include/aurelia_audio.h \
    android/app/src/main/jniLibs/include/aurelia_audio.h

echo "Staged android/app/src/main/jniLibs/arm64-v8a/libaurelia_jni.so and aurelia_audio.h."
