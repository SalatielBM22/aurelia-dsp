# AureliaDSP Android App (Phase 5 — Minimal Oboe + AudioPlaybackCapture)

Clean-room Android application (`minSdk = 29`, `targetSdk = 35`, `arm64-v8a`) written strictly against [`docs/FFI_CONTRACT.md`](../docs/FFI_CONTRACT.md) using official Android `AudioPlaybackCaptureConfiguration`, `MediaProjection`, `AudioRecord`, and Google Oboe.

## Architecture

- **`crates/aurelia-jni`** (`libaurelia_jni.so`): Rust C ABI + Android JNI bridge, wait-free SPSC jitter buffer (`rtrb`), `ChainState` preset round-trip, `StereoIr::from_wav_bytes` WAV resampling, 14-float meters, and 4-u32 capture telemetry. Built without the `faust` feature by default (see `docs/FFI_CONTRACT.md` §6).
- **`android/app/src/main/cpp/`** (`libaurelia_oboe.so`): Low-latency shared float stereo Oboe output stream calling `aurelia_process_interleaved_from_ring()` exclusively in `onAudioReady()` (zero JNI, zero locks, zero heap allocations).
- **`android/app/src/main/java/com/smacoustics/aurelia/`**:
  - `AureliaNative.kt` / `AureliaStatus.kt`: JNI bindings and exhaustive sealed status hierarchy (`0`, `-1..-9`, `-100..-105`).
  - `ControlCoordinator.kt`: Single-control-thread serializer with latest-wins scalar coalescing and ~100 ms debounce (`Flow.debounce(100)` + `collectLatest` on `Dispatchers.Default`) for heavy IR/FIR/Faust swaps.
  - `AudioCaptureThread.kt`: `AudioPlaybackCaptureConfiguration` (`USAGE_MEDIA`, `USAGE_GAME`, `USAGE_UNKNOWN`) reading `ENCODING_PCM_FLOAT` stereo at Oboe's native rate into one reused `DirectByteBuffer` (`THREAD_PRIORITY_URGENT_AUDIO`).
  - `AureliaForegroundService.kt`: Foreground service (`mediaPlayback|mediaProjection`), strict teardown order (`AudioCaptureThread.stopAndJoin` -> `returnCapture` -> `Oboe.stopAndDestroy` -> `returnAudio` -> `tryDestroy` checking `0` -> `MediaProjection.stop`), and route/sample-rate rebuild preserving `ChainState` + last WAV IR.
  - `MainActivity.kt`: Lightweight diagnostic UI with 440 Hz test tone, dynamic 9-stage strip, live sliders, WAV IR loader, `ChainState` preset editor, and ~20 Hz `StateFlow` telemetry.

## Building & Installing

### Option 1 — Download Debug APK from GitHub Actions CI

Every run of the `android-aarch64-lib` job in `.github/workflows/ci.yml` cross-compiles `libaurelia_jni.so` for `aarch64-linux-android`, verifies exported C and JNI symbols, builds the debug APK, and publishes `aurelia-dsp-debug-apk` as a workflow artifact.

Install directly on a device:

```bash
adb install -r app-debug.apk
```

### Option 2 — Local Build (Linux/macOS with Android SDK + NDK + Gradle 8.11+)

```bash
# 1. Cross-compile Rust JNI library and stage .so + header
export ANDROID_NDK_HOME=/path/to/android-ndk
./scripts/build_android_libs.sh

# 2. Build debug APK
cd android
gradle :app:assembleDebug

# 3. Install on connected ARM64 device
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## 440 Hz Diagnostic Test Tone Mode

Tap **440 Hz Tone** on the main screen to start Oboe + AureliaDSP immediately without granting `MediaProjection` capture consent. A `-18 dBFS` 440 Hz sine wave runs directly through the full Rust DSP chain so you can verify headphones output, stage toggles, reordering, EQ, saturator, reverb, compressor, and limiter right away.

## Known `AudioPlaybackCapture` Limitations

- Requires **Android 10 (API 29+)**, `RECORD_AUDIO` runtime permission, and per-session `MediaProjection` consent.
- Only audio tagged `USAGE_MEDIA`, `USAGE_GAME`, or `USAGE_UNKNOWN` can be captured.
- Apps that set `android:allowAudioPlaybackCapture="false"` or DRM-protected streams cannot be captured by Android by design (they output silence to `AudioRecord`).
- Because `AudioPlaybackCapture` taps the mixed stream without muting the original playback path, use headphones or test with an app / local player routed cleanly when evaluating DSP changes.
- Output device changes (Bluetooth, USB DAC, wired headset) trigger Oboe `onErrorAfterClose`: the service automatically exports `ChainState`, tears down cleanly, rebuilds at the new native sample rate, and restores both the preset and the last loaded WAV IR (resampled via `StereoIr::from_wav_bytes`).
