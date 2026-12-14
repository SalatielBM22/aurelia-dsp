# Changelog

All notable changes to AureliaDSP are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Native unordered `timeless-fft` NUPC convolver (`crates/aurelia-host/src/convolver/`: `TimeLessNupcConvolver`, `PreparedIr`, Wefers practical schedule with collision-free staggers, L1d 4K-aliasing stride padding, 64-tap `fearless_simd` direct FIR head, zero `unsafe`, zero heap allocations in audio), integrated into `StereoIr` with `Arc<PreparedIr>` spectrum sharing across primary and spare pairs (-24% to -48% isolated convolver load and -18% `StereoIr` memory at 65536 taps on ARM64).
- `StereoConvolverSlot<'a>` in `aurelia-core` generalizing `HostSlots<'a, L>::convolver` to `&mut dyn ConvolverNode`, plus `aurelia_hotloop_convolver_timeless` audited by `scripts/check_asm.py` (`aurelia_host::convolver::*`).
- True multiband time/frequency compressor (`crates/aurelia-core/src/dsp/compressor/`):
  - `TimeLr4` (`time_lr4.rs`): zero-latency 4th-order Linkwitz-Riley (24 dB/oct) parallel 3-band crossover with 2nd-order All-Pass (`AP2`) phase alignment in `f64` (unity sum flat to `< 1e-10 dB` across 20 Hz–20 kHz).
  - Canonical Giannoulis 2012 log-domain ballistics (`ballistics.rs`) with configurable detector `time constant` (`0.0..=100.0 ms`, default `10.0 ms`; `<= 0.05 ms` instantaneous peak preserving `0.5 ms` attacks).
  - Three `fearless_simd`-vectorized spectral transforms (`spectral.rs`, `spectral_simd.rs`, `dual_res.rs`) across 4 granularities (`512`/`1024`/`2048`/`4096` base at 48 kHz, up to `16384`): `SpectralTightWola`, `SpectralPseudoMr`, and `SpectralDualRes` (parallel `N` low/mid + `N/4` high aligned by exact `3N/4` delay line with complementary residual synthesis, achieving `139–140 dB` reconstruction SNR in `f32`).
  - `Compressor3::spectral_fft_sizes(fs)` for upfront `TimeLessFftBackend` pre-planning, `ChainState` backward-compatibility mapping legacy `Compressor.frequency domain` to `transform`, Android UI discrete selectors for `transform` and `granularity` + `time constant` slider, dedicated `asm_hotloops` (`_lr4`, `_wola`, `_dual_res`), and 186-bit `mpmath` oracle section 8.
- `crates/aurelia-jni`: C ABI (`include/aurelia_audio.h`) and Android JNI bridge implementing `docs/FFI_CONTRACT.md` 1:1, with a wait-free SPSC stereo jitter buffer (`rtrb`: 2-burst prefill, fade-out underrun, non-blocking overrun, 1 s >3-burst drift drop, saturating `u32` counters), built-in 440 Hz `-18 dBFS` diagnostic test tone, `StereoIr::from_wav_bytes` WAV resampling, `ChainState` preset round-trip, lightweight JSON metadata (`Stage::ALL`, EQ curve), optional `faust` feature (`FaustBackend::Interp` only, off by default), and multi-threaded zero-alloc real-time tests.
- `android/`: minimal Android app (`minSdk = 29`, `targetSdk = 35`, `arm64-v8a`) integrating Google Oboe (`oboe_engine.cpp`), `AudioPlaybackCapture` (`AudioCaptureThread`), a foreground service with strict teardown and route-change preset/IR recovery (`AureliaForegroundService`), ~100 ms debounced heavy control coordination (`ControlCoordinator`), and a lightweight diagnostic UI (`MainActivity`), plus `scripts/build_android_libs.sh` and `android/README.md`.
- CI job `android-aarch64-lib`: cross-compiles `libaurelia_jni.so` for `aarch64-linux-android`, verifies `SONAME` and exported C/JNI symbols, builds `:app:assembleDebug`, and uploads the debug APK artifact.
- `LICENSE` (GNU AGPL v3.0 text), this changelog and a pull request template.
- `docs/FFI_CONTRACT.md`: status codes, meters, handle lifetime, jitter buffer, IR files and Faust policy for the JNI layer.
- Impulse responses from WAV files: `decode_wav_stereo` (PCM 16/24/32-bit, float 32-bit, mono or stereo, also extensible), `resample_ir` and `resample_lead` (Kaiser-windowed sinc in `f64`), `StereoIr::from_wav_bytes`, and `AureliaError::InvalidIr` / `InvalidWav`.
- Oracle sections 6 and 7: the minimum phase of the EQ FIR by Kolmogorov quadrature without any FFT, and the resampler at 44.1 -> 48 kHz and 96 -> 48 kHz.
- `scripts/check_hygiene.py`: CI refuses secrets, local paths and host names, internal agent documents, private repository names, third-party trademarks and Rust files over the size budget (550 lines under `src/`, 600 anywhere).

### Changed
- **Strict 1× WCET Mute-Swap for structural transitions (`aurelia-core` + `aurelia-host`):**
  - Reordering active stages (`ChainOrder`), changing `Compressor3` `transform`/`granularity`, and replacing host processors (`Command::ImpulseResponse`, `Command::LiveNode`) now run a deterministic 5 ms half-cosine (`C^1`) fade-out → swap at silence (clearing downstream signal buffers while preserving `Compressor3` gain reduction) → silent warm-up when `settle > 0` → 5 ms half-cosine fade-in with $C^1$ input ramping, guaranteeing **strict 1× worst-case CPU** (no stage ever executes twice on the same sample).
  - Parameter ramps (20 ms), EQ glide, and single-stage bypass toggles (`StageSet` in `run_slot`, 10 ms smooth-step crossfade against its own delay line) remain 100% continuous without any volume dip.
  - Pre-1.0 core API cleanup: removed `SpareConvolvers`, `HostSlots::{spare_convolver, spare_live}`, `Replacement::Crossfade`, `AureliaCore::{uses_spare, replacing}`, `LiveDspNode::twin`, `StereoIr` spare convolvers, `Engine::{old_ir, old_live}`, and `FaustLiveNode::twin`. `docs/FFI_CONTRACT.md` and `aurelia-jni` C/JNI ABI are unchanged.
  - Memory & stack reductions at 48 kHz: `size_of::<AureliaCore>()` `49.5 -> 30.9 KiB` (`-37.6%`), `core_workspace_len` `674 -> 337 KiB` (`-50.0%`), `StereoIr` 65536 taps `4282 -> 2142 KiB` (`L==R` shared `Arc<PreparedIr>`, `-50.0%`) / `2685 KiB` (true stereo, `-37.3%`), max AArch64 stack frame in `check_asm.py` `1744 -> 960 B` (`-45.0%`; `run_swap` = `256 B`).
- `timeless-fft` pinned to `c469b48` (formal audit fixes).
- The assembly audit counts only real cycles of the control-flow graph as loops.
- The CLA check is a read-only `pull_request` workflow: the maintainer and bots pass, anyone else checks the CLA box of the pull request template. It replaces a `pull_request_target` workflow built on an archived action, which GitHub no longer starts on public repositories by default.
- `aurelia-host` builds and tests without the `faust` feature, and CI checks it.
- `dsp/eq.rs`, `runtime/engine.rs` and `fir/eq_fir.rs` split into submodules; public paths are unchanged.
- The minimum-phase FIR design names its transform: the discrete Hilbert transform (DHilbT) of the log magnitude, not the Hartley transform.

### Removed
- Internal planning documents; the literature they cited is under References in `docs/ARCHITECTURE_AND_LIMITATIONS.md`.

## [0.1.0] - 2026-12-13

State of `main` after pull requests #1 to #10.

### Added
- `aurelia-core` (`#![no_std]`, no `alloc`, `#![forbid(unsafe_code)]`): a reorderable chain of nine stages (saturator, EQ, convolver, live node, virtual bass, crossfeed, widener, FDN reverb, three-band compressor in the time or frequency domain) between a BS.1770-5 leveler and a true-peak lookahead limiter with TPDF dither; a real-time kernel that crossfades moves, switches and replacements without holes or clicks; latency that follows the compressor's domain.
- `aurelia-host`: `Engine`/`Controller` over wait-free queues, `AureliaError`, `ChainState` presets, FIR design (linear, minimum and arbitrary phase, WLS), spectral factorization, AutoEq GraphicEQ, Faust live programs, and the `timeless-fft` backend of the convolver.
- `aurelia-owned`, the only `unsafe` code, checked under Miri.
- CI: formatting, SPDX headers, docs, bare-metal ARM64 and Cortex-M builds, clippy and tests on x86-64 and ARM64, a hot-loop assembly audit and a 186-bit `mpmath` oracle.
