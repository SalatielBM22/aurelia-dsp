# AureliaDSP

**AureliaDSP** is a modern, open-source (`AGPL-3.0-or-later`), real-time audio DSP engine written in **100% Safe Rust** (`#![forbid(unsafe_code)]`), designed as a ground-up successor to JamesDSP.

## Architecture & Real-Time Guarantees

- **`aurelia-core`**: `#![no_std]`, **zero `alloc`**, `#![forbid(unsafe_code)]`, zero mutexes or blocking calls on the audio thread. Supports both `f32` (with `DENORMAL_GUARD = 2^-63`) and saturating `i32` (Q1.31).
- **`aurelia-host`**: Control plane (`#![forbid(unsafe_code)]`) with wait-free `AtomicCoreParams` publishing, `zldsp-fft` real FFT backend, KFR-windowed FabFilter Pro-Q style FIR designer, and live **`faust-rs`** compilation (`Cranelift` JIT + `Interp` VM).
- **`aurelia-cli`**: Verification suite & ARM64 NEON / x86_64 real-time benchmark.

## DSP Modules & Provenance

Every source file carries explicit SPDX headers and full license attributions are documented in [`THIRD_PARTY.md`](./THIRD_PARTY.md):

- **FabFilter Pro-Q Style Parametric EQ** (`aurelia-core/src/eq.rs`, `aurelia-host/src/proq_fir.rs`):
  - **Zero-Latency Minimum-Phase IIR** up to **12th order (`72 dB/oct`)** using cascaded Butterworth SOS on Zavalishin TPT/SVF (`chowdsp_utils` + KFR pole placement).
  - **Linear-Phase FIR** (KFR Kaiser Bessel $I_0$ & 4-term Blackman-Harris windows) via Hybrid Direct+NUPC convolution.
  - **Minimum-Phase FIR** (Cepstral Discrete Hilbert Transform + half-Kaiser tail taper) via Hybrid Direct+NUPC convolution.
- **Hybrid Direct + NUPC Convolver** (`aurelia-core/src/convolver.rs`, powered by [`SM-Acoustics/rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) + `zldsp-fft`).
- **ITU-R BS.1770 4× True-Peak Lookahead Limiter** (`aurelia-core/src/limiter.rs`, concepts from `bogware/damp` & `Signalsmith DSP`).
- **8-Channel FDN Reverb** (`aurelia-core/src/reverb.rs`, `Signalsmith DSP` Hadamard/Householder orthogonal diffusion).
- **TPDF + Psychoacoustic Noise-Shaped Dither** (`aurelia-core/src/dither.rs`, coefficients from `CamillaDSP`).
- **Binaural Crossfeed (`bs2b`)**, **Analog Saturation & Stereo Widener (`Airwindows`)**, and **Live Faust DSP (`grame-cncm/faust-rs`)**.

## Building & Running Benchmarks

```bash
# Verify #![no_std] + zero-alloc core
cargo check -p aurelia-core --no-default-features

# Run verification suite & real-time benchmark
cargo run --release -p aurelia-cli
```

> **Note**: `zldsp-fft` is currently referenced via local path (`../zldsp_fft_rs`) while its companion repository is private.

## License

Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [`THIRD_PARTY.md`](./THIRD_PARTY.md) for third-party license notices.
