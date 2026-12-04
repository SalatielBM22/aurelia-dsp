# AureliaDSP

**AureliaDSP** is a modern, open-source (`AGPL-3.0-or-later`), real-time audio DSP engine written in **100% Safe Rust** (`#![forbid(unsafe_code)]`), designed as a ground-up successor to JamesDSP.

## Architecture & Real-Time Guarantees

- **`aurelia-core`**: `#![no_std]`, **zero `alloc`**, `#![forbid(unsafe_code)]`, zero mutexes or blocking calls on the audio thread. Supports both `f32` (with `DENORMAL_GUARD = 2^-63`) and saturating `i32` (Q1.31).
- **`aurelia-host`**: Control plane (`#![forbid(unsafe_code)]`) with wait-free `AtomicCoreParams` publishing, `zldsp-fft` real FFT backend, **AureliaEq** FIR synthesis (Type-I WLS QR, `f64` DHT, Arbitrary Phase, Power-Kaiser, Orchard-Willson Spectral Factorization), and live **`faust-rs`** compilation (`Cranelift` JIT + `Interp` VM).
- **`aurelia-cli`**: Verification suite & ARM64 NEON / x86_64 real-time benchmark.

## DSP Modules & Provenance

Every source file carries explicit SPDX headers and full license attributions are documented in [`THIRD_PARTY.md`](./THIRD_PARTY.md):

- **AureliaEq Parametric & Crossover Engine** (`aurelia-core/src/eq.rs`, `aurelia-host/src/eq_fir.rs`):
  - **Zero-Latency IIR**: Full RBJ Audio EQ Cookbook (`Lowpass`, `Highpass`, `BandpassSkirt`, `BandpassPeak`, `Notch`, `Allpass`, `Allpass1`, `Peak`, `LowShelf`, `HighShelf`, `TiltShelf`), Zavalishin TPT/SVF, and multi-order **Butterworth** (up to 12th order / `72 dB/oct`), **Linkwitz-Riley** (`LR4`/`LR8`/`LR12`, `0 dB` flat crossover sum), and **Bessel** (`Order2`/`4`/`6`).
  - **Linear-Phase FIR**: Type-I **WLS Householder QR** (from `sm-fir-compiler`) & **Power / Fractional Kaiser** windowing via Hybrid Direct+NUPC convolution.
  - **Minimum-Phase FIR**: Analytically-sized `f64` **Discrete Hilbert Transform (DHT)** (`N_fft >= 8L`) + Power-Kaiser tail taper.
  - **Arbitrary-Phase FIR**: Frequency-dependent **group-delay** blend of minimum-phase lows and linear-phase highs (plus optional excess phase), with zero extra runtime CPU cost. This is the Linear/Minimum subset of `sm-fir-compiler` Arbitrary Phase; the Natural reference and region profiles are not implemented. FIR modes design from magnitude only: all-pass EQ bands have no effect there.
- **Hybrid Direct + NUPC Convolver** (`aurelia-core/src/convolver.rs`, powered by [`SM-Acoustics/rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) + `zldsp-fft`).
- **True-Peak Lookahead Limiter** (`aurelia-core/src/limiter.rs`, ITU-R BS.1770-5 Annex 2 4× polyphase, concepts from `bogware/damp` & `Signalsmith DSP`).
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
