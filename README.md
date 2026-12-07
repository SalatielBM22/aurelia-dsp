# AureliaDSP

**AureliaDSP** is an open-source (`AGPL-3.0-or-later`) real-time stereo audio DSP engine written in safe Rust (`#![forbid(unsafe_code)]` in all three crates), designed as a ground-up successor to JamesDSP.

**Status:** engine, control-plane library and a verification CLI. There is no Android app, audio I/O layer or user interface yet.

## Signal Chain

Stages 1 to 7 can be put in any order; the limiter and the dither are always last. The list below is the default. Each stage is switched by a flag in `CoreParams`; only the limiter is on by default.

```text
input  (NaN/Inf replaced by 0)
  1  analog saturator          ┐
  2  parametric EQ             │ up to 64 second-order sections
  3  convolver                 │ caller supplies one per channel
  4  live node                 │ movable: Faust program or any `LiveDspNode`
  5  binaural crossfeed        │
  6  stereo widener            │
  7  FDN reverb                ┘
  8  post gain + true-peak limiter
  9  dither
output
```

`CoreParams::order` is a `ChainOrder`, a validated permutation of the movable stages. A UI strip with the input on top maps to it directly:

```rust
let mut params = published.load();          // AtomicCoreParams, shared with the audio thread
params.order = params.order.moved(6, 0);    // drag the reverb to the top
published.store(params);
```

A change of order or of a stage switch while audio runs fades to silence over 5 ms, applies, and fades back over 5 ms; a stage switched back on starts empty. Moving a stage that is switched off changes nothing.

For the app layer see [`docs/UI_HANDOFF.md`](./docs/UI_HANDOFF.md). The stages are checked against the literature in [`docs/LITERATURE_REVIEW.md`](./docs/LITERATURE_REVIEW.md); candidate algorithms are in [`docs/FLUIDEQ_ALGORITHMS.md`](./docs/FLUIDEQ_ALGORITHMS.md).

`AureliaCore::process_f32_planar` and `process_q31_planar` accept any block length.

## Architecture & Real-Time Guarantees

- **`aurelia-core`**: `#![no_std]`, **zero `alloc`**, `#![forbid(unsafe_code)]`, zero mutexes or blocking calls on the audio thread. Supports both `f32` (with `DENORMAL_GUARD = 2^-63`) and saturating `i32` (Q1.31).
- **`aurelia-host`**: Control plane (`#![forbid(unsafe_code)]`) with wait-free `AtomicCoreParams` publishing, [`rtfft`](https://github.com/SM-Acoustics/rtfft-rs) real FFT backend (runtime SIMD detection), **AureliaEq** FIR synthesis (Type-I WLS QR, `f64` DHT, Arbitrary Phase, Power-Kaiser, Wilson/Orchard-Willson Spectral Factorization), and live **`faust-rs`** compilation (`Cranelift` JIT + `Interp` VM).
- **`aurelia-cli`**: Verification suite & ARM64 NEON / x86_64 real-time benchmark.

## DSP Modules & Provenance

Every source file carries explicit SPDX headers and full license attributions are documented in [`THIRD_PARTY.md`](./THIRD_PARTY.md):

- **AureliaEq Parametric & Crossover Engine** (`aurelia-core/src/eq.rs`, `aurelia-host/src/eq_fir.rs`):
  - **Zero-Latency IIR**: Full RBJ Audio EQ Cookbook (`Lowpass`, `Highpass`, `BandpassSkirt`, `BandpassPeak`, `Notch`, `Allpass`, `Allpass1`, `Peak`, `LowShelf`, `HighShelf`, `TiltShelf`), Zavalishin TPT/SVF, and multi-order **Butterworth** (up to 12th order / `72 dB/oct`), **Linkwitz-Riley** (`LR4`/`LR8`/`LR12`, `0 dB` flat crossover sum), and **Bessel** (`Order2`/`4`/`6`).
  - **Linear-Phase FIR**: Type-I **WLS Householder QR** (from `sm-fir-compiler`) & **Power / Fractional Kaiser** windowing via Hybrid Direct+NUPC convolution.
  - **Minimum-Phase FIR**: Analytically-sized `f64` **Discrete Hilbert Transform (DHT)** (`N_fft >= 8L`) + Power-Kaiser tail taper.
  - **Arbitrary-Phase FIR**: Frequency-dependent **group-delay** blend of minimum-phase lows and linear-phase highs (plus optional excess phase), with zero extra runtime CPU cost. This is the Linear/Minimum subset of `sm-fir-compiler` Arbitrary Phase; the Natural reference and region profiles are not implemented. FIR modes design from magnitude only: all-pass EQ bands have no effect there.
- **Hybrid Direct + NUPC Convolver** (`aurelia-core/src/convolver.rs`, powered by [`SM-Acoustics/rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) + `rtfft`).
- **True-Peak Lookahead Limiter** (`aurelia-core/src/limiter.rs`, ITU-R BS.1770-5 Annex 2 4× polyphase detector; the held gain requirement is released exponentially and averaged over the lookahead, 24 samples minimum; concepts from `bogware/damp` & `Signalsmith DSP`).
- **8-Channel FDN Reverb** (`aurelia-core/src/reverb.rs`, `Signalsmith DSP` Hadamard/Householder orthogonal diffusion).
- **TPDF + Psychoacoustic Noise-Shaped Dither** (`aurelia-core/src/dither.rs`, coefficients from `CamillaDSP`).
- **Binaural Crossfeed (`bs2b`)**, **Analog Saturation & Stereo Widener (`Airwindows`)**, and **Live Faust DSP (`grame-cncm/faust-rs`)**.

## Building

Needs current stable Rust (edition 2024). Git dependencies (`rtfft`, `rtconv-simd`, `faust-rs`) are pinned to exact revisions.

```bash
cargo check -p aurelia-core --no-default-features          # the #![no_std], allocation-free core
cargo run --release -p aurelia-cli                         # end-to-end demo and timing
cargo run --release -p aurelia-host --example block_sizing # cost per stage and per block size
```

## Block Size

Measured with `block_sizing` on one ARM64 Android phone (2.5 GHz performance core and 2.0 GHz efficiency core, pinned with `taskset`, other processes running), 48 kHz, every native stage enabled, 10-band EQ, no Faust node, 8 s per row. Each cell is *mean load of one core / 99.9th-percentile block as a share of its deadline*, the median of three runs.

| Frames | ms | Fast core, IR 4096 | Fast core, IR 65536 | Slow core, IR 4096 | Slow core, IR 65536 |
| ---: | ---: | :--- | :--- | :--- | :--- |
| 32 | 0.67 | 4.6 % / 11 % | 5.3 % / 17 % | 19 % / **137 %** | 24 % / **157 %** |
| 64 | 1.33 | 4.5 % / 8 % | 5.8 % / 15 % | 19 % / 86 % | 24 % / 90 % |
| 128 | 2.67 | 4.5 % / 7 % | 5.1 % / 8 % | 17 % / 32 % | 23 % / 42 % |
| 192 | 4.00 | 4.5 % / 6 % | 5.7 % / 9 % | 18 % / 44 % | 25 % / 50 % |
| 256 | 5.33 | 4.5 % / 6 % | 5.1 % / 7 % | 19 % / 39 % | 24 % / 50 % |
| 512 | 10.67 | 4.5 % / 5 % | 5.1 % / 7 % | 18 % / 59 % | 24 % / 35 % |
| 1024 | 21.33 | 4.5 % / 5 % | 5.1 % / 7 % | 18 % / 24 % | 25 % / 31 % |

- The mean hardly depends on the block size. The peaks do.
- Use 256 frames. Below 128 the slow core is at or past its deadline.
- Peaks on the slow core differ widely between runs (at 32 frames and 4096 taps, from 40 % to 254 %), and single blocks of many deadlines appeared even on the fast core in one run of three. Other processes are the likely cause (not verified); an app needs buffering that absorbs it.
- Mean load at 192 frames, fast / slow core: convolver 4096 taps 1.6 / 9.8 %, 65536 taps 2.2 / 15 %, limiter 1.4 / 2.8 %, 10-band EQ 0.7 / 1.4 %, saturator 0.3 / 1.1 %, reverb 0.2 / 1.2 %, widener 0.2 / 0.6 %, dither 0.2 / 0.8 %, crossfeed 0.1 / 0.2 %.
- Memory: convolver workspace 142 KiB per channel for 4096 taps and 1.25 MiB for 65536, reverb 60 KiB, core state 10 KiB.

## Verification

```bash
cargo test --workspace -- --nocapture                      # prints every measured value
cargo test -p aurelia-core --features std -- --ignored     # the known gap below; fails today
```

| Gate | Reference |
| :--- | :--- |
| True peak, signals 15-23 (+0.2/−0.4 dB), synthesized from the text | EBU Tech 3341 v4.0; ITU-R BS.1770-5 Annex 2 |
| Limiter ceiling under +6 dBFS overloads, 44.1-192 kHz | BS.1770 meter; 32× reference at 48 kHz |
| Block sizes 1-4096, 10 s of silence, NaN/Inf in audio and parameters | |
| THD+N at 997 Hz, TPDF dynamic range against theory | AES17-2020 methods |
| `f64` oracles: biquad, SVF, Q31, partitioned convolution, FFT 64-16384 | |
| Spectral factorization | Wilson, *SIAM J. Numer. Anal.* 1969; Orchard & Willson, doi:10.1109/TCSI.2003.808851; Olivier & Barnard, doi:10.1049/sil2.12166 |
| No heap calls on the audio thread, Faust Interp and Cranelift | |

Measured limits:

- The saturator has neither oversampling nor antiderivative antialiasing (Parker et al., DAFx 2016; Bilbao et al., doi:10.1109/LSP.2017.2675541). With 15-20 kHz tones it aliases at −76 dBFS (no drive, −20 dBFS) to −22 dBFS (6 dB drive, −1 dBFS).
- The limiter guarantees its ceiling on the BS.1770 4× meter, which under-reads: at −1 dBTP a 32× reference shows −0.76 dBTP on signal 20 at +6 dB and +0.4 dBTP on full-band white noise.
- Limiter gain modulation leaves spurious tones up to −62 dBFS with a +6 dBFS tone near 20 kHz.
- Low-frequency Q31 accuracy is set by its 32-bit coefficients (85 dB SNR for a 30 Hz, Q 2 low-pass).
- There is no loudness meter, so BS.1770 loudness and gating tests do not apply. Nothing was measured on Cortex-M hardware.
- There is no compressor, expander or gate yet. Each stage exists once in the chain.
- Only the stage switches, post gain and order can be changed from another thread while audio runs; effect parameters cannot yet, and are not smoothed.
- The limiter and dither switches take effect at once, without a fade.

## License

Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [`THIRD_PARTY.md`](./THIRD_PARTY.md) for third-party license notices.
