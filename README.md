**[WIP]** # AureliaDSP

**AureliaDSP** is an open-source (`AGPL-3.0-or-later`) real-time stereo audio DSP engine written in Rust, designed as a ground-up successor to JamesDSP. The DSP is safe Rust; `unsafe` code is isolated in `aurelia-owned` and the thin FFI boundary `crates/aurelia-jni/src/ffi/` (see [Unsafe code](#unsafe-code)).

**Status:** engine, control-plane library, verification CLI, C ABI / Android JNI bridge (`aurelia-jni`), and a minimal diagnostic Android app (`android/`) using Google Oboe and `AudioPlaybackCapture`.

## Signal Chain

Stages 1 to 9 can be put in any order; the leveler is always first, the limiter and the dither always last. The list below is the default. The movable stages are switched in `CoreParams::stages`; only the limiter is on by default.

```text
input  (NaN/Inf replaced by 0)
  0  loudness leveler          (BS.1770; its meter runs even when off)
  1  analog saturator          ┐
  2  parametric EQ             │ up to 64 second-order sections
  3  convolver                 │ caller supplies one per channel
  4  live node                 │ movable: Faust program or any `LiveDspNode`
  5  virtual bass              │
  6  binaural crossfeed        │
  7  stereo widener            │
  8  FDN reverb                │
  9  three-band compressor     ┘ LR4+AP2 time or Tight WOLA / Pseudo-MR / Dual-Res spectral
 10  post gain + true-peak limiter
 11  dither
output
```

`CoreParams::order` is a `ChainOrder`, a validated permutation of the movable stages. A UI strip with the input on top maps to it directly. `Engine` runs on the audio thread and a `Controller` sends it every change while it plays:

```rust
let (engine, mut control) = Engine::try_new(48_000.0)?; // move `engine` to the audio thread
params.stages.set(Stage::VirtualBass, true);
params.order = params.order.moved(7, 0);                // drag the reverb to the top
control.try_send(Command::Params(params)).map_err(|(error, _command)| error)?;
let cutoff = Stage::VirtualBass.param_index("cutoff").unwrap();
control.send(Command::Param { stage: Stage::VirtualBass, index: cutoff, value: 90.0 }).ok();
control.send(Command::LiveParamByIndex { index: 0, value: 0.5 }).ok(); // a Faust slider, no allocation
control.send(Command::ImpulseResponse(Some(Box::new(StereoIr::new(&left, &right)?)))).ok();
```

Errors are one enum, `AureliaError` (`#[non_exhaustive]`): a sample rate outside 8–384 kHz, too little memory, a control a stage does not have or a non-finite value, a full queue (the audio thread is not running), an engine that is gone, an order that names a stage twice. `try_send` hands the command back with the reason.

`ChainState` keeps what was sent: `state.to_string()` is a preset keyed by stage and control names (never positions), `text.parse::<ChainState>()?` reads one back and skips what it does not know, and `state.apply_to(&mut control)?` restores everything on an engine rebuilt at another sample rate.

The chain is run by a small real-time kernel (`aurelia-core/src/runtime/kernel.rs`) that knows its stages only by number, the way a console strip knows its inserts. It does not allocate, and its worst case is bounded.

- **Latency only where it is needed.** The saturator and the limiter cost their delay whether they run or not (a delay line stands in), so switching and reordering never move the audio in time: 280 samples at 48 kHz (5.8 ms; limiter 240, saturator 40). The compressor adds its spectral frame (`512`, `1024`, `2048` default, or `4096` samples at 44.1/48 kHz, scaled at 96/192 kHz up to `16384`) only while running in a spectral transform (`Tight WOLA`, `Pseudo-MR`, or `Dual-Res`), and an impulse response or Faust program adds the delay built into it; `Controller::latency_samples()` follows, one block later. Changing transform or granularity crossfades click-free over 10 ms.
- **No holes, no clicks.** A switch crossfades its stage with that delay line. A new order is run beside the old one on second instances carrying on from the same state; the old one is heard until the new one has filled up, then they are crossfaded. A new impulse response or Faust program is crossfaded from the old one the same way.
- **Cost.** The stretch of the chain that changes runs twice for 20 to 47 ms, so allow twice the load of the chain for that long. An impulse response with a delay of its own (the position of its loudest tap, as in a long linear-phase filter) lengthens by that much the changes that involve it.

While a stage plays, a change to one of its controls travels there over 20 ms (in steps of 16 samples, whatever the block size), the post gain moves every sample and an EQ change glides its coefficients.

Every movable stage is a `DspModule` listed once in `runtime/stages.rs`, with its controls described as data. To add an algorithm see [`docs/ADDING_A_MODULE.md`](./docs/ADDING_A_MODULE.md).

For the app layer see [`docs/UI_HANDOFF.md`](./docs/UI_HANDOFF.md). The literature the stages are checked against is listed under [References](./docs/ARCHITECTURE_AND_LIMITATIONS.md#references).

`AureliaCore::process_f32_planar` and `process_q31_planar` accept any block length; `process_with_spares` takes what the host lends for the block (convolvers, live node, their spares, the compressor's FFT) as one `HostSlots`.

## Architecture & Real-Time Guarantees

- **`aurelia-core`**: `#![no_std]`, **zero `alloc`**, `#![forbid(unsafe_code)]`, zero mutexes or blocking calls on the audio thread. Supports both `f32` (with `DENORMAL_GUARD = 2^-63`) and saturating `i32` (Q1.31).
- **`aurelia-host`**: Control plane (`#![forbid(unsafe_code)]`) with `Engine`/`Controller` (wait-free [`rtrb`](https://github.com/mgeier/rtrb) SPSC rings; replaced objects return to the control thread to be freed), `AtomicCoreParams`, [`timeless-fft`](https://github.com/SalatielBM22/TimeLessFFT) real FFT backend (runtime SIMD detection, for the convolver and the compressor's frequency domain), **AureliaEq** FIR synthesis (Type-I WLS QR, `f64` discrete Hilbert transform, Arbitrary Phase, Power-Kaiser, Wilson/Orchard-Willson Spectral Factorization), impulse responses from WAV files resampled to the engine's rate (Kaiser-windowed sinc in `f64`: within 0.02 dB to 20 kHz, images and aliases below -120 dB), and live **`faust-rs`** compilation (`Cranelift` JIT + `Interp` VM).
- **`aurelia-owned`**: `no_std`, no dependencies. A block of samples together with the value that borrows it, so that an impulse response or the core can be built on one thread and moved to another.
- **`aurelia-jni`**: C ABI + Android JNI bridge (`rlib`/`staticlib`/`cdylib`) implementing [`docs/FFI_CONTRACT.md`](./docs/FFI_CONTRACT.md), with a wait-free SPSC jitter buffer (`rtrb`), built-in 440 Hz diagnostic tone, `StereoIr::from_wav_bytes` WAV resampling, `ChainState` preset round-trip, and 14-float / 4-u32 telemetry. All logic is safe Rust; `unsafe` is strictly confined to `src/ffi/`.
- **`aurelia-cli`**: Verification suite & ARM64 NEON / x86_64 real-time benchmark.
- **`android/`**: Minimal Android app (API 29+, `arm64-v8a`) integrating Google Oboe (`libaurelia_oboe.so`), `AudioPlaybackCapture`, a foreground service with strict teardown, ~100 ms debounced heavy control coordination, and a diagnostic UI. See [`android/README.md`](./android/README.md).

## Layout

```text
crates/aurelia-core/src/   lib.rs (AureliaCore, CoreParams, HostSlots), error.rs (AureliaError), simd.rs
  dsp/                     the stages and their processors: eq/ (glide, matched), compressor/ (ballistics,
                           controls, time_lr4, spectral, spectral_simd, dual_res), limiter, reverb, loudness,
                           convolver, analog, vbass, crossfeed, dither, live
  runtime/                 stage registry, chain order, kernel, rack, delay lines, fades, smoothing, DspModule
crates/aurelia-host/src/
  runtime/                 engine (Engine, Controller, Command, Meters), state (ChainState), swap, faust_node
  fft/                     timeless (TimeLessFftBackend)
  fir/                     eq_fir (FIR design), parsers (AutoEq)
crates/aurelia-jni/
  include/aurelia_audio.h  C ABI header (1:1 with docs/FFI_CONTRACT.md)
  src/                     status, jitter (rtrb SPSC), metadata, codes, session (safe Rust), ffi/ (c_api, jni_api, jni_controls)
android/                   minimal API 29+ app (Kotlin + C++ Oboe + AudioPlaybackCapture)
```

Every public path of the flat layout (`aurelia_core::eq::EqBand`, `aurelia_host::fft_backend::TimeLessFftBackend`, ...) is still there. Why it is split this way, the real-time contracts and the measured limits are in [`docs/ARCHITECTURE_AND_LIMITATIONS.md`](./docs/ARCHITECTURE_AND_LIMITATIONS.md).

## Unsafe code

The DSP engines work in memory lent to them, which keeps the core `no_std` and allocation-free. Storing such a lender and borrower together, as the host must, cannot be written in safe Rust. That one thing is done in [`aurelia-owned`](./crates/aurelia-owned/src/lib.rs) (about a hundred lines of code and documentation of why each `unsafe` block is sound):

- `aurelia-core`, `aurelia-host` and `aurelia-cli` are `#![forbid(unsafe_code)]`.
- `aurelia-jni` enforces `#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]`, keeps all session, jitter buffer, metadata, and status code logic in safe Rust, and confines `unsafe` strictly to `crates/aurelia-jni/src/ffi/` with `// SAFETY:` comments and `catch_unwind` at every exported boundary.
- CI fails if `unsafe` appears anywhere outside `aurelia-owned`, `aurelia-jni/src/ffi/`, and the counting allocators of the real-time zero-alloc tests (`aurelia-host/tests/realtime.rs`, `aurelia-jni/tests/jitter_and_rt.rs`), and runs the tests of `aurelia-owned` under [Miri](https://github.com/rust-lang/miri).
- Dependencies have their own `unsafe` code, SIMD and the Faust JIT among them; this is a statement about this repository's code.

## DSP Modules & Provenance

Every source file carries explicit SPDX headers and full license attributions are documented in [`THIRD_PARTY.md`](./THIRD_PARTY.md):

- **AureliaEq Parametric & Crossover Engine** (`aurelia-core/src/dsp/eq/`, `aurelia-host/src/fir/eq_fir/`):
  - **Analog-matched bells and shelves** (`FilterFamily::Matched`, after Vicanek 2016): follow the analog curve up to 20 kHz.
  - **Zero-Latency IIR**: Full RBJ Audio EQ Cookbook (`Lowpass`, `Highpass`, `BandpassSkirt`, `BandpassPeak`, `Notch`, `Allpass`, `Allpass1`, `Peak`, `LowShelf`, `HighShelf`, `TiltShelf`), Zavalishin TPT/SVF, and multi-order **Butterworth** (up to 12th order / `72 dB/oct`), **Linkwitz-Riley** (`LR4`/`LR8`/`LR12`, `0 dB` flat crossover sum), and **Bessel** (`Order2`/`4`/`6`).
  - **Linear-Phase FIR**: Type-I **WLS Householder QR** & **Power / Fractional Kaiser** windowing via Hybrid Direct+NUPC convolution.
  - **Minimum-Phase FIR**: Analytically-sized `f64` **discrete Hilbert transform (DHilbT)** of the log magnitude, Kolmogorov's minimum phase (`N_fft >= 8L`; not the Hartley transform) + Power-Kaiser tail taper.
  - **Arbitrary-Phase FIR**: Frequency-dependent **group-delay** blend of minimum-phase lows and linear-phase highs (plus optional excess phase), with zero extra runtime CPU cost. Only the Linear/Minimum blend is implemented; a Natural reference and region profiles are not. FIR modes design from magnitude only: all-pass EQ bands have no effect there.
- **Hybrid Direct + NUPC Convolver** (`aurelia-core/src/dsp/convolver.rs`, powered by [`SM-Acoustics/rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) + `timeless-fft`). A response up to 64 taps runs in the time domain alone; a longer one is one non-uniform partitioned convolver whose first stage is those 64 taps in the time domain.
- **True-Peak Lookahead Limiter** (`aurelia-core/src/dsp/limiter.rs`, ITU-R BS.1770-5 Annex 2 4× polyphase detector; the held gain requirement is released exponentially and averaged over the lookahead, 24 samples minimum; concepts from `bogware/damp` & `Signalsmith DSP`).
- **8-Channel FDN Reverb** (`aurelia-core/src/dsp/reverb.rs`, `Signalsmith DSP` Hadamard/Householder orthogonal diffusion; damping proportional to each delay length, after Jot & Chaigne).
- **Loudness meter and leveler** (`aurelia-core/src/dsp/loudness.rs`, ITU-R BS.1770-5 gating) and **three-band compressor** (`aurelia-core/src/dsp/compressor/`, after Giannoulis, Massberg & Reiss 2012 and Holighaus et al. 2013) with movable crossovers, configurable detector `time constant` (`0.0..=100.0 ms`, `<= 0.05 ms` instantaneous peak preserving `0.5 ms` attacks), 4 granularities (`512`/`1024`/`2048`/`4096` base at 48 kHz), and 4 transforms: `TimeLr4` (zero-latency 24 dB/oct LR4 + AP2 phase-aligned crossover in `f64`, flat within `±0.001 dB`), `SpectralTightWola` (sqrt-Hann 75% overlap exact NOLA tight frame, `> 139 dB` SNR in `f32`), `SpectralPseudoMr` (bidirectional frequency-axis sidechain over tight WOLA), and `SpectralDualRes` (parallel `N` low/mid + `N/4` high WOLA aligned by exact `3N/4` delay line with complementary residual synthesis, `> 139 dB` SNR in `f32`). All spectral hot loops are `fearless_simd`-vectorized and driven by `TimeLessFftBackend` in production (zero `MicroFft` outside `no_std` core unit tests).
- **4× oversampled saturator** (`aurelia-core/src/dsp/analog.rs`, `dsp/oversample.rs`).
- **Virtual bass** (`aurelia-core/src/dsp/vbass.rs`): harmonics 2 to 5 of the missing fundamental by Chebyshev polynomials on three peak-normalized bands (after Oo & Gan 2008, Lee, Lee & Park 2013, Moon, Park & Whang 2016); no added latency.
- **TPDF + Psychoacoustic Noise-Shaped Dither** (`aurelia-core/src/dsp/dither.rs`, coefficients from `CamillaDSP`).
- **Binaural Crossfeed (`bs2b`)**, **Analog Saturation & Stereo Widener (`Airwindows`)**, and **Live Faust DSP (`grame-cncm/faust-rs`)**.

## Building

Needs current stable Rust (edition 2024). Git dependencies (`timeless-fft`, `rtconv-simd`, `faust-rs`) are pinned to exact revisions.

```bash
cargo check -p aurelia-core --no-default-features          # the #![no_std], allocation-free core
cargo run --release -p aurelia-cli                         # end-to-end demo and timing
cargo run --release -p aurelia-host --example block_sizing # cost per stage and per block size
```

## Block Size

Measured with `block_sizing` on one ARM64 Android phone (2.5 GHz performance core `cpu 7` and 2.0 GHz efficiency core `cpu 0`, pinned with `taskset`, other processes running), 48 kHz, every native stage enabled, 10-band EQ, no Faust node, 8 s per row. Each cell is *mean load of one core / 99.9th-percentile block as a share of its deadline*, from one run (2026-12-13, `timeless-fft` backend + `fearless_simd` compressor); peaks vary between runs.

| Frames | ms | Fast core, IR 4096 | Fast core, IR 65536 | Slow core, IR 4096 | Slow core, IR 65536 |
| ---: | ---: | :--- | :--- | :--- | :--- |
| 32 | 0.67 | 7.7 % / 29.8 % | 9.2 % / 43.9 % | 25.7 % / 87.3 % | 38.2 % / 216.8 % |
| 64 | 1.33 | 7.6 % / 21.8 % | 9.1 % / 30.5 % | 25.4 % / 73.8 % | 39.7 % / 167.2 % |
| 128 | 2.67 | 7.6 % / 20.5 % | 9.1 % / 20.3 % | 27.9 % / 75.1 % | 41.1 % / 140.3 % |
| 192 | 4.00 | 7.6 % / 19.1 % | 9.1 % / 19.8 % | 29.8 % / 79.6 % | 37.6 % / 76.1 % |
| 256 | 5.33 | 7.6 % / 17.6 % | 9.0 % / 14.9 % | 29.5 % / 61.4 % | 41.2 % / 87.7 % |
| 512 | 10.67 | 7.5 % / 12.5 % | 8.9 % / 18.5 % | 29.1 % / 48.7 % | 31.1 % / 41.0 % |
| 1024 | 21.33 | 7.4 % / 10.9 % | 8.9 % / 12.1 % | 27.9 % / 39.6 % | 31.9 % / 39.9 % |

Compressor alone at 48 kHz (default granularity `2048`, including the `0.70 % / 1.90 %` empty-chain floor):

| Compressor mode | 64 frames (fast / slow) | 192 frames (fast / slow) | 256 frames (fast / slow) |
| :--- | :--- | :--- | :--- |
| `TimeLr4` (LR4+AP2, lat 0) | 1.44 % / 3.80 % (p99.9 2.0 / 17.8 %) | 1.42 % / 3.82 % (p99.9 1.6 / 18.3 %) | 1.42 % / 4.09 % (p99.9 1.6 / 31.1 %) |
| `SpectralTightWola` (lat 2048) | 0.93 % / 3.53 % (p99.9 2.8 / 64.2 %) | 0.92 % / 3.30 % (p99.9 2.3 / 17.9 %) | 0.90 % / 3.07 % (p99.9 1.3 / 7.5 %) |
| `SpectralPseudoMr` (lat 2048) | 1.11 % / 3.79 % (p99.9 4.6 / 29.0 %) | 1.10 % / 3.81 % (p99.9 2.2 / 21.4 %) | 1.09 % / 3.78 % (p99.9 1.8 / 18.8 %) |
| `SpectralDualRes` (2048+512, lat 2048) | 1.14 % / 4.41 % (p99.9 4.1 / 35.8 %) | 1.12 % / 4.27 % (p99.9 2.7 / 21.3 %) | 1.12 % / 4.27 % (p99.9 1.9 / 10.6 %) |

- The mean hardly depends on the block size; the peaks do.
- On the fast core the 99.9th percentile stayed under 44 % of the deadline even at 32 frames with a 65536-tap stereo convolver. On the slow core keep the block at 192–512 frames or pin audio off efficiency cores.
- With every movable stage off the chain costs `0.70 / 1.90 %` (fast / slow core): the saturator's delay line and the limiter's detector. On top of that, mean load at 192 frames: convolver 4096 taps `1.44 / 10.1 %`, 65536 taps `2.56 / 21.3 %`, virtual bass `1.83 / 4.7 %`, saturator `1.12 / 4.2 %`, 10-band EQ `0.75 / 1.5 %`, compressor `TimeLr4` `0.72 / 1.9 %`, reverb `0.30 / 1.6 %`, widener `0.20 / 0.5 %`, dither `0.14 / 0.6 %`.
- Memory at 48 kHz: convolver workspace `131 KiB` per channel for 4096 taps and `1307 KiB` for 65536, core workspace `674 KiB` (reverb `60 KiB` and worst-case compressor `276 KiB` covering `G4096 + DualRes`, each twice, plus delay lines), core state `49.5 KiB`.

## Verification

```bash
cargo test --workspace -- --nocapture                      # prints every measured value
python3 scripts/verify_oracle_mpmath.py                    # the real code against 169-bit mpmath (pip install mpmath)
python3 scripts/check_asm.py --self-test                   # the hot-loop auditor; CI runs it on the release disassembly
```

| Gate | Reference |
| :--- | :--- |
| True peak, signals 15-23 (+0.2/−0.4 dB), synthesized from the text | EBU Tech 3341 v4.0; ITU-R BS.1770-5 Annex 2 |
| Limiter ceiling under +6 dBFS overloads, 44.1-192 kHz | BS.1770 meter; 32× reference at 48 kHz |
| Block sizes 1-4096, 10 s of silence, NaN/Inf in audio and parameters | |
| Loudness, signals 1-5 (within ±0.02 LU; tolerance ±0.1) and the 997 Hz calibration | EBU Tech 3341; ITU-R BS.1770-5 |
| Matched bells and shelves against the analog prototype; reverb tail slope; saturator aliasing | analytic `f64` curves |
| Virtual bass: level of each harmonic, level independence, intermodulation | analytic filter responses, single-frequency DFT |
| Smoothing: ramp length, no clicks, EQ bands removed without a step, same output at every block size | second difference against the steady signal |
| Every registered module: described defaults and ranges, finite at the extremes, block-size independent, `reset` | |
| THD+N at 997 Hz, TPDF dynamic range against theory | AES17-2020 methods |
| `f64` oracles: biquad, SVF, Q31, partitioned convolution, FFT 64-16384 | |
| Spectral factorization | Wilson, *SIAM J. Numer. Anal.* 1969; Orchard & Willson, doi:10.1109/TCSI.2003.808851; Olivier & Barnard, doi:10.1049/sil2.12166 |
| No heap calls on the audio thread, Faust Interp and Cranelift, including every `Engine` command | |
| `Engine` driven by commands is bit-identical to the same calls on `AureliaCore`; `ChainState::apply_to` is bit-identical to the same commands | |
| K-weighting at 44.1–192 kHz (and the BS.1770-5 table at 48 kHz), Matched bells and shelves, compressor curve and knee, linear and minimum-phase FIR (Schur–Cohn), 4× true-peak detector | `mpmath` at 186 bits over the same quantized inputs (`scripts/verify_oracle_mpmath.py`; tolerances in [`docs/ARCHITECTURE_AND_LIMITATIONS.md`](./docs/ARCHITECTURE_AND_LIMITATIONS.md#72-metrological-oracle-oracle-mpmath)) |
| Hot loops of every stage and of the chain: no allocator call, no panic edge in a loop, stack frame at most 2048 B, AVX2+FMA and NEON | `scripts/check_asm.py` on the release disassembly of `examples/asm_hotloops.rs` |

Measured limits:

- The saturator is 4× oversampled, without antiderivative antialiasing. With 15-20 kHz tones it aliases at −139 dBFS (no drive, −20 dBFS), −94 dBFS (no drive, −1 dBFS) and −64 dBFS (6 dB drive, −1 dBFS); before oversampling the same cases read −76, −27 and −22. It delays the signal by 40 samples.
- Matched bells stay within 0.9 dB of the analog curve up to 20 kHz and shelves within 0.75 dB (RBJ: up to 6.5 dB), over centres to 20 kHz, Q 0.7 to 2 and ±12 dB.
- The limiter guarantees its ceiling on the BS.1770 4× meter, which under-reads: at −1 dBTP a 32× reference shows −0.76 dBTP on signal 20 at +6 dB and +0.4 dBTP on full-band white noise.
- Limiter gain modulation leaves spurious tones up to −62 dBFS with a +6 dBFS tone near 20 kHz.
- Low-frequency Q31 accuracy is set by its 32-bit coefficients (85 dB SNR for a 30 Hz, Q 2 low-pass).
- Nothing was measured on Cortex-M hardware, and nothing was listened to.
- There is no gate or expander. Each stage exists once in the chain.
- Virtual bass makes sum and difference tones of two bass notes. Against the harmonics: −13 dB for 45 + 100 Hz, −7 dB for 40 + 70 Hz, −3 to −5 dB for notes a fifth apart, and about as loud for two notes within one band.
- Stages switched on, and a convolver or Faust program that is moved or replaced, start with an empty memory: their tails build up again. A change asked for while another is under way waits for it (about 50 ms, plus the delay built into an impulse response).
- The compressor's frequency domain at unit ratios returns the input delayed, within 2e-6 of full scale (44.1 to 192 kHz), and its detector is within 0.5 dB of the static curve at 50 Hz, 1, 10 and 18 kHz (steady tones). On a tone jumping 28 dB, nothing is ducked ahead of time, the frame smears up to 3.3 dB backwards onto the milliseconds before the jump (bass), and the gain is already 4 to 7 dB down 1 ms after it, where the time domain has hardly moved: it behaves as with a lookahead.
- Compressor attack and release and the dither (with its switch) take effect at once. After the limiter's ceiling is lowered, the output may reach the old one for up to the lookahead.

## License

Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**; the text is in [`LICENSE`](./LICENSE). See [`THIRD_PARTY.md`](./THIRD_PARTY.md) for third-party license notices.
