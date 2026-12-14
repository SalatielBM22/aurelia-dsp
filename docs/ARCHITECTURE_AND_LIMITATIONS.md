# Architecture, Real-Time Contracts and Known Limitations

What the code is split into and why, what the audio thread is promised, what memory it takes, and where it stops being right. Numbers come from tests and benchmarks in this repository; each says where.

## 1. Crates

| Crate | Role | Contract |
| :--- | :--- | :--- |
| `aurelia-core` | All DSP and the real-time kernel | `#![no_std]` without `alloc`; `#![forbid(unsafe_code)]`; depends only on `fearless_simd`, `rtconv-simd` and `libm`; builds for `aarch64-unknown-none` and `thumbv7em-none-eabihf` |
| `aurelia-owned` | A block of memory together with the value that borrows it (`Owned<B>`) | The project's only `unsafe` code, tested under Miri |
| `aurelia-host` | `Engine`/`Controller`, `ChainState`, FFT backend, FIR design, Faust | `#![forbid(unsafe_code)]`; allocates only off the audio thread |
| `aurelia-jni` | C ABI (`include/aurelia_audio.h`), Android JNI bridge, wait-free SPSC jitter buffer (`rtrb`) | `#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]`; safe core logic, `unsafe` strictly in `src/ffi/` with `catch_unwind`; zero heap in audio callback |
| `aurelia-cli` | End-to-end verification and timing | `#![forbid(unsafe_code)]` |

## 2. Module organization

Split along what is likely to change (Parnas): the DSP of a stage, how stages are run, and how the host reaches them. No `.rs` file under `src/` passes 550 lines, and none in the repository passes 600 (`scripts/check_hygiene.py`).

```text
crates/aurelia-core/src/
├── lib.rs                 AureliaCore, CoreParams, HostSlots, core_workspace_len; public re-exports (379 LOC)
├── error.rs               AureliaError
├── simd.rs                fearless_simd helpers, denormal guard, dB and Q31 conversions
├── dsp/                   the stages and their processors; know nothing of order or switching
│   ├── analog.rs          saturator (4x oversampled) and widener
│   ├── compressor/        mod.rs (Compressor3), ballistics.rs (Giannoulis 2012), controls.rs (TransformMode,
│   │                      Granularity, DspModule), time_lr4.rs (LR4 24 dB/oct + AP2 in f64), spectral.rs
│   │                      (tight WOLA + Pseudo-MR), spectral_simd.rs (fearless_simd), dual_res.rs (Dual-Res)
│   ├── convolver.rs       hybrid direct + non-uniform partitioned convolver, ConvolverNode
│   ├── crossfeed.rs       bs2b
│   ├── dither.rs          TPDF and noise shaping
│   ├── eq/                mod.rs (EqBand, modes, Butterworth and Bessel sections), rbj.rs (RBJ biquad),
│   │                      svf.rs (TPT SVF), bank.rs (ParametricEqBank), q31.rs (fixed point),
│   │                      glide.rs (coefficient glide), matched.rs (Vicanek 2016)
│   ├── limiter.rs         BS.1770-5 Annex 2 4x true-peak lookahead limiter
│   ├── live.rs            LiveDspNode
│   ├── loudness.rs        BS.1770-5 meter and leveler
│   ├── oversample.rs      4x polyphase oversampler
│   ├── reverb.rs          8-channel FDN
│   └── vbass.rs           virtual bass
└── runtime/               what runs the stages without knowing what they do
    ├── stages.rs          the registry: one line per movable stage (stages! macro)
    ├── chain.rs           ChainOrder
    ├── module.rs          DspModule, Param
    ├── kernel.rs          order, continuous slot bypasses, and strict 1x WCET Mute-Swap (540 LOC)
    ├── rack.rs            what the kernel's node numbers stand for; the only place kernel meets DSP
    ├── delay.rs, fade.rs  stand-in delay lines, smooth-step and half-cosine fade primitives
    └── smooth.rs          20 ms control ramps, post gain ramp

crates/aurelia-host/src/
├── lib.rs                 public re-exports (37 LOC)
├── convolver/             mod.rs (TimeLessNupcConvolver, PreparedIr, 64-tap fearless_simd HeadFir),
│                          plan.rs (Wefers schedule & collision-free staggers), stage.rs (unordered FDL)
├── runtime/
│   ├── engine/            mod.rs (Engine on the audio thread, Controller on the control thread),
│   │                      command.rs, meters.rs, stereo_ir.rs (single stereo pair, shared Arc<PreparedIr> when L==R)
│   ├── state.rs           ChainState and its preset text (tests in state/tests.rs)
│   ├── swap.rs            AtomicCoreParams, for hosts driving AureliaCore directly
│   └── faust_node.rs      FaustLiveNode
├── fft/timeless.rs        TimeLessFftBackend
├── fir/                   eq_fir/ (mod.rs: linear, minimum, arbitrary phase; wls.rs; factor.rs), parsers.rs (AutoEq)
└── resample/              mod.rs (impulse responses at another rate), wav.rs (RIFF/WAVE reader)

crates/aurelia-jni/
├── include/aurelia_audio.h C ABI header matching docs/FFI_CONTRACT.md
└── src/
    ├── lib.rs             crate root (`#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]`)
    ├── status.rs          contract status codes (`0`, `-1..-9`, `-100..-105`) and `BridgeError`
    ├── codes.rs           boundary enum decoders (`Stage`, `EqMode`, `FilterFamily`, `FilterOrder`, `DitherProfile`)
    ├── jitter.rs          wait-free SPSC stereo ring (`rtrb`), prefill/underrun/overrun/drift, 440 Hz test tone
    ├── metadata.rs        no-serde JSON serializers (`Stage::ALL`, state, Faust controls) and EQ curve eval
    ├── session.rs         safe `AureliaSession` managing `Controller`, `ChainState`, and lent halves
    └── ffi/               only `unsafe` in `aurelia-jni`: `mod.rs`, `c_api.rs`, `jni_api.rs`, `jni_controls.rs`
```

The modules of the flat layout are re-exported at the crate roots (`pub use dsp::{eq, ...}`, `pub use fft::timeless as fft_backend`), so every path that worked before the split still does.

## 3. Topology of the chain

```text
input → scrub NaN/Inf → leveler → [kernel: movable stages in ChainOrder] → post gain → limiter → dither → output
```

- **Kernel** (`runtime/kernel.rs`). Knows its nodes by number only and enforces strict **1× WCET** (no stage or chain stretch ever runs two instances in parallel on the same sample). A stage that is off is replaced by a single delay line of its latency, so switching never moves the audio in time. A single-stage bypass (`run_slot`) crossfades that stage continuously with its delay line over 10 ms (no volume dip). Structural transitions — reordering active stages (`ChainOrder`), changing `Compressor3` transform/granularity (`pending`/`adopt`), or replacing a host convolver / live node (`replace`) — run a deterministic **Mute-Swap**: 5 ms half-cosine (`C^1`) fade-out → swap at silence (clearing downstream signal buffers while preserving `Compressor3` gain reduction) → silent warm-up when `settle > 0` → 5 ms half-cosine fade-in with $C^1$ input ramping so echo/FDN stages never ingest a step discontinuity.
- **Rack** (`runtime/rack.rs`). Maps node numbers to the core's single-instance modules and the host's processors in `HostSlots`.
- **Host slots.** The convolver pair and the live node belong to the host and are lent for each block via `HostSlots<'a, L>`. `StereoConvolverSlot<'a>` uses `&mut dyn ConvolverNode`, allowing the host to plug in either `TimeLessNupcConvolver` (100% safe, owned, native unordered `timeless-fft`) or `HybridNupcConvolver` (`no_std`) cleanly without extra lifetimes or generics on `HostSlots`. One virtual call per convolved chunk is the price.
- **Latency.** Fixed by the sample rate: the saturator's 40 samples and the limiter's lookahead (240 at 48 kHz) are spent whether they run or not. It grows only while the compressor runs in a spectral transform (`Tight WOLA`, `Pseudo-MR`, or `Dual-Res` — frame length `512`/`1024`/`2048` default/`4096` at 44.1/48 kHz, scaled at 96/192 kHz up to `16384`) and by the delay built into an impulse response (its loudest tap). `Controller::latency_samples` reports it one block later.

| fs | 44.1 kHz | 48 kHz | 96 kHz | 192 kHz |
| :--- | ---: | ---: | ---: | ---: |
| Samples, compressor off or `TimeLr4` | 261 | 280 | 296 | 296 |
| Samples, spectral compressor (`Granularity::G2048` default) | 2309 | 2328 | 4392 | 8488 |

## 4. Real-time contracts

- **No heap, no lock, no blocking on the audio thread**: `AureliaCore::process_*`, `Engine::process`, every `DspModule::process` and the Faust node. `aurelia-host/tests/realtime.rs` counts heap calls with a counting global allocator while the control thread sends every kind of command, `LiveParamByIndex` on a Faust program included: 0 in every run.
- **Queues.** Changes travel on a wait-free SPSC ring (`rtrb`, 256 places); replaced objects travel back on another and are freed by the controller (`send`, `try_send`, `collect`), never on the audio thread while the controller lives.
- **Errors are values.** `AureliaError` (`#[non_exhaustive]`, `Display`, `core::error::Error` under `no_std`) is the one error type of the core and the engine. `try_prepare` and `Engine::try_new` refuse a sample rate outside 8–384 kHz (NaN and infinity included) and short memory; `Controller::try_send` hands the command back with `QueueFull` or `EngineDisconnected`, and refuses a `Param` the stage does not have, or a non-finite value, before it reaches the queue. `prepare` (an `Option`), `send` (the command alone) and `Engine::new` (panics) remain as thin wrappers.
- **SemVer.** `AureliaError`, `Command` and `Meters` are `#[non_exhaustive]`. `CoreParams` and `EqBand` are not, on purpose: callers build them as `CoreParams { stages, ..CoreParams::default() }`, which `#[non_exhaustive]` forbids outside the crate.
- **Non-finite input.** Audio is scrubbed at the input and after a live node; a non-finite control is ignored by the stage that receives it (and refused by `try_send`).
- **`unsafe`.** Confined to `aurelia-owned` (Miri in CI), `crates/aurelia-jni/src/ffi/` (`// SAFETY:` + `catch_unwind` at every C/JNI boundary), and the counting allocators of the real-time zero-alloc tests (`aurelia-host/tests/realtime.rs`, `aurelia-host/tests/convolver_timeless.rs`, `aurelia-jni/tests/jitter_and_rt.rs`). CI greps for any other.

## 5. Memory and stack

Measured at 48 kHz (`examples/block_sizing.rs`, README):

| What | Size |
| :--- | ---: |
| `AureliaCore` state (single-instance modules, no `Spares`, no `old_lines`, no `heard` buffer) | 30.9 KiB |
| Core workspace (`core_workspace_len`): reverb 60 KiB and worst-case compressor (`G4096 + DualRes`) 276 KiB, each once, plus single delay lines | 337 KiB |
| `TimeLessNupcConvolver` per channel (`PreparedIr` + runtime), 4096 taps / 65536 taps | 139 KiB (38 shared + 100 rt) / 1341 KiB (543 shared + 798 rt) |
| `StereoIr` total (single stereo pair; `L==R` shared `Arc<PreparedIr>` / true stereo `L!=R`), 4096 taps | 242 KiB / 280 KiB |
| `StereoIr` total (single stereo pair; `L==R` shared `Arc<PreparedIr>` / true stereo `L!=R`), 65536 taps | 2142 KiB (2.09 MiB) / 2685 KiB (2.62 MiB) |
| Command queue | 256 places |

Memory that depends on the sample rate is lent by the caller, sized by `*_workspace_len(fs)`. The stack frames of the audio thread are bounded by the assembly audit (section 7): at most 960 B on AArch64 (`aurelia_hotloop_kernel`; `Compressor3::run` 912 B; `Kernel::run_slot` 672 B; `Kernel::run_swap` 256 B).

## 6. State and presets

`ChainState` (`aurelia-host/src/runtime/state.rs`) mirrors what the control side sent: switches, order, post gain, every control of every stage, EQ bands, leveler, limiter, dither. `apply_to` sends it all to a new engine (controls first, switches last, so a stage switched on starts with its controls in place); applying a state is bit-identical to sending the same commands by hand (tested). Its text is one `key = value` per line, controls under `Stage.control name`, never positions, so a preset survives added modules and controls; unknown keys are skipped, an order naming a stage twice is `InvalidChainOrder`, a non-finite control `NonFiniteParam`. A dither profile of `auto` follows the engine's rate. No serialization crate is used.

## 7. Verification in CI

| Job | What it holds |
| :--- | :--- |
| `hygiene-and-provenance` | `cargo fmt --check`; SPDX license and copyright on every `.rs` and `.py` (`scripts/check_headers.py`); `cargo doc` with warnings as errors; `#![forbid(unsafe_code)]` in every crate root; `unsafe` confined; no third-party trademarks anywhere in the tree |
| `aurelia-owned-miri` | The only `unsafe` code under Miri |
| `aurelia-core-nostd` | `aurelia-core` alone with exactly its three dependencies: `no_std` on the host, `aarch64-unknown-none` and `thumbv7em-none-eabihf`; clippy; its tests |
| `workspace` | Clippy and the tests of every crate (x86-64), `aurelia-host --no-default-features`, `aurelia-jni` with and without `faust`, the CLI end to end |
| `android-aarch64-lib` | Cross-compiles `libaurelia_jni.so` (`aarch64-linux-android`), checks `SONAME` and exported C/JNI symbols, builds `:app:assembleDebug` and uploads the APK artifact |
| `workspace-aarch64` | Release tests of every crate and the CLI on ARM64 |
| `asm-audit` | The hot loops in the release disassembly, x86-64 AVX2+FMA (`target-cpu=x86-64-v3`) and AArch64 NEON |
| `oracle-mpmath` | The real code against a 169-bit reference, on x86-64 and ARM64 |

### 7.1 Assembly audit (`asm-audit`)

`crates/aurelia-host/examples/asm_hotloops.rs` has one outlined `aurelia_hotloop_*` function per stage the audio thread runs (EQ, limiter, reverb, compressor in either domain, saturator, virtual bass, crossfeed, widener, dither, and the whole chain in a steady block). `scripts/check_asm.py` reads `llvm-objdump -d --demangle` of its release build, follows direct calls from those roots into `aurelia_core`, and fails on any allocator call, any panic edge inside a loop (a branch from inside a backward-branch range to a panic call or its cold block) and any stack frame over 2048 B. Calls through a vtable cannot be followed; every module reached that way has a root of its own. `HybridNupcConvolver` is not followed: its loops are those of `rtconv-simd`, inlined into it, which this repository does not change; the auditor lists it as not followed.

The first run found 142 panic edges in the loops of 11 functions and a 7600 B frame. Indices the compiler could not see in range (node numbers from orders read at run time, ring positions, slices at offsets) are now taken `% N`, saturated with `min`, or asked with `get`, `get_mut` and `split_at_*_checked`; the Mute-Swap path (`run_swap`) is out of line and requires no stack copies or spare state. None of it changes a sample for a valid state: the suites and the oracle give the same numbers. Measured on an ARM64 Android phone, release build as in CI (including `aurelia_hotloop_compressor_lr4`, `_wola`, `_dual_res`, and `aurelia_hotloop_convolver_timeless` following `aurelia_host::convolver::*`): 47 functions reached, 0 allocator calls, 0 panic edges in loops, largest frame 960 B (`aurelia_hotloop_kernel` = 960 B, `Compressor3::run` = 912 B, `Kernel::run_swap` = 256 B, `TimeLessNupcConvolver::process_block` = 240 B, `StageRuntime::*` <= 192 B).

### 7.2 Metrological oracle (`oracle-mpmath`)

`crates/aurelia-host/examples/oracle_dump.rs` runs the real code on fixed inputs and prints what it computes; `scripts/verify_oracle_mpmath.py` checks every number against `mpmath` at 186 bits (`mp.dps = 55`) over the same quantized inputs (the LCG noise is regenerated bit for bit; other inputs are printed with the outputs). Measured on AArch64:

| Check | Largest deviation | Tolerance, and what sets it |
| :--- | ---: | :--- |
| BS.1770-5 K-weighting: momentary loudness of stereo noise at 44.1/48/96/192 kHz and of 100 Hz to 12 kHz tones at 48 kHz, against the analog-prototype design | 6.0e-7 LU | 1e-4 LU: the meter returns `f32` |
| The same at 48 kHz against the coefficients tabulated in BS.1770-5 | 2.0e-7 LU | 1e-4 LU |
| The 48 kHz design against the table | 9.7e-17 | 1e-8: the table prints 14 decimals |
| 997 Hz 0 dBFS calibration | 0.00066 LU from −3.01 LKFS | 0.1 LU (BS.1770-5, EBU Tech 3341) |
| Matched bells and shelves: impulse response through the bank | 3.7e-8 of its peak | 1e-6: `f32` output |
| Matched: magnitude the bank reports | 3.2e-12 dB | 1e-6 dB |
| Matched: the design against the analog prototype, to 20 kHz | 0.51 dB (bell, −9 dB at 10 kHz) | 0.9 dB bells, 0.75 dB shelves (the limits stated in the README) |
| Compressor static curve and soft knee, 72 levels | 6.4e-7 dB | 2e-5 dB: `f32` arithmetic |
| Linear-phase FIR taps against the same design in `mpmath` | 1.5e-8 of the largest tap | 1e-6: `f32` taps |
| Linear-phase FIR, 511 taps, magnitude against the Audio EQ Cookbook curve, 300 Hz to 20 kHz | 0.161 dB | 0.25 dB: the Kaiser window (80 dB) smooths the curve over about 0.5 kHz |
| Minimum-phase FIR, 512 taps, the same | 4.5e-7 dB | 0.05 dB |
| Minimum-phase FIR: largest Schur–Cohn reflection coefficient | 0.173 | below 1: every zero inside the unit circle |
| 4× true-peak detector on six signals | 1.1e-6 dB | 1e-4 dB: `f32` accumulation |
| Minimum-phase FIR: its phase against Kolmogorov's phase of its own magnitude, by Simpson 1/3 quadrature without any FFT (S = 1536, 600 harmonics), 300 Hz to 20 kHz | 2.7e-14 rad | 1e-8 rad: quadrature and truncation of the series |
| The same against the minimum phase of the Audio EQ Cookbook curve | 3.5e-8 rad | 1e-6 rad: `f32` taps |
| IR resampler, 44.1 → 48 kHz and 96 → 48 kHz: kernel against the same formula in `mpmath` | 1.8e-8 of the largest tap | 1e-6: `f32` output |
| Resampler gain from DC to 20 kHz | 2.0e-6 dB | 0.02 dB |
| Resampler images (44.1 → 48 kHz, tones 1 to 21.5 kHz) and aliases (96 → 48 kHz, tones 24.5 to 44 kHz) | -135 dB | -120 dB |
| Compressor LR4+AP2 unity sum flatness (20 Hz–20 kHz, 44.1–192 kHz) | 8.7e-11 dB | 1e-4 dB |
| Compressor LR4+AP2 24 dB/oct low stopband slope (600 → 1200 Hz) | 0.114 dB/oct | 1.0 dB/oct |
| Compressor Tight WOLA & Dual-Res unity reconstruction error (`f32`) | -139.0 dB (SNR 139 dB) | -120.0 dB (SNR >= 120 dB) |
| Compressor fast 0.5 ms attack (`time constant = 0 ms`) vs 186-bit Giannoulis recurrence | 9.5e-7 dB | 1e-3 dB |

## 8. Known limitations

- Each stage exists once in the chain; there is no gate or expander.
- Stages switched on, and a convolver or Faust program moved or replaced, start with empty memory: their tails build up again.
- The saturator is 4× oversampled without antiderivative antialiasing: with 15–20 kHz tones it aliases at −139 dBFS (no drive, −20 dBFS), −94 dBFS (no drive, −1 dBFS) and −64 dBFS (6 dB drive, −1 dBFS).
- The limiter guarantees its ceiling on the BS.1770 4× meter, which under-reads: at −1 dBTP a 32× reference shows −0.76 dBTP on EBU signal 20 at +6 dB and +0.4 dBTP on full-band white noise.
- Matched bells stay within 0.9 dB of the analog curve up to 20 kHz and shelves within 0.75 dB (RBJ: up to 6.5 dB), over centres to 20 kHz, Q 0.7 to 2 and ±12 dB.
- Switching compressor transforms or granularities, reordering active stages, or replacing an impulse response / live node performs a 5 ms half-cosine fade-out → silent swap (+ silent warm-up when `settle > 0`) → 5 ms half-cosine fade-in (strict 1× WCET, zero clicks, no comb-filtering across mismatched latencies). `TimeLr4` is an all-pass sum (`AP2(f2) * AP2(f1)`) with flat magnitude (`< 1e-10 dB`) and minimum-delay phase dispersion around its crossover frequencies.
- Virtual bass makes sum and difference tones of two bass notes in the same band.
- On a slow phone core the 99.9th percentile of block time can pass the deadline at small blocks (README, Block size); keep the audio thread on a fast core or use 512 frames or more.
- A Faust program with a delay of its own adds it to the latency unreported.
- An impulse response resampled to the engine's rate starts `resample_lead` samples (about 2 ms) before its first tap, where the band-limited continuation rings; the latency counts it. The WAV reader takes PCM 16/24/32-bit and float 32-bit, mono or stereo, only; 8-bit, 64-bit float, compressed and multichannel files are refused.
- Nothing was measured on Cortex-M hardware, and nothing was listened to.

## References

Standards: ITU-R BS.1770-5 (2023), *Algorithms to measure audio programme loudness and true-peak audio level*; EBU Tech 3341 and Tech 3342, *Loudness metering* and *Loudness range*; IBM and Microsoft (1991), *Multimedia Programming Interface and Data Specifications 1.0* (RIFF/WAVE), and Microsoft's `WAVEFORMATEXTENSIBLE`.

- Bauer, B. B. (1965). Improving headphone listening comfort. *J. Acoust. Soc. Am.* doi:10.1121/1.1939582
- Bilbao, S., Esqueda, F., Parker, J. D., Välimäki, V. (2017). Antiderivative antialiasing for memoryless nonlinearities. *IEEE Signal Processing Letters* 24(7). doi:10.1109/LSP.2017.2675541
- Cizek, V. (1970). Discrete Hilbert transform. *IEEE Trans. Audio and Electroacoustics* 18(4). doi:10.1109/TAU.1970.1162139
- Dal Santo, G., et al. (2024). Feedback delay network optimization. Preprint.
- Damera-Venkata, N., Evans, B. L., McCaslin, S. R. (2000). Design of optimal minimum-phase digital FIR filters using discrete Hilbert transforms. *IEEE Trans. Signal Processing* 48(5). doi:10.1109/78.840000
- Dattorro, J. (1997). Effect design, Part 1: Reverberator and other filters. *J. Audio Eng. Soc.* 45(9).
- García, G. (2002). Optimal filter partition for efficient convolution with short input/output delay. AES 113th Convention.
- Giannoulis, D., Massberg, M., Reiss, J. D. (2012). Digital dynamic range compressor design: A tutorial and analysis. *J. Audio Eng. Soc.* 60(6).
- Hill, A. J., Hawksford, M. O. J. (2010). A hybrid virtual bass system for optimized steady-state and transient performance. 2nd Computer Science and Electronic Engineering Conference. doi:10.1109/CEEC.2010.5606489
- Holighaus, N., Dörfler, M., Velasco, G. A., Grill, T. (2013). A framework for invertible, real-time constant-Q transforms. *IEEE Trans. Audio, Speech, and Language Processing* 21(4), 775–785. arXiv:1210.0084
- Linkwitz, S. H. (1976). Active crossover networks for noncoincident drivers. *J. Audio Eng. Soc.* 24(1), 2–8.
- Kaiser, J. F. (1974). Nonrecursive digital filter design using the I0-sinh window function. IEEE International Symposium on Circuits and Systems.
- Kalinichenko (2006). Smooth and safe parameter interpolation of biquadratic filters in audio applications.
- Lee, T., Lee, S., Park, Y.-C., Youn, D. H. (2013). Virtual bass system based on a multiband harmonic generation. IEEE ICCE. doi:10.1109/ICCE.2013.6486947
- Lipshitz, S. P., Wannamaker, R. A., Vanderkooy, J. (2004). Dithered noise shapers and recursive digital filters. *J. Audio Eng. Soc.* 52(11).
- Moon, Park, Whang (2016). Phase-matched harmonic generation and variable slope exponential weighting for virtual bass system. *Journal of Broadcast Engineering* 21(6). doi:10.5909/JBE.2016.21.6.889
- Mu, H., Gan, W.-S., Tan, E.-L. (2012). A psychoacoustic bass enhancement system with improved transient and steady-state performance. IEEE ICASSP. doi:10.1109/ICASSP.2012.6287837
- Oo, N., Gan, W.-S. (2008). Harmonic analysis of nonlinear devices for virtual bass system. ICALIP. doi:10.1109/ICALIP.2008.4590264
- Orfanidis, S. J. (1997). Digital parametric equalizer design with prescribed Nyquist-frequency gain. *J. Audio Eng. Soc.* 45(6).
- Pei, S.-C., Lin, H.-S. (2006). Minimum-phase FIR filter design using real cepstrum. *IEEE Trans. Circuits and Systems II* 53(10). doi:10.1109/TCSII.2006.882193
- Smith, J. O., Gossett, P. (1984). A flexible sampling-rate conversion method. IEEE ICASSP. doi:10.1109/ICASSP.1984.1172555
- Smith, J. O. *Physical Audio Signal Processing*. CCRMA, Stanford University (online book).
- Välimäki, V., Laakso, T. I. (1998). Suppression of transients in variable recursive digital filters with a novel and efficient cancellation method. *IEEE Trans. Signal Processing* 46(12). doi:10.1109/78.735314
- Välimäki, V., Prawda, K., Schlecht, S. J. (2024). Two-stage attenuation filter for artificial reverberation. *IEEE Signal Processing Letters*. doi:10.1109/LSP.2024.3352510
- Vicanek, M. (2016). Matched second order digital filters. Technical note.
- Wefers, F. (2015). *Partitioned convolution algorithms for real-time auralization*. PhD thesis, RWTH Aachen University.
- Wishnick, A. (2014). Time-varying filters for musical applications. DAFx-14.
- Wunder, G., Boche, H. (2003). Peak value estimation of bandlimited signals from their samples, noise enhancement, and a local characterization in the neighborhood of an extremum. *IEEE Trans. Signal Processing* 51(3). doi:10.1109/TSP.2002.808086
