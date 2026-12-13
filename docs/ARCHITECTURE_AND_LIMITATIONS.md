# Architecture, Real-Time Contracts and Known Limitations

What the code is split into and why, what the audio thread is promised, what memory it takes, and where it stops being right. Numbers come from tests and benchmarks in this repository; each says where.

## 1. Crates

| Crate | Role | Contract |
| :--- | :--- | :--- |
| `aurelia-core` | All DSP and the real-time kernel | `#![no_std]` without `alloc`; `#![forbid(unsafe_code)]`; depends only on `fearless_simd`, `rtconv-simd` and `libm`; builds for `aarch64-unknown-none` and `thumbv7em-none-eabihf` |
| `aurelia-owned` | A block of memory together with the value that borrows it (`Owned<B>`) | The project's only `unsafe` code, tested under Miri |
| `aurelia-host` | `Engine`/`Controller`, `ChainState`, FFT backend, FIR design, Faust | `#![forbid(unsafe_code)]`; allocates only off the audio thread |
| `aurelia-cli` | End-to-end verification and timing | `#![forbid(unsafe_code)]` |

## 2. Module organization

Split along what is likely to change (Parnas): the DSP of a stage, how stages are run, and how the host reaches them. No `.rs` file passes 800 lines.

```text
crates/aurelia-core/src/
├── lib.rs                 AureliaCore, CoreParams, HostSlots, core_workspace_len; public re-exports (404 LOC)
├── error.rs               AureliaError
├── simd.rs                fearless_simd helpers, denormal guard, dB and Q31 conversions
├── dsp/                   the stages and their processors; know nothing of order or switching
│   ├── analog.rs          saturator (4x oversampled) and widener
│   ├── compressor.rs      three-band compressor, static curve (Giannoulis et al. 2012)
│   ├── compressor/        controls.rs (DspModule), spectral.rs (frequency-domain split)
│   ├── convolver.rs       hybrid direct + non-uniform partitioned convolver, ConvolverNode
│   ├── crossfeed.rs       bs2b
│   ├── dither.rs          TPDF and noise shaping
│   ├── eq.rs              RBJ, Butterworth, Linkwitz-Riley, Bessel, SVF, Q31, ParametricEqBank (749 LOC)
│   ├── eq/                glide.rs (coefficient glide), matched.rs (Vicanek 2016)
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
    ├── kernel.rs          order, switches and replacements with crossfades (449 LOC)
    ├── rack.rs            what the kernel's node numbers stand for; the only place kernel meets DSP
    ├── delay.rs, fade.rs  stand-in delay lines, crossfade primitives
    └── smooth.rs          20 ms control ramps, post gain ramp

crates/aurelia-host/src/
├── lib.rs                 public re-exports (33 LOC)
├── runtime/
│   ├── engine.rs          Engine (audio thread), Controller (control thread), Command, Meters, StereoIr (643 LOC)
│   ├── state.rs           ChainState and its preset text (tests in state/tests.rs)
│   ├── swap.rs            AtomicCoreParams, for hosts driving AureliaCore directly
│   └── faust_node.rs      FaustLiveNode
├── fft/timeless.rs        TimeLessFftBackend
└── fir/                   eq_fir.rs (linear, minimum, arbitrary phase, WLS), parsers.rs (AutoEq)
```

The modules of the flat layout are re-exported at the crate roots (`pub use dsp::{eq, ...}`, `pub use fft::timeless as fft_backend`), so every path that worked before the split still does.

## 3. Topology of the chain

```text
input → scrub NaN/Inf → leveler → [kernel: movable stages in ChainOrder] → post gain → limiter → dither → output
```

- **Kernel** (`runtime/kernel.rs`). Knows its nodes by number only. A stage that is off is replaced by a delay line of its latency, so switching never moves the audio in time. A switch crossfades that stage over 10 ms. A new order is run beside the old one on second instances that carry on from the same state, then crossfaded: about 20 ms, 47 ms when the stretch includes the compressor. A change asked for during another waits for it.
- **Rack** (`runtime/rack.rs`). Maps node numbers to the core's modules, their spares, and the host's processors in `HostSlots`.
- **Host slots.** The convolver pair and the live node belong to the host and are lent for each block. To be moved without dropping out each needs a second instance (a second convolver pair; `LiveDspNode::twin`). During a replacement the spare is the outgoing processor. `HostSlots` has two lifetimes: `'a` for the borrows and `'w` for the convolver's memory. The spare convolver is `&mut dyn ConvolverNode`, like the spare live node: during a replacement it belongs to another response, whose memory has a lifetime of its own, and `&mut HybridNupcConvolver<'w, F>` is invariant in `'w`. One virtual call per convolved chunk is the price.
- **Latency.** Fixed by the sample rate: the saturator's 40 samples and the limiter's lookahead (240 at 48 kHz) are spent whether they run or not. It grows only while the compressor is in the frequency domain (its frame: 1280 samples at 44.1 and 48 kHz, 2560 at 96, 5120 at 192) and by the delay built into an impulse response (its loudest tap). `Controller::latency_samples` reports it one block later.

| fs | 44.1 kHz | 48 kHz | 96 kHz | 192 kHz |
| :--- | ---: | ---: | ---: | ---: |
| Samples, compressor off or in the time domain | 261 | 280 | 296 | 296 |
| Samples, compressor in the frequency domain | 1541 | 1560 | 2856 | 5416 |

## 4. Real-time contracts

- **No heap, no lock, no blocking on the audio thread**: `AureliaCore::process_*`, `Engine::process`, every `DspModule::process` and the Faust node. `aurelia-host/tests/realtime.rs` counts heap calls with a counting global allocator while the control thread sends every kind of command, `LiveParamByIndex` on a Faust program included: 0 in every run.
- **Queues.** Changes travel on a wait-free SPSC ring (`rtrb`, 256 places); replaced objects travel back on another and are freed by the controller (`send`, `try_send`, `collect`), never on the audio thread while the controller lives.
- **Errors are values.** `AureliaError` (`#[non_exhaustive]`, `Display`, `core::error::Error` under `no_std`) is the one error type of the core and the engine. `try_prepare` and `Engine::try_new` refuse a sample rate outside 8–384 kHz (NaN and infinity included) and short memory; `Controller::try_send` hands the command back with `QueueFull` or `EngineDisconnected`, and refuses a `Param` the stage does not have, or a non-finite value, before it reaches the queue. `prepare` (an `Option`), `send` (the command alone) and `Engine::new` (panics) remain as thin wrappers.
- **SemVer.** `AureliaError`, `Command` and `Meters` are `#[non_exhaustive]`. `CoreParams` and `EqBand` are not, on purpose: callers build them as `CoreParams { stages, ..CoreParams::default() }`, which `#[non_exhaustive]` forbids outside the crate.
- **Non-finite input.** Audio is scrubbed at the input and after a live node; a non-finite control is ignored by the stage that receives it (and refused by `try_send`).
- **`unsafe`.** Only in `aurelia-owned` (Miri in CI) and in the counting allocator of the real-time test. CI greps for any other.

## 5. Memory and stack

Measured at 48 kHz (`examples/block_sizing.rs`, README):

| What | Size |
| :--- | ---: |
| `AureliaCore` state | 43 KiB |
| Core workspace (`core_workspace_len`): reverb 60 KiB and compressor 90 KiB, each twice, and the delay lines | 302 KiB |
| Convolver workspace per channel, 4096 taps / 65536 taps | 131 KiB / 1.28 MiB |
| `StereoIr` | four convolvers (a second pair for moves), so twice the above per channel |
| Command queue | 256 places |

Memory that depends on the sample rate is lent by the caller, sized by `*_workspace_len(fs)`. 
## 6. State and presets

`ChainState` (`aurelia-host/src/runtime/state.rs`) mirrors what the control side sent: switches, order, post gain, every control of every stage, EQ bands, leveler, limiter, dither. `apply_to` sends it all to a new engine (controls first, switches last, so a stage switched on starts with its controls in place); applying a state is bit-identical to sending the same commands by hand (tested). Its text is one `key = value` per line, controls under `Stage.control name`, never positions, so a preset survives added modules and controls; unknown keys are skipped, an order naming a stage twice is `InvalidChainOrder`, a non-finite control `NonFiniteParam`. A dither profile of `auto` follows the engine's rate. No serialization crate is used.

## 7. Verification in CI

| Job | What it holds |
| :--- | :--- |
| `hygiene-and-provenance` | SPDX headers; `#![forbid(unsafe_code)]` in every crate root; `unsafe` confined; no third-party trademarks |
| `aurelia-owned-miri` | The only `unsafe` code under Miri |
| `aurelia-core-nostd` | `aurelia-core` alone with exactly its three dependencies: `no_std` on the host, `aarch64-unknown-none` and `thumbv7em-none-eabihf`; clippy; its tests |
| `workspace` | Clippy and the tests of every crate (x86-64), the CLI end to end |

## 8. Known limitations

- Each stage exists once in the chain; there is no gate or expander.
- Stages switched on, and a convolver or Faust program moved or replaced, start with empty memory: their tails build up again.
- The saturator is 4× oversampled without antiderivative antialiasing: with 15–20 kHz tones it aliases at −139 dBFS (no drive, −20 dBFS), −94 dBFS (no drive, −1 dBFS) and −64 dBFS (6 dB drive, −1 dBFS).
- The limiter guarantees its ceiling on the BS.1770 4× meter, which under-reads: at −1 dBTP a 32× reference shows −0.76 dBTP on EBU signal 20 at +6 dB and +0.4 dBTP on full-band white noise.
- Matched bells stay within 0.9 dB of the analog curve up to 20 kHz and shelves within 0.75 dB (RBJ: up to 6.5 dB), over centres to 20 kHz, Q 0.7 to 2 and ±12 dB.
- The compressor's frequency domain smears up to 3.3 dB backwards onto the milliseconds before a jump (bass); switching domains crossfades between signals 26.7 ms apart (48 kHz), so a sustained tone can comb-filter for 10 ms.
- Virtual bass makes sum and difference tones of two bass notes in the same band.
- On a slow phone core the 99.9th percentile of block time can pass the deadline at small blocks (README, Block size); keep the audio thread on a fast core or use 512 frames or more.
- A Faust program with a delay of its own adds it to the latency unreported.
- Nothing was measured on Cortex-M hardware, and nothing was listened to.
