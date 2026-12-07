# UI handoff: what the app layer gets from the engine

For whoever builds the Android app (Kotlin and/or Slint). State: 2026-12-07.

## What exists and what does not

| Exists | Does not exist |
| :--- | :--- |
| DSP engine (`aurelia-core`, `no_std`, no heap on the audio thread) | Android app, audio capture and playback |
| Control library (`aurelia-host`: parameter publishing, FFT, FIR design, Faust) | JNI layer or any `cdylib` crate |
| Verification CLI | **A way to change effect parameters while audio runs** (see Threading) |

`cargo test --workspace` passes natively on ARM64 Android (Termux). Nothing was tried inside an app process.

## Threading

The audio thread owns `AureliaCore`, the convolvers and the live node. All their setters take `&mut`.

| UI changes | Mechanism |
| :--- | :--- |
| Stage on/off, post gain, order | `AtomicCoreParams` (exists): `store` from the UI, `load` at the start of each block |
| Any effect parameter (EQ band, drive, width, reverb, ceiling, Faust slider) | **To be built.** Suggested: a single-producer single-consumer queue of commands, drained at the start of each block |
| New impulse response or Faust program | **To be built.** Prepare it off the audio thread, hand it over, take the old one back to drop it |

Use **one** writer thread for `AtomicCoreParams`: `load`, edit, `store` from two threads loses updates.

`AureliaCore<'a>` and `HybridNupcConvolver<'a, _>` borrow their memory. The simplest shape is an audio thread function that owns the buffers as locals:

```rust
fn audio_thread(fs: f64, shared: std::sync::Arc<AtomicCoreParams>) {
    let mut reverb = vec![0.0; fdn_workspace_len(fs)];
    let mut core = AureliaCore::prepare(fs, &mut reverb).expect("workspace size");
    let (mut left, mut right) = (vec![0.0f32; 256], vec![0.0f32; 256]);
    loop {
        // drain parameter commands here
        core.params = shared.load();
        // read one block into left/right
        core.process_f32_planar::<RtFftBackend, BypassLiveNode>(&mut left, &mut right, None, None);
        // write it out
    }
}
```

Swapping impulse responses without allocating on that thread needs workspaces that outlive it (for example two leaked `'static` buffers, used alternately).

## The strip: input on top, output at the bottom

- Movable modules: `Stage::{Saturator, Eq, Convolver, Live, Crossfeed, Widener, Reverb}`, one of each.
- Pinned at the bottom, not draggable: post gain + limiter, then dither.
- Drag and drop: `params.order = params.order.moved(from, to)` with positions `0..STAGE_COUNT`.
- Presets: `ChainOrder::to_bits()` / `from_bits()` is one `u64`; `from_bits` rejects invalid words.
- A change of order or of a stage switch fades out 5 ms and back in 5 ms. A stage switched back on starts empty, so a reverb or convolver rebuilds its tail.
- Switching the limiter or the dither acts at once.

## Parameters

None of these are smoothed: ramp or rate-limit while a control is dragged.

| Module | Call | Ranges | Notes |
| :--- | :--- | :--- | :--- |
| Saturator | `core.analog.set_params(drive_db, warmth)` | 0..12 dB, 0..1 | Aliases on loud high tones |
| EQ | `core.eq.configure_bands(fs, &[EqBand])` | 10 Hz..0.49 fs, Q 0.1..24, 64 sections | See below |
| Convolver | `HybridNupcConvolver::memory_requirements`, then `prepare` | tested to 65536 taps | `DEFAULT_HEAD_LEN`, `RtFftBackend::new()` at setup only |
| Live | `FaustLiveNode::from_source(name, code, fs, block, backend)`, `params()`, `set_param` | | 2→2 and 1→1 process stereo; 0→1/2 are sources; other shapes pass the input through |
| Crossfeed | `core.crossfeed.configure(fs, preset)` | `Default`, `Cmoy`, `JMeier`, `Custom` 300..2000 Hz, 1..15 dB | |
| Widener | `core.widener.configure(fs, width, bass_mono_hz)` | 0..2, 40..400 Hz | |
| Reverb | `core.reverb.set_params(rt60_s, damp_hz, wet)` | 0.1..20 s, 200 Hz..0.45 fs, 0..1 | Offer at most 2 s: above that the network has too few modes (see the literature review) |
| Limiter | `core.limiter.configure(fs, ceiling_db, release_ms, lookahead_ms)` | −24..0 dB, 5..2000 ms, 0.5..5 ms | Resets its delay line: apply on release of the control |
| Dither | `core.dither = StereoDither::new(bits, profile)` | 8..24 bits | Off by default |
| Post gain | `params.post_gain_lin` | linear | `db_to_lin` converts |

EQ low-pass and high-pass orders: Butterworth 2 to 12; Linkwitz-Riley only 4, 8 and 12 (2, 6 and 10 are rounded **up**); Bessel 2, 4 and 6 (higher gives 6). Offer only those.

For drawing the EQ curve, keep a second `ParametricEqBank` on the UI side and call `combined_magnitude_at(fs, f)`.

Meters: only `core.limiter.gain_reduction_db()`. There is no level, spectrum or loudness meter.

FIR design (off the audio thread): `design_eq_linear_phase_fir`, `design_eq_minimum_phase_fir`, `design_eq_wls_fir`, `design_eq_arbitrary_phase_fir`; AutoEq "GraphicEQ" text goes through `parse_graphic_eq` and `design_minimum_phase_fir` (at most 8192 taps).

## Block size

256 frames at 48 kHz. Measurements and memory use are in the [README](../README.md#block-size). Buffer enough to absorb single slow blocks on a busy phone.

## Getting the audio on Android without root

- Capture with `AudioPlaybackCaptureConfiguration` (Android 10+). It needs `RECORD_AUDIO` and the user's `MediaProjection` consent. ([Android docs](https://developer.android.com/media/platform/av-capture))
- Only `USAGE_MEDIA`, `USAGE_GAME` and `USAGE_UNKNOWN` can be captured, and an app can opt out.
- [RootlessJamesDSP](https://github.com/timschneeb/RootlessJamesDSP) is the working precedent. Its README lists Spotify and Chrome as not capturable, added latency, and conflicts with other `DynamicsProcessing` apps. Its manifest also declares `DUMP` and `FOREGROUND_SERVICE_MEDIA_PROJECTION`; `DUMP` is granted over ADB, not by the user in the UI.

Check its license before copying code.
