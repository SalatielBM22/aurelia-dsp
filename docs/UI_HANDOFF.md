# UI handoff: what the app layer gets from the engine

For whoever builds the Android app (Kotlin and/or Slint). State: 2026-12-07, with `Engine`/`Controller`, compressor (time or frequency domain), leveler, virtual bass and smoothed controls.

**If you built against the previous `main`:** the per-stage `*_enabled` booleans of `CoreParams` became `stages: StageSet`; there are nine stages instead of seven, so saved order words are rejected and have to be rebuilt; drive the audio through `Engine`/`Controller` (below) instead of `AureliaCore` and `AtomicCoreParams`.

**Changed in PR #10:** errors are one enum, `AureliaError`. `Engine::try_new` returns `Result<_, AureliaError>` (it was an `Option`); `Controller::try_send` hands a command back with the reason (`QueueFull`, `EngineDisconnected`, or for a `Param` the stage does not have or a non-finite value, `UnknownStageParam` / `NonFiniteParam`), and `send` still works as before. `Command` and `Meters` are `#[non_exhaustive]`: match `Command` with a `_` arm and build `Meters` from `Meters::default()`. New: `Command::LiveParamByIndex` for Faust sliders and `ChainState` for presets and for restoring everything after a change of sample rate (below). Code on `AureliaCore` itself: `process_with_spares` takes one `HostSlots` instead of seven arguments. Module paths are unchanged.

**Changed in PR #9:** no change of order, switch, response or program leaves a hole any more, and the latency moves only with the compressor's domain and with the delay built into a response (below). `Engine::try_new` refuses a sample rate outside 8–384 kHz (`Engine::new` panics on it); `Meters` gained the output peaks; `RtFftBackend` became `TimeLessFftBackend`. Code on `AureliaCore` itself: size the memory with `core_workspace_len`, `dip`/`dip_remaining` gave way to `replace`/`replacing`, and `process_with_spares` takes the FFT engine for the compressor as its last argument.

## What exists and what does not

| Exists | Does not exist |
| :--- | :--- |
| DSP engine (`aurelia-core`, `no_std`, no heap on the audio thread) | Android app, audio capture and playback |
| `Engine` / `Controller` in `aurelia-host`: every change reaches the audio thread while it plays | JNI layer or any `cdylib` crate |
| FIR design, Faust, loudness, gain and output peak meters, verification CLI | Spectrum meter |

`cargo test --workspace` passes natively on ARM64 Android (Termux). Nothing was tried inside an app process.

## Threading

`Engine::try_new(sample_rate)` returns two halves (`Engine::new` is the same, panicking on a rate outside 8–384 kHz). Both own all their memory, so they can be stored behind a JNI handle.

- `Engine`: move it to the audio thread; call `process(&mut left, &mut right)` with planar `f32` blocks of any length. It never locks or allocates.
- `Controller`: keep it on **one** thread (the UI's, or a worker). `send(Command)` queues a change for the next block; `meters()` reads the last block.

```rust
let (mut engine, mut control) = Engine::try_new(48_000.0)?;

// control thread
let params = CoreParams { stages: StageSet::of(&[Stage::Eq, Stage::Reverb]), ..CoreParams::default() };
control.send(Command::Params(params)).ok();
let wet = Stage::Reverb.param_index("wet").unwrap();
control.send(Command::Param { stage: Stage::Reverb, index: wet, value: 0.2 }).ok();
let mut bank = ParametricEqBank::new();          // keep this one to draw the curve
bank.configure_bands(control.sample_rate(), &bands);
control.send(Command::Eq(Box::new(bank))).ok();

// audio thread
loop {
    // read one block into left/right
    engine.process(&mut left, &mut right);
    // write it out
}
```

- `send` returns the command when the queue (256) is full, which means the audio thread is not running. Keep the last value and send it again. `try_send` says why as well, an `AureliaError`.
- Build `StereoIr::new(&left_ir, &right_ir)` and `FaustLiveNode` off the audio thread; both allocate. A Faust program compiles in milliseconds, so use a worker if the UI must not stall.
- Replaced responses and programs are freed inside `send` (or `collect()`), never on the audio thread.
- Replacing an impulse response or a program while its stage plays crossfades from the old one to the new, without a hole. The new one starts empty, so its tail builds up again.
- `AtomicCoreParams` still exists for code that drives `AureliaCore` directly; with `Engine` you do not need it.

| Change | Command |
| :--- | :--- |
| Switches, post gain, order | `Params(CoreParams)` |
| EQ | `Eq(Box<ParametricEqBank>)` |
| Any other control of a stage | `Param { stage, index, value }` |
| Leveler, loudness reset | `Leveler`, `ResetLoudness` |
| Limiter, dither | `Limiter`, `Dither` |
| Impulse response, live program, its sliders | `ImpulseResponse`, `LiveNode`, `LiveParamByIndex { index, value }` (index into `FaustLiveNode::controls()`; nothing allocated, use it while dragging), `LiveParam { name, value }` |

## The strip: input on top, output at the bottom

- Movable modules: `Stage::ALL` (`Saturator, Eq, Convolver, Live, VirtualBass, Crossfeed, Widener, Reverb, Compressor`), one of each. Build the strip from `Stage::ALL` and `stage.name()`, so that new modules appear by themselves.
- Pinned at the top, not draggable: the leveler (`leveler_enabled`).
- Pinned at the bottom, not draggable: post gain + limiter, then dither.
- Drag and drop: `params.order = params.order.moved(from, to)` with positions `0..STAGE_COUNT`.
- Presets: keep a `ChainState` beside the controller and change it as you send (`state.params`, `state.set_value(stage, index, value)`, `state.eq_bands`, the leveler, limiter and dither fields). `state.to_string()` is the preset text, saved by `stage.name()` and parameter name; `text.parse::<ChainState>()?` reads it back, skipping what it does not know; `state.apply_to(&mut control)?` sends all of it, for instance to a new `Engine` after the device changed the sample rate (the EQ is designed again at the new rate). Do not store positions or indices yourself (nor the `u64` of `ChainOrder::to_bits()`): they change when modules or controls are added.
- **A drag is heard as a crossfade, never as a hole or a click.** The old order keeps playing while the new one fills up beside it, then one turns into the other: about 20 ms, or 47 ms when the dragged stretch includes the compressor. A drag made during another is taken up after it. The convolver and Faust programs move the same way (the engine keeps a second instance of each, so an impulse response takes twice its memory); their tails start again.
- A switch crossfades that stage alone over 10 ms; the others do not notice. Switching on, the stage first fills up unheard (10 ms, plus its delay and, for a linear-phase impulse response, the delay built into it), then fades in. It starts empty, so a reverb or convolver builds its tail again.
- Switches are `params.stages`: `params.stages.set(Stage::Reverb, true)`.
- The limiter's switch is crossfaded too, over 5 ms. The dither's acts at once.

## Latency

It does not change with switches, the order or the limiter. It grows while the compressor is on in the frequency domain, and by the delay built into an impulse response (the position of its loudest tap, as in a linear-phase filter) while the convolver is on. Read `Controller::latency_samples()` after every such change, one block later, to keep picture and sound together; never hard-code it.

| fs | 44.1 kHz | 48 kHz | 96 kHz | 192 kHz |
| :--- | ---: | ---: | ---: | ---: |
| Samples, compressor off or in the time domain | 261 | 280 | 296 | 296 |
| Samples, compressor in the frequency domain | 1541 | 1560 | 2856 | 5416 |

Turning the frequency domain on or off crossfades over 10 ms between two signals 26.7 ms apart (at 48 kHz): no click, but a sustained tone can comb-filter for that moment. A Faust program with a delay of its own adds that on top, unreported.

## Parameters

`stage.params()` describes every scalar control of a stage: `name`, `unit`, `min`, `max`, `default` and `smooth`. Build the sliders from it. Send `Command::Param { stage, index, value }`; out of range is clamped and non-finite is ignored.

While the stage plays, a `smooth` control travels to the new value over 20 ms, the post gain does so sample by sample and an EQ bank glides, so sliders can be sent as they are dragged. The others (compressor attack and release, and its domain, a switch from 0 to 1) are not ramped.

| Stage | Controls (`name`: range, default) | Notes |
| :--- | :--- | :--- |
| Saturator | `drive`: 0..12 dB, 0 · `warmth`: 0..1, 0.2 | Delays the signal by 40 samples. Hard drive on loud highs aliases (README) |
| VirtualBass | `cutoff`: 50..250 Hz, 120 · `harmonics`: −24..12 dB, 0 · `slope`: 0..18 dB, 6 · `remove bass`: 0..1, 0 | Set `cutoff` to where the loudspeaker gives up. `remove bass` at 1 spares a small speaker |
| Crossfeed | `cutoff`: 300..2000 Hz, 700 · `feed`: 1..15 dB, 4.5 | Presets are pairs: default 700 / 4.5, Cmoy 700 / 6, Jan Meier 650 / 9.5 |
| Widener | `width`: 0..2, 1 · `mono below`: 40..400 Hz, 120 | |
| Reverb | `decay`: 0.1..20 s, 1.8 · `damping`: 200..20000 Hz, 6500 · `wet`: 0..1, 0.25 | Offer at most 2 s: above that the network has too few modes (see the literature review) |
| Compressor | `low`, `mid`, `high` × (`threshold` −60..0 dB, `ratio` 1..20, `lift below` −70..0 dB, `lift ratio` 1..10, `makeup` ±12 dB) · `attack` 0.5..500 ms · `release` 5..5000 ms · `low crossover` 40..1000 Hz, 150 · `high crossover` 1000..16000 Hz, 4000 · `frequency domain` 0..1, 0 | Named `"mid ratio"` and so on. Levels are dBFS with a full-scale sine at 0. See below |

### Compressor: time or frequency domain

`frequency domain` at 0 splits the bands in time, at 1 in frequency. Both follow the two crossover controls, which can be dragged while it plays.

| | Time (0, default) | Frequency (1) |
| :--- | :--- | :--- |
| Crossovers | First order: soft, bands overlap widely | Two thirds of an octave wide (wider below about 180 Hz) |
| Delay | 0 | 1280 samples at 44.1 and 48 kHz, 2560 at 96 kHz, 5120 at 192 kHz |
| Attack | From 0.5 ms | Not faster than one frame hop, about 5 ms |

- The same settings sound different: the sharper split keeps a tone in one band, so it is compressed more fully.
- Switching has no hole: the new split fills up unheard (for its frame, 26.7 ms at 48 kHz, into the frequency domain; at once into the time domain), then takes over in a 10 ms crossfade. The two splits are 26.7 ms apart, so a sustained tone can comb-filter for that moment. The latency changes with it: read it again afterwards (see [Latency](#latency)).

Everything else:

| Control | Values | Ranges | Notes |
| :--- | :--- | :--- | :--- |
| EQ | `EqBand` list | 10 Hz..0.49 fs, Q 0.1..24, 64 sections | See below |
| Convolver | `StereoIr` | tested to 65536 taps | |
| Live | `FaustLiveNode::from_source(name, code, fs, block, backend)`, `params()` | respect each slider's `min`/`max` | 2→2 and 1→1 process stereo; 0→1/2 are sources; other shapes pass the input through |
| Leveler | target, boost cap | −30..−8 LUFS (default −16), 0..20 dB (12) | Follows the 3 s loudness: rises 1 dB/s, falls 6 dB/s, holds through pauses. Keep the limiter on |
| Limiter | ceiling, release, lookahead | −24..0 dB, 5..2000 ms, 0.5..5 ms | All can be dragged. Its delay is fixed at 5 ms, or 256 samples above 51 kHz (part of the latency); the lookahead only says how fast the gain comes down |
| Dither | bits, profile | 8..24 bits | Off by default |
| Post gain | `params.post_gain_lin` | linear | `db_to_lin` converts |

EQ low-pass and high-pass orders: Butterworth 2 to 12; Linkwitz-Riley only 4, 8 and 12 (2, 6 and 10 are rounded **up**); Bessel 2, 4 and 6 (higher gives 6). Offer only those.

For bells and shelves, `family: FilterFamily::Matched` keeps the analog shape up to 20 kHz (the default follows the RBJ cookbook, which narrows near Nyquist). Make it a per-band choice and keep RBJ as default: AutoEq presets are computed for RBJ.

For drawing the EQ curve, call `combined_magnitude_at(fs, f)` on the bank you built.

`Meters`: limiter gain reduction; compressor gain of the three bands; leveler gain; momentary, short-term and integrated loudness of the **input** (minus infinity for silence); peak of each output channel over the last block, in dBFS after limiter and dither (minus infinity for silence).

FIR design (off the audio thread): `design_eq_linear_phase_fir`, `design_eq_minimum_phase_fir`, `design_eq_wls_fir`, `design_eq_arbitrary_phase_fir`; AutoEq "GraphicEQ" text goes through `parse_graphic_eq` and `design_minimum_phase_fir` (at most 8192 taps).

## Block size

256 frames at 48 kHz. Measurements and memory use are in the [README](../README.md#block-size). Buffer enough to absorb single slow blocks on a busy phone.

## Getting the audio on Android without root

- Capture with `AudioPlaybackCaptureConfiguration` (Android 10+). It needs `RECORD_AUDIO` and the user's `MediaProjection` consent. ([Android docs](https://developer.android.com/media/platform/av-capture))
- Only `USAGE_MEDIA`, `USAGE_GAME` and `USAGE_UNKNOWN` can be captured, and an app can opt out.
- [RootlessJamesDSP](https://github.com/timschneeb/RootlessJamesDSP) is the working precedent. Its README lists Spotify and Chrome as not capturable, added latency, and conflicts with other `DynamicsProcessing` apps. Its manifest also declares `DUMP` and `FOREGROUND_SERVICE_MEDIA_PROJECTION`; `DUMP` is granted over ADB, not by the user in the UI.

Check its license before copying code.
