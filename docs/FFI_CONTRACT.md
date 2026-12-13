# FFI contract: what the JNI layer exposes

This is the contract `crates/aurelia-jni` implements over `aurelia-host`. Both the Kotlin side and the native C++ Oboe layer are written against this page, matching `crates/aurelia-jni/include/aurelia_audio.h` 1:1.

Conventions: every function returns an `i32` status (below) unless it says otherwise; `0` is success. Audio is planar `f32`. Sample rates are `f64` in Hz. Strings are UTF-8.

## 1. Status codes

`AureliaError` is `#[non_exhaustive]`; each variant has a fixed code, never reused. A variant added later gets the next free code; until the bridge knows it, it maps to `-100`.

| Code | Meaning | From |
| ---: | :--- | :--- |
| 0 | Success | |
| -1 | Sample rate outside 8–384 kHz, NaN or infinite | `AureliaError::InvalidSampleRate` |
| -2 | Memory lent is too small | `AureliaError::WorkspaceTooSmall` |
| -3 | The stage has no control at that index | `AureliaError::UnknownStageParam` |
| -4 | The control value is NaN or infinite | `AureliaError::NonFiniteParam` |
| -5 | The queue to the audio thread is full: the audio is not running; keep the value and send it again | `AureliaError::QueueFull` |
| -6 | The engine is gone | `AureliaError::EngineDisconnected` |
| -7 | A chain order names a stage twice | `AureliaError::InvalidChainOrder` |
| -8 | The impulse response is empty, has a NaN or infinite sample, or the convolver refused it | `AureliaError::InvalidIr` |
| -9 | The WAV file cannot be read (malformed, truncated, unsupported format, more than two channels) | `AureliaError::InvalidWav` |
| -100 | An `AureliaError` the bridge does not know | any newer variant |
| -101 | Null or stale handle | bridge |
| -102 | A Rust panic was caught at the boundary; the handle must be destroyed | bridge |
| -103 | Bad argument at the boundary: null array, length mismatch, unknown stage name | bridge |
| -104 | The audio half is taken: return it first | bridge |
| -105 | Faust: the program did not compile, or the library was built without the `faust` feature | `FaustError`, bridge |

No panic crosses the boundary: every exported function runs inside `catch_unwind` and returns `-102` instead.

## 2. Meters

`aurelia_meters(handle, out: float[14])` fills fourteen `f32`, read on the control thread from the last block. Levels in dB; minus infinity (`Float.NEGATIVE_INFINITY`) for silence.

| Index | Value | Rust field |
| ---: | :--- | :--- |
| 0 | Limiter gain reduction, dB | `Meters::limiter_gain_reduction_db` |
| 1–3 | Compressor gain of the low, middle and high band, dB, without makeup | `Meters::compressor_gain_db` |
| 4 | Leveler gain, dB | `Meters::leveler_gain_db` |
| 5 | Momentary loudness of the input, LUFS | `Meters::momentary_lufs` |
| 6 | Short-term loudness of the input, LUFS | `Meters::short_term_lufs` |
| 7 | Integrated loudness of the input, LUFS | `Meters::integrated_lufs` |
| 8–9 | Peak of the left and right output over the last block, dBFS, after limiter and dither | `Meters::peak_db` |
| 10 | Latency of the chain, samples (exact up to 2^24) | `Controller::latency_samples` |
| 11 | Sample rate of the engine, Hz | `Controller::sample_rate` |
| 12–13 | Reserved, written as 0 | future readings of `Meters` |

Indices 0–9 follow the order the engine already shares them in (`Meters::to_array`). New readings take the reserved slots before the array grows; the array only ever grows at the end.

## 3. Handles and their lifetime

One handle owns one `Engine` and its `Controller` (`Engine::try_new`). The `Controller` stays inside the handle, used from **one** control thread. The `Engine` is the audio half: it is lent to the audio callback and comes back.

| Function | Thread | Does |
| :--- | :--- | :--- |
| `aurelia_create(fs, out_handle)` | control | `Engine::try_new(fs)` with default burst sizing; on error writes no handle |
| `aurelia_create_with_burst(fs, burst_frames, out_handle)` | control | same as `aurelia_create`, sizing the jitter ring for the device's real Oboe burst (`>= max(8192, 4 * burst_frames)`) |
| `aurelia_take_audio(handle, out_audio)` | control, before the stream starts | moves the audio half (`Engine` + jitter consumer + planar scratch) out to an audio pointer and resets capture counters to 0; `-104` if it is already out |
| `aurelia_process(audio, left, right, frames)` | audio callback | `Engine::process` on planar buffers; no lock, no allocation, no JNI |
| `aurelia_process_interleaved_from_ring(audio, interleaved, frames)` | audio callback | pulls from the SPSC jitter ring (or internal 440 Hz `-18 dBFS` test tone), runs `Engine::process`, and writes interleaved stereo `f32`; no lock, no allocation, no JNI |
| `aurelia_return_audio(handle, audio)` | control, after the stream has stopped | gives the audio half back; the audio pointer is then invalid |
| `aurelia_take_capture(handle, out_capture)` | control, before capture starts | moves the jitter ring producer half out to a capture pointer; `-104` if it is already out |
| `aurelia_push_capture_interleaved(capture, interleaved, frames, out_written)` | capture thread | pushes interleaved stereo `f32` frames into the SPSC jitter ring without blocking; drops excess on overrun |
| `aurelia_return_capture(handle, capture)` | control, after capture thread joins | gives the capture half back; the capture pointer is then invalid |
| `aurelia_try_destroy(handle)` | control | frees everything; `-104` while either audio or capture half is out, and nothing is freed |
| `aurelia_capture_stats(handle, out: u32[4])` | control | the jitter buffer's counters (section 4); separate from `aurelia_meters` |
| `aurelia_set_test_tone(handle, enabled)` | control | toggles the built-in 440 Hz `-18 dBFS` diagnostic sine routed through `Engine::process` |

Order at teardown: stop the Oboe stream and wait for it to close, `return_audio`, then `try_destroy`. `try_destroy` refuses rather than free an `Engine` a callback may still be running. Replaced responses and programs come back to the control thread and are freed in `send`/`collect`, never in `aurelia_process`.

`aurelia_process` is called from native code (the Oboe callback), never through JNI per block. JNI is for the control thread only.

## 4. Capture to playback: the jitter buffer

Audio from other apps comes from `AudioPlaybackCaptureConfiguration` (Android 10+, `RECORD_AUDIO` and `MediaProjection` consent) read by `AudioRecord` on a capture thread, and goes out through an Oboe output stream whose callback runs the engine.

- Between them sits one wait-free single-producer single-consumer ring of stereo frames (`rtrb`, as inside the engine). The capture thread only pushes; the Oboe callback only pops. Neither locks or allocates after setup.
- Capacity: at least four Oboe bursts and at least two capture reads. Playback starts once the ring holds two bursts.
- Underrun (the callback finds fewer frames than it needs): it plays what there is and silence for the rest, counts the event, and does not wait.
- Overrun (the ring is full when capture pushes): capture drops the frames that do not fit and counts them; it never overwrites what the callback may be reading.
- Drift: if the fill stays above three bursts for a second, the callback drops one burst; if it reaches zero, playback restarts from the two-burst prefill. Both are counted.
- Both streams run at the engine's sample rate. If the output rate changes, build a new engine at the new rate and restore it with `ChainState::apply_to`.
- Size the Oboe buffer from `getXRunCount()` and `setBufferSizeInFrames()`; measured block times are in the README.

`aurelia_capture_stats(handle, out: u32[4])` reads the counters, written with relaxed atomics by the capture thread and the callback and read on the control thread. They start at 0 when the audio half is taken and saturate at `u32::MAX` rather than wrap.

| Index | Value |
| ---: | :--- |
| 0 | `underruns`: callbacks that found fewer frames than they needed, including restarts from the prefill |
| 1 | `overruns`: capture pushes that found the ring full and dropped frames |
| 2 | `drift_drops`: bursts the callback dropped because the fill stayed above three bursts for a second |
| 3 | `ring_fill_frames`: stereo frames in the ring when the call reads it |

## 5. Impulse responses from files

Kotlin reads the file (`ContentResolver`) into a `byte[]` and hands it to a worker thread, which calls `StereoIr::from_wav_bytes(bytes, engine_fs)`: the WAV is parsed (PCM 16/24/32-bit or IEEE float 32-bit, mono or stereo), resampled to the engine's rate when it differs (`resample_ir`: Kaiser-windowed sinc in `f64`, flat within 0.02 dB to 20 kHz, images and aliases below -120 dB; the response gains `resample_lead` samples, about 2 ms, which the engine counts in its latency), and transformed. The result is sent with `Command::ImpulseResponse`. All of this allocates and must stay off the audio thread. A malformed file is refused with a status code; nothing reaches the engine.

## 6. Faust on Android

The bridge builds `FaustLiveNode` with `FaustBackend::Interp` only. The Cranelift backend compiles to machine code at run time; it is not used inside the app. Programs are compiled on a worker thread and sent with `Command::LiveNode`; sliders go through `Command::LiveParamByIndex`, which allocates nothing.

The interpreter is slow: in `tests/realtime.rs` (release, this repository's ARM64 phone) the full chain with an interpreted program had a slowest block of 11 ms in one run and 18 ms in another against a 5.33 ms deadline at 256 frames, where Cranelift took 0.5 ms. Offer Faust programs as an advanced option, and measure on the device.
