# FluidEQ: algorithms worth recreating in Rust

Source: [StartSWest/FluidEQ](https://github.com/StartSWest/FluidEQ) at `08caebd`, read 2026-12-07. Descriptions come from its headers and source comments; nothing was built, run or listened to.

**License:** `GPL-3.0-or-later` (SPDX headers in `native/dsp-core`). It can be combined with this `AGPL-3.0-or-later` project. Code ported line by line must keep their copyright notice; a rewrite from the cited standard or paper does not carry it.

The DSP began in TypeScript and now lives in C++ (`native/dsp-core`); the TypeScript left is mostly interface.

## Recommended, in order

| # | Algorithm | FluidEQ files | What it does | Why here | Build from | Size |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Loudness meter, live leveling, headroom guard | `loudness*.cpp`, `live_normalizer.cpp`, `post_filter_normalizer.cpp` | BS.1770 K-weighting and gating, gain that follows the song, true-peak boundary | We have no loudness meter at all; phones switch between sources of very different level | ITU-R BS.1770, EBU Tech 3341/3342 | M |
| 2 | Three-band upward and downward compressor | `compander.cpp` | Splits at 150 Hz and 4 kHz by first-order low-pass and difference, so the bands sum to the input exactly; 10 ms RMS; attack and release in dB; never lifts below −75 dBFS | The engine has no dynamics; this is a night mode | Giannoulis, Massberg and Reiss, 2012 | S |
| 3 | Virtual bass | `bass_forge.cpp`, `harmonics.cpp` | Harmonics of notes a small speaker cannot play (missing fundamental), at a level that does not follow input level | Phone speakers and small Bluetooth boxes | Mu, Gan and Tan, 2012; Hill and Hawksford, 2010 | M |
| 4 | Analog-matched biquads | `biquad_matched.cpp` | Bell, shelf and pass filters that follow the analog shape up to Nyquist | Our RBJ bell (+6 dB, Q 2, 48 kHz) differs from the analog curve by up to 3 dB when centred at 16 kHz | Vicanek, "Matched Second Order Digital Filters", 2016 (not peer reviewed); Orfanidis, 1997 | S |
| 5 | Dynamic EQ band | `dynamics.cpp` | Applies a band's cut or boost only when that band's energy is over a threshold | Reuses the existing EQ | The same compressor literature | S |
| 6 | Limiter peak hold by monotonic deque, soft knee | `limiter.cpp` | Maximum over the lookahead in amortised constant time | Our limiter rescans up to 257 samples per sample | Standard sliding-window maximum | S |
| 7 | Plate reverb | `reverb.cpp` | Four input diffusers and a modulated figure-eight tank | A denser alternative to the 8-line FDN | Dattorro, "Effect Design, Part 1", JAES 1997 | M |
| 8 | Mono-compatible widener | `dimension.cpp` | Makes side signal from the mid through all-pass networks; a mono sum cancels it | Widens mono material, which M/S gain cannot | Schroeder all-pass | S |

Size: S is about a day with tests, M a few days (estimates).

Done on 2026-12-07, written from the cited standards and papers rather than ported: 1 (`loudness.rs`; the headroom guard is the existing limiter), 2 (`compressor.rs`), 3 (`vbass.rs`), 4 (`matched.rs`, bells and shelves, per band, RBJ still default) and 6 (`limiter.rs`; hard knee as before). Next: 5, the dynamic EQ band.

## Also there, not recommended now

- De-esser (`deesser*.cpp`): four-criterion detector for finished mixes. Niche.
- Noise, hum and click removal, voice model: for a microphone path, which this project does not have.
- Footsteps, game dialogue, karaoke, player, crossfade, resampler: application features. A resampler will be needed only if the audio layer meets a rate mismatch.

## A lesson from their code

`dimension.cpp` documents that an all-pass network started empty clicks as its delayed taps fill. This engine showed the same effect while fixing stage switching; ramping the chain input as well as the output is what removed it here.
