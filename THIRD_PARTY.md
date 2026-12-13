# Third-Party Notices & Attribution (AureliaDSP)

AureliaDSP is licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**.
It incorporates algorithms, filter coefficients, and crate dependencies from the following open-source projects, all compatible with `AGPL-3.0-or-later`. Each source file also carries explicit `SPDX-FileCopyrightText` and `SPDX-License-Identifier` headers noting its provenance.

| Component / Origin | Author / Copyright | License | Used In |
| :--- | :--- | :--- | :--- |
| **rtconv-simd** (`https://github.com/SM-Acoustics/rtconv-simd`) | 2026 Salatiel Mangabeira Barbosa (SM Acoustics) | `MPL-2.0` | `aurelia-core/src/dsp/convolver.rs` (Direct + NUPC Hybrid engine, `DENORMAL_GUARD`, `NonUniformPlan`) |
| **timeless-fft** (`https://github.com/SalatielBM22/TimeLessFFT`) | 2026 SalatielBM22 | `Apache-2.0` | `aurelia-host/src/fft/timeless.rs` (`TimeLessFftBackend` for `rtconv-simd`), `aurelia-host/src/fir/parsers.rs` and `aurelia-host/src/fir/eq_fir.rs` (`f64` transforms of the FIR design) |
| **rtrb** (`https://github.com/mgeier/rtrb`) | Matthias Geier & contributors | `MIT OR Apache-2.0` | `aurelia-host/src/runtime/engine.rs` (wait-free SPSC rings between the control and audio threads) |
| **bogware/damp** (`https://github.com/bogware/damp`) & **bakuage / PhaseLimiter** | 2020 Shin Fukuse (bakuage); Bogware (`draxios`) | `AGPL-3.0-or-later` & `MIT` | `aurelia-core/src/dsp/limiter.rs` (ITU-R BS.1770 4× oversampled true-peak detection & lookahead ceiling limiting concepts) |
| **CamillaDSP** (`https://github.com/HEnquist/camilladsp`) | 2026 Henrik Enquist (with shaper coefficients from Lipshitz/Vanderkooy/Wannamaker 1991–1992, Sebastian Gesemann, Naoki Shibata) | `GPL-3.0-or-later OR MPL-2.0` | `aurelia-core/src/dsp/dither.rs` (TPDF dithering and psychoacoustic noise-shaping filter coefficients) |
| **Signalsmith DSP** (`https://github.com/Signalsmith-Audio/dsp`) | 2021 Geraint Luff / Signalsmith Audio Ltd. | `MIT` | `aurelia-core/src/dsp/limiter.rs` (peak-hold and box-filter lookahead gain smoothing), `aurelia-core/src/dsp/reverb.rs` (`Hadamard` & `Householder` orthogonal matrices), `aurelia-core/src/simd.rs` (`cheapEnergyCrossfade`) |
| **chowdsp_utils** (`https://github.com/Chowdhury-DSP/chowdsp_utils`) & Vadim Zavalishin (*The Art of VA Filter Design*) | Jatin Chowdhury / Chowdhury DSP; Vadim Zavalishin | `BSD-3-Clause` | `aurelia-core/src/dsp/eq.rs` (TPT / Zero-Delay-Feedback State Variable Filter topology) |
| **bs2b** (`https://bs2b.sourceforge.net/`) | 2005–2009 Boris Mikhaylov | `MIT` | `aurelia-core/src/dsp/crossfeed.rs` (Bauer stereophonic-to-binaural crossfeed filter design) |
| **Airwindows** (`https://github.com/airwindows/airwindows`) | Chris Johnson (Airwindows) | `MIT` | `aurelia-core/src/dsp/analog.rs` (asymmetric soft saturation & psychoacoustic bass shaping concepts) |
| **KFR** (`https://github.com/kfrlib/kfr`) | 2016–2026 Dan Casarin | `GPL-2.0-or-later` | `aurelia-host/src/fir/eq_fir.rs` (Kaiser Bessel $I_0$ foundation), `aurelia-core/src/dsp/eq.rs` (cascaded Butterworth SOS pole placement up to 12th order) |
| **sm-fir-compiler** (`SalatielBM22/sm-fir-compiler`) | 2026 Salatiel Mangabeira Barbosa (SM Acoustics) | `GPL-3.0-or-later` | `aurelia-host/src/fir/eq_fir.rs` (Type-I WLS Householder QR solver, Arbitrary Phase policy, spectral factorization reference) |
| **libebur128** (`https://github.com/jiixyj/libebur128`) | 2011 Jan Kokemüller | `MIT` | `aurelia-core/src/dsp/loudness.rs` (analog parameters of the BS.1770 K-weighting filters, for rates other than 48 kHz) |
| **RBJ Audio EQ Cookbook** | Robert Bristow-Johnson | Public Domain | `aurelia-core/src/dsp/eq.rs` (complete RBJ biquad cookbook: LP/HP/BP/Notch/Allpass/Peak/LowShelf/HighShelf/TiltShelf) |
| **faust-rs** (`https://github.com/grame-cncm/faust-rs`) | GRAME-CNCM & contributors | `LGPL-2.1-or-later` | `aurelia-host/src/runtime/faust_node.rs` (real-time live Faust compiler/VM via `Cranelift` JIT and `Interp` bytecode backends) |
| **fearless_simd** (`https://github.com/linebender/fearless_simd`) | Linebender contributors | `Apache-2.0 OR MIT` | `aurelia-core/src/simd.rs` (safe portable SIMD dispatch) |

## License Notice Requirements

- **MIT / BSD-3-Clause / Apache-2.0**: Copyright notices and license attributions are preserved in this file and in each derived module's SPDX header.
- **MPL-2.0** (`rtconv-simd`, `CamillaDSP`): Source code of the MPL-2.0 components remains publicly available under `MPL-2.0` at their respective upstream repositories; combined works are distributed under `AGPL-3.0-or-later`.
- **LGPL-2.1-or-later** (`faust-rs`): Linked as a Cargo crate dependency with full source code and attribution preserved; compatible with `AGPL-3.0-or-later`.
- **GPL-2.0-or-later / GPL-3.0 / AGPL-3.0** (`KFR`, `CamillaDSP`, `bogware/damp`, `AureliaDSP`): Complete corresponding source code is distributed under `AGPL-3.0-or-later`.
