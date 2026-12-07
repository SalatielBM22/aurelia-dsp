# Modular core, smoothing, virtual bass, isolated unsafe

Date: 2026-12-07. Requested by the project owner.

## Goals

- Adding a DSP algorithm means writing one module and listing it, nothing else.
- Parameter changes do not click or zipper.
- Virtual bass for small loudspeakers.
- All `unsafe` in one small crate of this project.

Not goals: run-time loading of native modules, audio-rate modulation, a phase-vocoder bass.

## Approaches considered

| Question | Chosen | Rejected |
| :--- | :--- | :--- |
| Module system | `DspModule` trait + one `stages!` list that generates the enum and the dispatch | Hand-written enum arms (adding a stage touched about 15 places); a `Vec<Box<dyn _>>` (needs a heap in the `no_std` core) |
| Controls | Each module describes its scalar controls as data; one `set(stage, index, value)` | One typed command per module (the UI and the engine change with every module) |
| Smoothing | Core ramps described controls, 20 ms linear, exact landing; EQ interpolates coefficients | Smoothing inside every module; crossfading two copies of a filter |
| Owned buffers | Own crate `aurelia-owned`, checked with Miri in CI | `self_cell` (third party) |

## Evidence used

- Virtual bass: nonlinear devices keep transients but intermodulate; phase vocoders smear transients ([Hill & Hawksford 2010](https://scispace.com/papers/a-hybrid-virtual-bass-system-for-optimized-steady-state-and-3tsrrbgx2o), [Mu, Gan & Tan 2012](https://scispace.com/papers/a-psychoacoustic-bass-enhancement-system-with-improved-1sdw0atds8)). Separate bands reduce intermodulation, and consecutive even and odd harmonics are needed ([Lee, Lee & Park 2013](https://scispace.com/papers/virtual-bass-system-based-on-a-multiband-harmonic-generation-4e76yebmen)). Polynomials built from Chebyshev terms set each harmonic exactly ([Oo & Gan 2008](https://scispace.com/papers/harmonic-analysis-of-nonlinear-devices-for-virtual-bass-35ut4nal1e)); harmonics should keep the phase of the fundamental ([Moon, Park & Whang 2016](https://scispace.com/papers/phase-matched-harmonic-generation-and-variable-slope-1fg6zbspua)).
- Smoothing: linear interpolation of biquad coefficients stays stable but the response can swell between the two ends ([Kalinichenko 2006](https://scispace.com/papers/smooth-and-safe-parameter-interpolation-of-biquadratic-1jsvzan1fu)); a state-variable filter is the better structure for fast modulation ([Wishnick 2014](https://scispace.com/papers/time-varying-filters-for-musical-applications-14ixvg7nwx)). Fixed-length linear ramps that land on the target follow [NIH-plug](https://github.com/robbert-vdh/nih-plug/blob/master/src/params/smoothing.rs).

Read: abstracts and SciSpace's extracted summaries, not full texts. The Consensus search was unavailable.

## Design

`DspModule`: `process`, `reset`, `params`, `get`, `set`, `latency`. Built-in stages implement it; the convolver and the live node remain host slots. Switches become a `StageSet`, so `CoreParams` does not change when a module is added.

`aurelia-owned::Owned<T>`: a zeroed `f32` block plus a value borrowing it. The builder and every access are higher-ranked closures, so the borrow cannot escape; the value is stored in `MaybeUninit` so that its references carry no aliasing promises, and it is dropped before the block is freed.

Virtual bass: mono bass below the cutoff, split in two bands; each normalized by its peak envelope, shaped into harmonics 2 to 5 and scaled back, so the harmonic balance does not depend on level; harmonics high-passed at the cutoff; the original bass optionally reduced.
