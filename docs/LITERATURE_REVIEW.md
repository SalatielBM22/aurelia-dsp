# Literature check of the DSP stages

Date: 2026-12-07. Type: scoping review, not systematic.

Method: one natural-language query per topic in SciSpace (parametric EQ near Nyquist, FDN absorption, true-peak estimation, antialiasing of waveshapers, dither with noise shaping, compressor design, headphone crossfeed, partitioned convolution, virtual bass). Evidence is titles and abstracts, plus extracted conclusions for five papers. **No full text was read.** One database; no deduplication or exclusion log.

Numbers marked "computed" are closed-form evaluations of the coefficients in this repository, not recordings.

## Summary

| Stage | Verdict | Finding | Done since |
| :--- | :--- | :--- | :--- |
| Parametric EQ | Follows RBJ; known limit | Response narrows near Nyquist (bilinear transform) | Matched bells and shelves as a per-band choice |
| FDN reverb | Deviated | One damping filter for all lines | Per-line damping proportional to length |
| Limiter | Follows BS.1770-5 Annex 2 | 4× detection can under-read | Documented; 8× detection if the margin matters |
| Saturator | Gap | No antialiasing | 4× oversampling |
| Dither | Consistent | White TPDF with error feedback | |
| Crossfeed | Matches libbs2b | Benefit is weakly evidenced | |
| Convolver | Consistent | Fixed partition schedule | Optional: cost-optimal partition |
| Dynamics | Gap | No compressor | Three-band compressor, loudness meter and leveler |

The "per stage" notes below describe the state **before** these changes; measured values of the present code are in the README.

## Per stage

**Parametric EQ.** A bilinear-transform equalizer cannot follow its analog prototype near Nyquist; [Orfanidis, 1997](https://scispace.com/papers/digital-parametric-equalizer-design-with-prescribed-nyquist-5eu4v6hio9) gives a second-order design that does, by prescribing the Nyquist gain. Computed for our +6 dB, Q 2 bell at 48 kHz, largest difference from the analog curve up to 20 kHz: 0.01 dB at 1 kHz centre, 0.28 dB at 5 kHz, 1.14 dB at 10 kHz, 1.66 dB at 12 kHz, 2.98 dB at 16 kHz.

**FDN reverb.** Each loop's attenuation should be set so that all loops decay at the same rate at every frequency ([Välimäki, Prawda and Schlecht](https://scispace.com/papers/two-stage-attenuation-filter-for-artificial-reverberation-3mnrccoof6)). Our broadband gain does this; the one-pole damping filter is identical in every line and does not. Computed at the defaults (1.8 s, 6.5 kHz), decay time across the eight lines: 1.80 s everywhere at 100 Hz, 0.67 to 1.10 s at 4 kHz, 0.32 to 0.65 s at 8 kHz.

**Correction and fix (2026-12-07).** Those are per-line figures; the mixing matrix averages them. Measured on the output, the 8 kHz tail at the defaults decayed at one rate (0.50 s early and late). A two-slope tail appeared only with strong damping (1 kHz): late/early 1.95 and 1.61. Each line now has a first-order shelf matched at DC, the damping frequency and Nyquist; the computed spread at the defaults is ×1.04 or less, and the measured late/early ratios are 1.13, 0.92 and 0.98.

Mode density: the delays total 0.32 s. The Schroeder criterion `M ≥ 0.15·T60·fs` ([J. O. Smith, *Physical Audio Signal Processing*](https://ccrma.stanford.edu/~jos/pasp/Mode_Density_Requirement.html)) then allows a decay time up to about 2.1 s. The API accepts 20 s. Coloration, typically metallic ringing, is the common complaint about such reverberators ([Dal Santo et al., 2024, preprint](https://scispace.com/papers/feedback-delay-network-optimization-43ln0gwwwv)); we did not listen for it.

**Limiter.** The peak of a band-limited signal can exceed the oversampled samples by an amount that depends on the oversampling rate ([Wunder and Boche, 2003](https://scispace.com/papers/peak-value-estimation-of-bandlimited-signals-from-their-4z16zbnl8a)). For 4× the worst case on a tone at fs/2 is 0.69 dB (computed). The measured values are in the README.

**Saturator.** [Bilbao, Esqueda and Parker, 2017](https://scispace.com/papers/antiderivative-antialiasing-for-memoryless-nonlinearities-goirk718ob) reduce the aliasing of memoryless nonlinearities with antiderivatives, allowing reduced oversampling rates. First order alone at 1× was rejected: its linear part is a two-sample average, −12 dB at 20 kHz. Simulated with 4×, it would lower aliasing at 6 dB drive from −64 to −90 dBFS, cost 0.5 dB at 20 kHz and need a logarithm and an exponential per oversampled sample; the present code uses 4× oversampling alone.

**Dither.** [Lipshitz, Wannamaker and Vanderkooy](https://scispace.com/papers/dithered-noise-shapers-and-recursive-digital-filters-3osp0y7xj4) show that some dithers acceptable without feedback are not acceptable inside a noise shaper. Ours adds white TPDF dither (two independent uniform values per sample). This is consistent with the abstract; the permitted classes were not checked in the full text.

**Crossfeed.** The coefficients and difference equations match `libbs2b`'s `bs2b.c`. The principle is [Bauer, 1965](https://scispace.com/papers/improving-headphone-listening-comfort-eb2dtitge8). The search returned no controlled study showing that crossfeed reduces fatigue, so do not advertise that.

**Convolver.** Non-uniform partitioning with a time-domain head is the standard low-latency method ([Wefers, 2015](https://scispace.com/papers/partitioned-convolution-algorithms-for-real-time-7c5bd35662)). [Garcia, 2002](https://scispace.com/papers/optimal-filter-partition-for-efficient-convolution-with-ycekunem9x) computes the cost-optimal partition for a given delay; ours is a fixed schedule. The possible saving was not measured.

**Compressor.** Design choices follow [Giannoulis, Massberg and Reiss, 2012](https://scispace.com/papers/digital-dynamic-range-compressor-design-a-tutorial-and-4kkirmhnyx).

## Virtual bass and parameter changes (second search, 2026-12-07)

Abstracts and SciSpace's extracted summaries; no full text. The Consensus search was unavailable.

**Virtual bass.** Two families generate the harmonics: nonlinear devices, which keep transients but intermodulate, and phase vocoders, which smear transients ([Hill and Hawksford, 2010](https://scispace.com/papers/a-hybrid-virtual-bass-system-for-optimized-steady-state-and-3tsrrbgx2o), [Mu, Gan and Tan, 2012](https://scispace.com/papers/a-psychoacoustic-bass-enhancement-system-with-improved-1sdw0atds8)). Working band by band reduces intermodulation, and consecutive even and odd harmonics are wanted ([Lee, Lee and Park, 2013](https://scispace.com/papers/virtual-bass-system-based-on-a-multiband-harmonic-generation-4e76yebmen)). A polynomial built from Chebyshev terms sets each harmonic exactly ([Oo and Gan, 2008](https://scispace.com/papers/harmonic-analysis-of-nonlinear-devices-for-virtual-bass-35ut4nal1e)), and the harmonics should keep the phase of the fundamental ([Moon, Park and Whang, 2016](https://scispace.com/papers/phase-matched-harmonic-generation-and-variable-slope-1fg6zbspua)).

Chosen: a nonlinear device (no latency). Measured here, intermodulation against harmonics for eight note pairs, averaged: half-wave rectifier +7 dB; Chebyshev on one band +4.5 dB; on two bands (fourth-order split) +2 dB; on three bands (eighth-order split) about −6 dB. The present values per pair are in the README.

**Parameter changes.** Linear interpolation of biquad coefficients keeps the filter stable, but the response can swell between the two ends ([Kalinichenko, 2006](https://scispace.com/papers/smooth-and-safe-parameter-interpolation-of-biquadratic-1jsvzan1fu)). A state-variable filter is the better structure for fast modulation ([Wishnick, 2014](https://scispace.com/papers/time-varying-filters-for-musical-applications-14ixvg7nwx)). State rewriting removes transients at a higher cost ([Välimäki and Laakso, 1998](https://scispace.com/papers/suppression-of-transients-in-variable-recursive-digital-cwnasv5kxr)).

Chosen: straight lines over 20 ms. Found by measurement: a band that is removed must travel to a wire that keeps its poles (`b = a`) and be dropped only after it has rung out; travelling to `b = 1, a = 0`, or dropping it after 20 ms, clicks.

## Not covered

Widener, GraphicEQ and WLS FIR design, spectral factorization (audited earlier against its own sources), Q31 arithmetic, and any listening test.
