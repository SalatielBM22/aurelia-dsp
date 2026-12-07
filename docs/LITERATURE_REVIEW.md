# Literature check of the DSP stages

Date: 2026-12-07. Type: scoping review, not systematic.

Method: one natural-language query per topic in SciSpace (parametric EQ near Nyquist, FDN absorption, true-peak estimation, antialiasing of waveshapers, dither with noise shaping, compressor design, headphone crossfeed, partitioned convolution, virtual bass). Evidence is titles and abstracts, plus extracted conclusions for five papers. **No full text was read.** One database; no deduplication or exclusion log.

Numbers marked "computed" are closed-form evaluations of the coefficients in this repository, not recordings.

## Summary

| Stage | Verdict | Finding | Suggested action |
| :--- | :--- | :--- | :--- |
| Parametric EQ | Follows RBJ; known limit | Response narrows near Nyquist (bilinear transform) | Offer matched design per band |
| FDN reverb | **Deviates** | One damping filter for all lines, so high frequencies decay at different rates per line | Make damping depend on line length |
| Limiter | Follows BS.1770-5 Annex 2 | 4× detection can under-read | Documented; 8× detection if the margin matters |
| Saturator | **Gap** | No antialiasing | First-order antiderivative antialiasing |
| Dither | Consistent | White TPDF with error feedback | None |
| Crossfeed | Matches libbs2b | Benefit is weakly evidenced | None |
| Convolver | Consistent | Fixed partition schedule | Optional: cost-optimal partition |
| Dynamics | **Gap** | No compressor | See the FluidEQ list |

## Per stage

**Parametric EQ.** A bilinear-transform equalizer cannot follow its analog prototype near Nyquist; [Orfanidis, 1997](https://scispace.com/papers/digital-parametric-equalizer-design-with-prescribed-nyquist-5eu4v6hio9) gives a second-order design that does, by prescribing the Nyquist gain. Computed for our +6 dB, Q 2 bell at 48 kHz, largest difference from the analog curve up to 20 kHz: 0.01 dB at 1 kHz centre, 0.28 dB at 5 kHz, 1.14 dB at 10 kHz, 1.66 dB at 12 kHz, 2.98 dB at 16 kHz.

**FDN reverb.** Each loop's attenuation should be set so that all loops decay at the same rate at every frequency ([Välimäki, Prawda and Schlecht](https://scispace.com/papers/two-stage-attenuation-filter-for-artificial-reverberation-3mnrccoof6)). Our broadband gain does this; the one-pole damping filter is identical in every line and does not. Computed at the defaults (1.8 s, 6.5 kHz), decay time across the eight lines: 1.80 s everywhere at 100 Hz, 0.67 to 1.10 s at 4 kHz, 0.32 to 0.65 s at 8 kHz.

Mode density: the delays total 0.32 s. The Schroeder criterion `M ≥ 0.15·T60·fs` ([J. O. Smith, *Physical Audio Signal Processing*](https://ccrma.stanford.edu/~jos/pasp/Mode_Density_Requirement.html)) then allows a decay time up to about 2.1 s. The API accepts 20 s. Coloration, typically metallic ringing, is the common complaint about such reverberators ([Dal Santo et al., 2024, preprint](https://scispace.com/papers/feedback-delay-network-optimization-43ln0gwwwv)); we did not listen for it.

**Limiter.** The peak of a band-limited signal can exceed the oversampled samples by an amount that depends on the oversampling rate ([Wunder and Boche, 2003](https://scispace.com/papers/peak-value-estimation-of-bandlimited-signals-from-their-4z16zbnl8a)). For 4× the worst case on a tone at fs/2 is 0.69 dB (computed). The measured values are in the README.

**Saturator.** [Bilbao, Esqueda and Parker, 2017](https://scispace.com/papers/antiderivative-antialiasing-for-memoryless-nonlinearities-goirk718ob) reduce the aliasing of memoryless nonlinearities with antiderivatives, allowing reduced oversampling rates. Measured aliasing is in the README.

**Dither.** [Lipshitz, Wannamaker and Vanderkooy](https://scispace.com/papers/dithered-noise-shapers-and-recursive-digital-filters-3osp0y7xj4) show that some dithers acceptable without feedback are not acceptable inside a noise shaper. Ours adds white TPDF dither (two independent uniform values per sample). This is consistent with the abstract; the permitted classes were not checked in the full text.

**Crossfeed.** The coefficients and difference equations match `libbs2b`'s `bs2b.c`. The principle is [Bauer, 1965](https://scispace.com/papers/improving-headphone-listening-comfort-eb2dtitge8). The search returned no controlled study showing that crossfeed reduces fatigue, so do not advertise that.

**Convolver.** Non-uniform partitioning with a time-domain head is the standard low-latency method ([Wefers, 2015](https://scispace.com/papers/partitioned-convolution-algorithms-for-real-time-7c5bd35662)). [Garcia, 2002](https://scispace.com/papers/optimal-filter-partition-for-efficient-convolution-with-ycekunem9x) computes the cost-optimal partition for a given delay; ours is a fixed schedule. The possible saving was not measured.

**For the next modules.** Compressor design choices: [Giannoulis, Massberg and Reiss, 2012](https://scispace.com/papers/digital-dynamic-range-compressor-design-a-tutorial-and-4kkirmhnyx). Virtual bass with nonlinear devices and its transient weakness: [Mu, Gan and Tan, 2012](https://scispace.com/papers/a-psychoacoustic-bass-enhancement-system-with-improved-1sdw0atds8), [Hill and Hawksford, 2010](https://scispace.com/papers/a-hybrid-virtual-bass-system-for-optimized-steady-state-and-3tsrrbgx2o).

## Not covered

Widener, GraphicEQ and WLS FIR design, spectral factorization (audited earlier against its own sources), Q31 arithmetic, and any listening test.
