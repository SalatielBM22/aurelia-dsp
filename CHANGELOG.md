# Changelog

All notable changes to AureliaDSP are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `LICENSE` (GNU AGPL v3.0 text), this changelog and a pull request template.
- `docs/FFI_CONTRACT.md`: status codes, meters, handle lifetime, jitter buffer, IR files and Faust policy for the JNI layer.
- `scripts/check_hygiene.py`: CI refuses secrets, local paths and host names, internal agent documents, private repository names, third-party trademarks and Rust files over the size budget (550 lines under `src/`, 600 anywhere).

### Changed
- `timeless-fft` pinned to `c469b48` (formal audit fixes).
- The assembly audit counts only real cycles of the control-flow graph as loops.
- `aurelia-host` builds and tests without the `faust` feature, and CI checks it.
- `dsp/eq.rs`, `runtime/engine.rs` and `fir/eq_fir.rs` split into submodules; public paths are unchanged.

### Removed
- Internal planning documents; the literature they cited is under References in `docs/ARCHITECTURE_AND_LIMITATIONS.md`.

## [0.1.0] - 2026-12-13

State of `main` after pull requests #1 to #10.

### Added
- `aurelia-core` (`#![no_std]`, no `alloc`, `#![forbid(unsafe_code)]`): a reorderable chain of nine stages (saturator, EQ, convolver, live node, virtual bass, crossfeed, widener, FDN reverb, three-band compressor in the time or frequency domain) between a BS.1770-5 leveler and a true-peak lookahead limiter with TPDF dither; a real-time kernel that crossfades moves, switches and replacements without holes or clicks; latency that follows the compressor's domain.
- `aurelia-host`: `Engine`/`Controller` over wait-free queues, `AureliaError`, `ChainState` presets, FIR design (linear, minimum and arbitrary phase, WLS), spectral factorization, AutoEq GraphicEQ, Faust live programs, and the `timeless-fft` backend of the convolver.
- `aurelia-owned`, the only `unsafe` code, checked under Miri.
- CI: formatting, SPDX headers, docs, bare-metal ARM64 and Cortex-M builds, clippy and tests on x86-64 and ARM64, a hot-loop assembly audit and a 186-bit `mpmath` oracle.
