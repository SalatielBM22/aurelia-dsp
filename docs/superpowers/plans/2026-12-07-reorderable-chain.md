# Reorderable Chain and rtfft Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Let the host reorder the effect chain while audio runs, and replace `zldsp-fft` with `rtfft`.

**Architecture:** The order is data (`ChainOrder` in `CoreParams`); `AureliaCore` walks it and fades around a change. `aurelia-host` adapts `rtfft::RtFftPlan` to `rtconv_simd::FftBackend`.

**Tech Stack:** Rust 2024, `rtfft` rev `412266855e31e02f724f39b107c66bcc6f6c3b4c` (features `f32`, `std`), `rtconv-simd` unchanged.

**Spec:** `docs/superpowers/specs/2026-12-07-reorderable-chain-design.md`

## Global Constraints

- `aurelia-core`: `#![no_std]`, `#![forbid(unsafe_code)]`, no `alloc`, no heap or lock while processing.
- Limiter and dither stay last. One instance per stage.
- Default order: saturator, EQ, convolver, live, crossfeed, widener, reverb.
- Fade: 5 ms out, 5 ms in.
- `Backend::auto_tuned()` is called at setup only, never while processing.
- SPDX header on every new `.rs` file; no third-party product trademarks.

## Review Focus

- Dragging a switched-off module: the audio must not dip.
- A second order change during a fade: the latest order wins, without a click.
- Blocks shorter than the fade (down to 1 frame): same output as large blocks.
- `reset()` during a fade: the requested order applies at once afterwards.
- An invalid order word reaching the audio thread: fall back to the default order.

### Task 1: rtfft replaces zldsp-fft

**Files:** `Cargo.toml`, `crates/aurelia-host/{Cargo.toml,src/fft_backend.rs,src/lib.rs,src/parsers.rs,tests/compliance.rs,tests/realtime.rs,examples/block_sizing.rs}`, `crates/aurelia-cli/src/main.rs`, `README.md`, `THIRD_PARTY.md`.

**Interfaces:** Produces `pub struct RtFftBackend` with `new()` (auto-tuned) and `with_backend(rtfft::Backend)`, implementing `rtconv_simd::FftBackend` including the staged methods. `ZldspFftBackend` and `prewarm_all` disappear.

- [ ] Save a `block_sizing` binary built on `zldsp-fft` for the before/after measurement.
- [ ] Add test `staged_matches_monolithic_through_the_adapter`: for every size, `forward_step` over all steps and `inverse_step` agree with `rfft_forward`/`rfft_inverse` within 1e-5 relative; run it and see it fail to compile.
- [ ] Implement the adapter and port `design_minimum_phase_fir` (rtfft's inverse is already `1/N`).
- [ ] `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings` pass; `cargo tree -p aurelia-host` lists no `zldsp-fft`.
- [ ] Commit.

### Task 2: `ChainOrder` and the engine

**Files:** create `crates/aurelia-core/src/chain.rs`, `crates/aurelia-core/tests/chain.rs`; modify `crates/aurelia-core/src/lib.rs`.

**Interfaces:** Produces `Stage` (`Saturator, Eq, Convolver, Live, Crossfeed, Widener, Reverb`, `Stage::ALL`), `ChainOrder::{new([Stage; 7]) -> Option, stages(), moved(from, to), to_bits() -> u64, from_bits(u64) -> Option}`, `Default`, and `CoreParams::order`.

- [ ] Save the full-chain output of the current engine to a file (temporary example).
- [ ] Write tests: default order; all 5040 permutations round-trip and duplicates are rejected; `moved`; engine equals the stages applied by hand for several orders; no click on a mid-stream change; block-size independence with a change; dragging a switched-off module changes nothing; second change during a fade; `reset()` during a fade. Run: fails to compile.
- [ ] Implement.
- [ ] Tests pass and the saved output is reproduced bit for bit.
- [ ] Commit.

### Task 3: Publishing, docs, measurement

**Files:** `crates/aurelia-host/src/swap.rs`, `tests/realtime.rs`, callers of `CoreParams { .. }`, `README.md`.

- [ ] Test `order_survives_publishing` and `invalid_order_word_falls_back_to_default`; fail, implement, pass.
- [ ] Real-time test reorders while counting heap calls: 0.
- [ ] Measure before/after with both `block_sizing` binaries; update README.
- [ ] Commit, push, open a PR with base `main`, wait for CI.
