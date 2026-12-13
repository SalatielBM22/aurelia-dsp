## Summary

<!-- What this pull request changes and why. Link the issue it closes, if any. -->

## Legal and licensing

- [ ] I have read [`CLA.md`](../CLA.md) and will sign it in a comment when the CLA check asks.
- [ ] The contribution is licensed `AGPL-3.0-or-later`. Nothing is copied, translated or adapted from code under an incompatible license; third-party work under a compatible license keeps its `SPDX-FileCopyrightText` line and has a row in [`THIRD_PARTY.md`](../THIRD_PARTY.md).
- [ ] Every new or edited `.rs` and `.py` file keeps its SPDX header (`python3 scripts/check_headers.py`).
- [ ] No secrets, local paths, host names, private repository names or third-party trademarks (`python3 scripts/check_hygiene.py`).

## Engineering

- [ ] `aurelia-core` stays `#![no_std]` without `alloc` and depends only on `fearless_simd`, `rtconv-simd` and `libm`; every crate but `aurelia-owned` keeps `#![forbid(unsafe_code)]`.
- [ ] The audio thread never allocates, locks or blocks (`tests/realtime.rs`, `scripts/check_asm.py`).
- [ ] No source file over 550 lines, none at all over 600.
- [ ] Numbers in the documentation come from a test or a benchmark in the repository.

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` and `cargo clippy -p aurelia-host --no-default-features --all-targets -- -D warnings`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
- [ ] `cargo test --workspace` and `cargo test --release -p aurelia-host --test realtime`
- [ ] For a DSP stage or the kernel: the assembly audit; for a numerical change: `python3 scripts/verify_oracle_mpmath.py`, with its output below.
