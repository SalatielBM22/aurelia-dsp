# Contributing to AureliaDSP (`aurelia-dsp`)

Thank you for considering contributing to **AureliaDSP**! Before opening a Pull Request, please review the legal and engineering requirements below so your contribution can be merged smoothly.

## 1. Contributor License Agreement (CLA)

All external Pull Requests require accepting the [AureliaDSP Contributor License Agreement (`CLA.md`)](./CLA.md): check this box of the Pull Request template in your PR description,

```text
- [x] I have read CLA.md and I accept it for this contribution.
```

The `CLA` check (`.github/workflows/cla.yml`, read-only) fails until the box is checked, and runs again when you edit the description. The maintainer and bots are exempt.

## 2. License Hygiene

AureliaDSP is licensed under **`AGPL-3.0-or-later`** (`Copyright 2026 Salatiel Mangabeira Barbosa (SM Acoustics)`).

- **Compatible sources only:** do not copy, translate or adapt code whose license is incompatible with `AGPL-3.0-or-later`. Third-party work under a compatible license keeps its own `SPDX-FileCopyrightText` line and gets a row in [`THIRD_PARTY.md`](./THIRD_PARTY.md). Implementing algorithms from published papers and standards is welcome.
- **No third-party trademarks** in code, documentation or commit messages, and no secrets, local paths, host names or private repository names (CI runs `scripts/check_hygiene.py`).
- **Mandatory file headers:** every `.rs` and `.py` file begins with

```rust
// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later
```

  (`#` instead of `//` in Python). Do not remove or overwrite existing headers. Contributors are credited through Git history and release notes. CI enforces this with `scripts/check_headers.py`.

## 3. Core Engineering Invariants

See [`docs/ARCHITECTURE_AND_LIMITATIONS.md`](docs/ARCHITECTURE_AND_LIMITATIONS.md) for the reasons behind each one.

1. **`aurelia-core` is `#![no_std]` without `alloc`**, depends only on `fearless_simd`, `rtconv-simd` and `libm`, and builds for `aarch64-unknown-none` and `thumbv7em-none-eabihf`.
2. **`#![forbid(unsafe_code)]`** in `aurelia-core`, `aurelia-host` and `aurelia-cli`. The only permitted `unsafe` code in the repository lives in `aurelia-owned` (checked under Miri), `crates/aurelia-jni/src/ffi/` (guarded by `#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]`, `// SAFETY:` comments and `catch_unwind`), and the counting allocators of the real-time tests (`aurelia-host/tests/realtime.rs`, `aurelia-jni/tests/jitter_and_rt.rs`).
3. **The audio thread never allocates, locks or blocks**: `AureliaCore::process_*`, `Engine::process` and every `DspModule::process`. `tests/realtime.rs` counts heap calls; `scripts/check_asm.py` audits the hot loops for allocator calls, panic edges and stack size.
4. **Errors are values:** fallible functions of the core and the engine return `Result<_, AureliaError>` (`try_*`); the few that panic instead say so under `# Panics`.
5. **Modularity:** no `.rs` file under `src/` over 550 lines, and none anywhere over 600 (CI checks it). New stages follow [`docs/ADDING_A_MODULE.md`](docs/ADDING_A_MODULE.md).
6. **Measured claims only:** a number in the docs comes from a test or a benchmark in the repository.

## 4. Verification Checklist Before Submitting a PR

```bash
cargo fmt --all -- --check
python3 scripts/check_headers.py
python3 scripts/check_hygiene.py
cargo clippy -p aurelia-core --no-default-features -- -D warnings
cargo clippy -p aurelia-host --no-default-features --all-targets -- -D warnings
cargo clippy -p aurelia-jni --all-targets -- -D warnings
cargo clippy -p aurelia-jni --features faust --all-targets -- -D warnings
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace
cargo test -p aurelia-jni && cargo test -p aurelia-jni --features faust
cargo test --release -p aurelia-jni -- --nocapture
cargo test --release -p aurelia-host --test realtime -- --nocapture
cargo run --release -p aurelia-cli
python3 scripts/verify_oracle_mpmath.py          # needs `pip install mpmath`
```

For changes to a DSP stage or to the kernel, also run the hot-loop assembly audit (see the `asm-audit` job in `.github/workflows/ci.yml`) and, for numerical changes, include the oracle's output in the PR description. On a phone, cap the build with `CARGO_BUILD_JOBS=2` in the same command.
