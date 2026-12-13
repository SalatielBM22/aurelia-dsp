# Adding a DSP module

A stage of the chain is a type that implements `DspModule`, a field of the core and one line in the registry. Switching, ordering, fades, smoothing, the engine command, the UI description and the conformance tests follow from that line. The compiler then asks for one more thing, in `runtime/rack.rs`: how the kernel reaches the module and, to move it without dropping out, its second instance.

## 1. Write the module

`crates/aurelia-core/src/dsp/balance.rs` (the DSP of a stage lives under `dsp/`, what runs the stages under `runtime/`):

```rust
use crate::module::{DspModule, Param};

/// -1 keeps only the left channel, 1 only the right.
#[derive(Default)]
pub struct Balance {
    balance: f32,
}

impl Balance {
    pub const PARAMS: &'static [Param] = &[Param::new("balance", "", -1.0, 1.0, 0.0)];
}

impl DspModule for Balance {
    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let (gain_l, gain_r) = (1.0 - self.balance.max(0.0), 1.0 + self.balance.min(0.0));
        left.iter_mut().for_each(|x| *x *= gain_l);
        right.iter_mut().for_each(|x| *x *= gain_r);
    }

    fn reset(&mut self) {}

    fn params(&self) -> &'static [Param] {
        Self::PARAMS
    }

    fn get(&self, _index: usize) -> f32 {
        self.balance
    }

    fn set(&mut self, _index: usize, value: f32) {
        self.balance = value;
    }
}
```

## 2. Register it

- `dsp/mod.rs`: `pub mod balance;`.
- `lib.rs`: `balance` in the `pub use dsp::{...}` list of modules, `pub use balance::Balance;`, a field `pub balance: Balance` in `AureliaCore` and `balance: Balance::default()` in `try_prepare`.
- `runtime/stages.rs`: add `Balance` to the `use` list and a line `Balance(balance: Balance),` to `stages!`, at its place in the default order. At most 16 stages.

## 3. Check it

`cargo test -p aurelia-core --features std`. `tests/modules.rs` takes every registered module and checks the contract below. `tests/chain.rs` writes the stage list out on purpose and will ask for the new one.

Add a test that measures what the module does, a row to `aurelia-host/examples/block_sizing.rs` to know what it costs, and an `aurelia_hotloop_balance` function to `aurelia-host/examples/asm_hotloops.rs` so that CI audits its loops (`scripts/check_asm.py`: no allocation, no panic in a loop, a bounded stack frame). A `ChainState` saves and restores the new controls by name without any change.

## The contract

- `process` runs on the audio thread: no heap, no locks, no blocking. Any block length, and the output must not depend on it. A module that works every N samples counts samples itself.
- Silence into a fresh or reset module gives silence.
- `reset` forgets the signal, not the controls.
- `set` gets a finite value already clamped to the `Param` range. For a `smooth` control it is called every 16 samples while a change is under way, so it must be cheap and must not clear filter state.
- `get` returns what `set` was last given, and `Param::default` on a fresh module.
- Use `Param::stepped` for choices and for values that should not be ramped. A choice that changes what the module does a lot must be crossfaded by the module itself, as the compressor does between its two domains.
- `latency` is a whole number of samples fixed by the sample rate, whatever the controls: the core spends it even when the module is off, in a delay line `AureliaCore::try_prepare` sizes from it (add it to `core_workspace_len` in `lib.rs`).
- A setting that changes the delay (as the compressor's domain does) is not taken up in `set`: report it through `pending` (its delay on top of `latency`) and take it up in `adopt`, which the kernel calls when it can crossfade from a copy of the module as it was. `AureliaCore::latency_samples` then adds it while the stage is on.
- Memory the size of which depends on the sample rate is lent to the core by the caller, as the reverb's is.
- No `unsafe`: the core forbids it. The only unsafe code of the project is in `aurelia-owned`.
