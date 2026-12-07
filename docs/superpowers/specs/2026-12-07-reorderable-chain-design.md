# Reorderable effect chain

Approved 2026-12-07.

## Intent

A UI shows the DSP modules as a vertical strip, top = input, bottom = output, and the user drags a
module up or down to change the processing order, as on a channel of a digital console.

## Goals

- Any order of the movable stages: saturator, EQ, convolver, live node, crossfeed, widener, reverb.
- The order reaches the audio thread without locks or allocation.
- Changing it while audio runs does not click.
- The default order sounds exactly like the engine before this change.

## Not goals

- More than one instance of a stage.
- Moving the limiter or the dither: they stay last, so nothing can exceed the ceiling or follow
  the dither.
- The UI itself.

## Approaches

1. **Permutation of a fixed set (chosen).** One state per stage, as today; only the call order is
   data. No new memory.
2. Slots with several instances. Needs an instance pool and per-instance parameters.
3. A list of boxed trait objects. Needs allocation, which `aurelia-core` forbids.

## Design

- `aurelia-core`: `Stage` and `ChainOrder` (a validated permutation) with `moved(from, to)` for
  drag and drop, and a 4-bits-per-slot encoding with room for 16 stages. `CoreParams::order`.
- A new order is applied as a 5 ms fade to silence, the switch, and a 5 ms fade back, ahead of the
  limiter. Before the first processed block it applies at once.
- `aurelia-host`: `AtomicCoreParams` publishes the order in a second `AtomicU64`. A block may see
  a new order with the previous switches; the next block is consistent.
