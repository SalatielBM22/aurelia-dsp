// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Run under Miri in CI (`cargo +nightly miri test -p aurelia-owned`), which also reports leaks,
//! use after free and aliasing violations that a normal run cannot see.

#![forbid(unsafe_code)]

use std::cell::Cell;
use std::rc::Rc;

use aurelia_owned::{Borrower, Owned};

struct Halves<'a> {
    low: &'a mut [f32],
    high: &'a mut [f32],
}

struct Split;
impl Borrower for Split {
    type At<'a> = Halves<'a>;
}

fn split(len: usize) -> Owned<Split> {
    Owned::new(len, |memory| {
        let (low, high) = memory.split_at_mut(len / 2);
        Halves { low, high }
    })
}

#[test]
fn the_memory_starts_zeroed_and_keeps_what_is_written() {
    let mut owned = split(8);
    owned.with(|h| assert!(h.low.iter().chain(h.high.iter()).all(|&v| v == 0.0)));
    owned.with_mut(|h| {
        h.low[3] = 1.5;
        h.high[0] = -2.0;
    });
    assert_eq!(
        owned.with(|h| (h.low[3], h.high[0], h.low.len(), h.high.len())),
        (1.5, -2.0, 4, 4)
    );
}

#[test]
fn it_survives_being_moved_and_sent_to_another_thread() {
    let mut boxed = vec![split(64)];
    boxed[0].with_mut(|h| h.high[31] = 7.0);
    let moved = boxed.pop().unwrap();
    let seen = std::thread::spawn(move || {
        let mut owned = moved;
        owned.with_mut(|h| {
            h.high[31] += 1.0;
            h.high[31]
        })
    })
    .join()
    .unwrap();
    assert_eq!(seen, 8.0);
}

#[test]
fn an_empty_block_is_allowed() {
    split(0).with_mut(|h| assert!(h.low.is_empty() && h.high.is_empty()));
}

#[test]
fn a_failed_build_returns_the_error() {
    let result = Owned::<Split>::try_new(1024, |_| Err("no"));
    assert_eq!(result.err(), Some("no"));
}

/// Touches its memory while being dropped, so freeing the block first would be seen by Miri.
struct Last<'a> {
    memory: &'a mut [f32],
    drops: Rc<Cell<u32>>,
}

impl Drop for Last<'_> {
    fn drop(&mut self) {
        self.memory.fill(1.0);
        assert_eq!(self.memory.iter().sum::<f32>(), self.memory.len() as f32);
        self.drops.set(self.drops.get() + 1);
    }
}

struct Ends;
impl Borrower for Ends {
    type At<'a> = Last<'a>;
}

#[test]
fn the_value_is_dropped_once_and_before_the_memory() {
    let drops = Rc::new(Cell::new(0));
    let count = drops.clone();
    let owned = Owned::<Ends>::new(16, move |memory| Last { memory, drops: count });
    // Dropping through a by-value argument is the case aliasing rules are strictest about.
    fn consume(owned: Owned<Ends>) {
        drop(owned);
    }
    consume(owned);
    assert_eq!(drops.get(), 1);
}
