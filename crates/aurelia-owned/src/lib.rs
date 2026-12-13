// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A block of `f32` together with the value that borrows it, as one movable object.
//!
//! The DSP engines (the reverb, the partitioned convolver) work in memory lent by the caller. That
//! keeps them `no_std` and allocation-free, but a lender and its borrower cannot be stored together
//! in safe Rust, so a host could not build a convolver on one thread and hand it to the audio
//! thread. [`Owned`] does exactly that and nothing else. **It is the only `unsafe` code of
//! AureliaDSP**; every other crate is `#![forbid(unsafe_code)]`.
//!
//! # Why it is sound
//!
//! - The builder is `for<'a> FnOnce(&'a mut [f32]) -> B::At<'a>`: it has to work for any lifetime,
//!   so it cannot store the borrow anywhere but in the value it returns. [`Owned::with`] and
//!   [`Owned::with_mut`] take closures of the same kind, so the borrow cannot escape later either.
//! - The block is held as a raw pointer and is never touched through it while the value lives.
//! - The value is held in [`MaybeUninit`], so the compiler assumes nothing about the references
//!   inside it. That matters in `drop`, which frees the block while `self` still exists.
//! - `drop` destroys the value before it frees the block.
//!
//! A panic in the builder leaks the block, which is harmless.
//!
//! ```
//! use aurelia_owned::{Borrower, Owned};
//! struct Slice;
//! impl Borrower for Slice {
//!     type At<'a> = &'a mut [f32];
//! }
//! let mut owned = Owned::<Slice>::new(4, |memory| memory);
//! owned.with_mut(|s| s[0] = 1.0);
//! assert_eq!(owned.with(|s| s[0]), 1.0);
//! ```
//!
//! The borrow does not escape the builder:
//!
//! ```compile_fail
//! # use aurelia_owned::{Borrower, Owned};
//! # struct Slice;
//! # impl Borrower for Slice { type At<'a> = &'a mut [f32]; }
//! let mut stash: Option<&mut [f32]> = None;
//! let owned = Owned::<Slice>::new(4, |memory| {
//!     stash = Some(memory);
//!     &mut []
//! });
//! ```
//!
//! nor an access:
//!
//! ```compile_fail
//! # use aurelia_owned::{Borrower, Owned};
//! # struct Slice;
//! # impl Borrower for Slice { type At<'a> = &'a mut [f32]; }
//! let mut owned = Owned::<Slice>::new(4, |memory| memory);
//! let mut stash: Option<&[f32]> = None;
//! owned.with_mut(|s| stash = Some(s));
//! ```

#![no_std]
#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

extern crate alloc;

use alloc::boxed::Box;
use alloc::vec;
use core::convert::Infallible;
use core::mem::MaybeUninit;

/// A family of borrowing types: `At<'a>` is the one that borrows for `'a`.
pub trait Borrower {
    type At<'a>;
}

/// A zeroed block of `f32` and the [`Borrower::At`] built on it.
pub struct Owned<B: Borrower> {
    /// Initialized from construction until `drop`.
    value: MaybeUninit<B::At<'static>>,
    /// From `Box::into_raw`; freed in `drop`.
    memory: *mut [f32],
}

impl<B: Borrower> Owned<B> {
    /// Allocates `len` zeroed samples and builds the value on them.
    pub fn new(len: usize, build: impl for<'a> FnOnce(&'a mut [f32]) -> B::At<'a>) -> Self {
        match Self::try_new(len, |memory| Ok::<_, Infallible>(build(memory))) {
            Ok(owned) => owned,
        }
    }

    /// [`Self::new`] with a builder that can fail; the block is freed on failure.
    pub fn try_new<E>(
        len: usize,
        build: impl for<'a> FnOnce(&'a mut [f32]) -> Result<B::At<'a>, E>,
    ) -> Result<Self, E> {
        let memory: *mut [f32] = Box::into_raw(vec![0.0f32; len].into_boxed_slice());
        // SAFETY: `memory` is a live, initialized allocation that nothing else refers to. The
        // `'static` is a stand-in for "as long as this block lives": `build` is higher-ranked, so
        // it cannot keep the reference except inside its result, and that result is destroyed
        // before the block is freed.
        let borrow: &'static mut [f32] = unsafe { &mut *memory };
        match build(borrow) {
            Ok(value) => Ok(Self {
                value: MaybeUninit::new(value),
                memory,
            }),
            Err(error) => {
                // SAFETY: `memory` came from `Box::into_raw` above, and the borrow of it ended
                // with `build`, which returned no value holding it.
                drop(unsafe { Box::from_raw(memory) });
                Err(error)
            }
        }
    }

    /// Reads the value.
    pub fn with<R>(&self, f: impl for<'a> FnOnce(&B::At<'a>) -> R) -> R {
        // SAFETY: `value` is initialized for as long as `self` is alive and not being dropped.
        f(unsafe { self.value.assume_init_ref() })
    }

    /// Uses the value.
    pub fn with_mut<R>(&mut self, f: impl for<'a> FnOnce(&mut B::At<'a>) -> R) -> R {
        // SAFETY: as in `with`; `&mut self` makes this the only access.
        f(unsafe { self.value.assume_init_mut() })
    }
}

impl<B: Borrower> Drop for Owned<B> {
    fn drop(&mut self) {
        // SAFETY: initialized in `try_new` and dropped nowhere else. It goes first because it
        // borrows the block.
        unsafe { self.value.assume_init_drop() };
        // SAFETY: from `Box::into_raw`, freed only here, and the one borrower is gone.
        drop(unsafe { Box::from_raw(self.memory) });
    }
}

// SAFETY: an `Owned` is the sole owner of its block, as a `Box<[f32]>` is, so moving it to another
// thread moves block and borrower together. It is as `Send` as the borrower.
unsafe impl<B: Borrower> Send for Owned<B> where B::At<'static>: Send {}
