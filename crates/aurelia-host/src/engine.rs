// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The audio thread's [`Engine`] and the control thread's [`Controller`].
//!
//! Changes travel one way and replaced objects travel back to be freed, both on bounded `std`
//! channels. The audio side only ever calls `try_recv` and `try_send`, which neither block nor
//! allocate (`tests/realtime.rs` counts the heap calls).

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};

use aurelia_core::{
    AureliaCore, CoreParams, DEFAULT_HEAD_LEN, DitherProfile, HybridNupcConvolver, LiveDspNode,
    ParametricEqBank, Replacement, Stage, StereoDither, core_workspace_len,
};
use aurelia_owned::{Borrower, Owned};
use rtconv_simd::ConvError;
use rtconv_simd::fft::Backend as SimdBackend;

use crate::RtFftBackend;

/// Changes that can wait for the audio thread.
const QUEUE: usize = 256;
/// Block the convolver is partitioned for; longer and shorter blocks work too.
const CONVOLVER_BLOCK: usize = 256;

struct Pair<'a> {
    left: HybridNupcConvolver<'a, RtFftBackend>,
    right: HybridNupcConvolver<'a, RtFftBackend>,
    /// The same responses again, for the convolver to be moved in the chain without dropping out.
    spare_left: HybridNupcConvolver<'a, RtFftBackend>,
    spare_right: HybridNupcConvolver<'a, RtFftBackend>,
    scratch_l: &'a mut [f32],
    scratch_r: &'a mut [f32],
}

/// The convolver pair and the core each live in memory they own ([`Owned`]).
struct Convolvers;
impl Borrower for Convolvers {
    type At<'a> = Pair<'a>;
}

struct Core;
impl Borrower for Core {
    type At<'a> = AureliaCore<'a>;
}

/// Where the loudest tap of either response sits: what a linear-phase filter delays by.
fn main_delay(left: &[f32], right: &[f32]) -> usize {
    let peak = |ir: &[f32]| ir.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map_or((0, 0.0), |(i, v)| (i, v.abs()));
    let (a, b) = (peak(left), peak(right));
    if a.1 >= b.1 { a.0 } else { b.0 }
}

/// A stereo impulse response, transformed and ready to play, with its own memory. Build it on any
/// thread but the audio one (it allocates and runs FFTs) and send it to the engine. It holds two
/// convolvers per channel, one of them in use only while the order of the chain changes.
pub struct StereoIr {
    pairs: Owned<Convolvers>,
    warm_up: usize,
}

impl StereoIr {
    /// Fails on an empty or non-finite response.
    pub fn new(left: &[f32], right: &[f32]) -> Result<Self, ConvError> {
        let fft = RtFftBackend::new();
        let size = |ir: &[f32]| {
            if let Some(index) = ir.iter().position(|c| !c.is_finite()) {
                return Err(ConvError::NonFiniteCoefficient { index });
            }
            HybridNupcConvolver::memory_requirements(ir.len(), DEFAULT_HEAD_LEN, CONVOLVER_BLOCK, &fft)
                .map(|req| req.total_f32)
        };
        let (a, b) = (size(left)?, size(right)?);
        let simd = SimdBackend::detect_or_baseline();
        Owned::try_new(2 * (a + b + CONVOLVER_BLOCK), |memory| {
            let (wa, rest) = memory.split_at_mut(a);
            let (wb, rest) = rest.split_at_mut(b);
            let (spare_a, rest) = rest.split_at_mut(a);
            let (spare_b, rest) = rest.split_at_mut(b);
            let (scratch_l, scratch_r) = rest.split_at_mut(CONVOLVER_BLOCK);
            let build = |ir, workspace| {
                HybridNupcConvolver::prepare(ir, DEFAULT_HEAD_LEN, CONVOLVER_BLOCK, workspace, simd, fft)
            };
            Ok(Pair {
                left: build(left, wa)?,
                right: build(right, wb)?,
                spare_left: build(left, spare_a)?,
                spare_right: build(right, spare_b)?,
                scratch_l,
                scratch_r,
            })
        })
        .map(|pairs| Self { pairs, warm_up: main_delay(left, right) })
    }
}

/// One change for the audio thread, applied before its next block. Values are checked by the stage
/// that receives them, as by its setter: out of range is clamped, non-finite is ignored.
pub enum Command {
    /// Switches, post gain and stage order.
    Params(CoreParams),
    /// A bank designed with [`ParametricEqBank::configure_bands`] at the engine's sample rate.
    Eq(Box<ParametricEqBank>),
    /// A control of a stage's module: `index` into [`Stage::params`].
    Param { stage: Stage, index: usize, value: f32 },
    Leveler { target_lufs: f32, max_boost_db: f32 },
    /// Starts the loudness measurement over (a new track).
    ResetLoudness,
    /// Ceiling and release can be dragged; a new lookahead empties the limiter's delay line.
    Limiter { ceiling_db: f32, release_ms: f32, lookahead_ms: f32 },
    Dither { bits: u32, profile: DitherProfile },
    /// Replaces (or removes) the convolver's response, crossfading from the old one to the new.
    ImpulseResponse(Option<Box<StereoIr>>),
    /// Replaces (or removes) the live node, the same way.
    LiveNode(Option<Box<dyn LiveDspNode + Send>>),
    /// A control of the live node, such as a Faust slider.
    LiveParam { name: Box<str>, value: f64 },
}

/// What the engine is done with. Held only to be freed by the control thread.
#[allow(dead_code)]
enum Retired {
    Eq(Box<ParametricEqBank>),
    Ir(Box<StereoIr>),
    Live(Box<dyn LiveDspNode + Send>),
    Name(Box<str>),
}

/// Readings of the last block.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Meters {
    pub limiter_gain_reduction_db: f32,
    /// Low, middle and high band, without makeup.
    pub compressor_gain_db: [f32; 3],
    pub leveler_gain_db: f32,
    /// Loudness of the input, ahead of the leveler; minus infinity for silence.
    pub momentary_lufs: f32,
    pub short_term_lufs: f32,
    pub integrated_lufs: f32,
}

type SharedMeters = [AtomicU32; 8];

impl Meters {
    fn to_array(self) -> [f32; 8] {
        let [a, b, c] = self.compressor_gain_db;
        [
            self.limiter_gain_reduction_db,
            a,
            b,
            c,
            self.leveler_gain_db,
            self.momentary_lufs,
            self.short_term_lufs,
            self.integrated_lufs,
        ]
    }

    fn from_array([gr, a, b, c, leveler, momentary, short_term, integrated]: [f32; 8]) -> Self {
        Self {
            limiter_gain_reduction_db: gr,
            compressor_gain_db: [a, b, c],
            leveler_gain_db: leveler,
            momentary_lufs: momentary,
            short_term_lufs: short_term,
            integrated_lufs: integrated,
        }
    }
}

/// The whole processor, owning all its memory. Move it to the audio thread and call
/// [`Self::process`] there.
pub struct Engine {
    core: Owned<Core>,
    fs: f64,
    ir: Option<Box<StereoIr>>,
    live: Option<Box<dyn LiveDspNode + Send>>,
    /// The processors being crossfaded out, until the chain is done with them.
    old_ir: Option<Box<StereoIr>>,
    old_ir_spare: bool,
    old_live: Option<Box<dyn LiveDspNode + Send>>,
    old_live_spare: bool,
    /// Replacements waiting for the chain to be free.
    next_ir: Option<Option<Box<StereoIr>>>,
    next_live: Option<Option<Box<dyn LiveDspNode + Send>>>,
    commands: Receiver<Command>,
    retired: SyncSender<Retired>,
    meters: Arc<SharedMeters>,
}

/// The control side of an [`Engine`]. Keep it on one thread; nothing here waits for the audio.
pub struct Controller {
    fs: f64,
    latency: usize,
    commands: SyncSender<Command>,
    retired: Receiver<Retired>,
    meters: Arc<SharedMeters>,
}

impl Controller {
    pub fn sample_rate(&self) -> f64 {
        self.fs
    }

    /// Samples from input to output, for a player to keep picture and sound together. Fixed for
    /// the sample rate, see [`AureliaCore::latency_samples`].
    pub fn latency_samples(&self) -> usize {
        self.latency
    }

    /// Queues a change. Gives it back if the queue is full (the audio thread is not running; try
    /// again later) or the engine is gone.
    pub fn send(&mut self, command: Command) -> Result<(), Command> {
        // Emptying the way back first guarantees the engine room to return what this replaces.
        self.collect();
        self.commands.try_send(command).map_err(|e| match e {
            TrySendError::Full(command) | TrySendError::Disconnected(command) => command,
        })
    }

    /// Frees what the engine has handed back. [`Self::send`] does it too.
    pub fn collect(&mut self) {
        while self.retired.try_recv().is_ok() {}
    }

    pub fn meters(&self) -> Meters {
        Meters::from_array(std::array::from_fn(|i| f32::from_bits(self.meters[i].load(Ordering::Relaxed))))
    }
}

impl Engine {
    /// All stages off but the limiter, as [`CoreParams::default`]. Allocates: call it off the
    /// audio thread.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(fs: f64) -> (Self, Controller) {
        let core = Owned::new(core_workspace_len(fs), |workspace| {
            AureliaCore::prepare(fs, workspace).expect("sized by core_workspace_len")
        });
        let (commands, command_rx) = sync_channel(QUEUE);
        // Room for one return per queued change, plus what the engine holds.
        let (retired, retired_rx) = sync_channel(QUEUE + 4);
        let meters: Arc<SharedMeters> = Arc::default();
        let engine = Self {
            core,
            fs,
            ir: None,
            live: None,
            old_ir: None,
            old_ir_spare: false,
            old_live: None,
            old_live_spare: false,
            next_ir: None,
            next_live: None,
            commands: command_rx,
            retired,
            meters: Arc::clone(&meters),
        };
        engine.publish();
        let latency = engine.core.with(|core| core.latency_samples());
        (engine, Controller { fs, latency, commands, retired: retired_rx, meters })
    }

    /// Processes one block of any length in place. No locks, no heap.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        for _ in 0..QUEUE {
            let Ok(command) = self.commands.try_recv() else { break };
            self.apply(command);
        }
        let n = left.len().min(right.len());
        let mut done = 0;
        while done < n {
            // A replacement starts, and its outgoing processor is let go, on an exact sample.
            let len = self.exchange().map_or(n - done, |wait| wait.clamp(1, n - done));
            self.run(&mut left[done..done + len], &mut right[done..done + len]);
            done += len;
        }
        self.publish();
    }

    /// Lets go of what has been crossfaded out and starts the replacements waiting. Returns how
    /// many samples to run, at most, before calling again.
    fn exchange(&mut self) -> Option<usize> {
        if self.core.with(|core| core.replacing().is_none()) {
            if let Some(old) = self.old_ir.take() {
                self.retire(Retired::Ir(old));
            }
            if let Some(old) = self.old_live.take() {
                self.retire(Retired::Live(old));
            }
        }
        if let Some(next) = self.next_ir.take() {
            let spare = self.core.with(|core| core.uses_spare(Stage::Convolver));
            let warm_up = next.as_ref().map_or(0, |ir| ir.warm_up);
            match self.core.with_mut(|core| core.replace(Stage::Convolver, warm_up)) {
                Replacement::After(wait) => {
                    self.next_ir = Some(next);
                    return Some(wait);
                }
                Replacement::Now => {
                    if let Some(old) = std::mem::replace(&mut self.ir, next) {
                        self.retire(Retired::Ir(old));
                    }
                }
                Replacement::Crossfade => {
                    (self.old_ir, self.old_ir_spare) = (std::mem::replace(&mut self.ir, next), spare);
                }
            }
        }
        if let Some(next) = self.next_live.take() {
            let spare = self.core.with(|core| core.uses_spare(Stage::Live));
            match self.core.with_mut(|core| core.replace(Stage::Live, 0)) {
                Replacement::After(wait) => {
                    self.next_live = Some(next);
                    return Some(wait);
                }
                Replacement::Now => {
                    if let Some(old) = std::mem::replace(&mut self.live, next) {
                        self.retire(Retired::Live(old));
                    }
                }
                Replacement::Crossfade => {
                    (self.old_live, self.old_live_spare) = (std::mem::replace(&mut self.live, next), spare);
                }
            }
        }
        self.core.with(|core| core.replacing().and(core.change_remaining()))
    }

    fn apply(&mut self, command: Command) {
        let fs = self.fs;
        match command {
            Command::ImpulseResponse(next) => {
                if let Some(Some(superseded)) = self.next_ir.replace(next) {
                    self.retire(Retired::Ir(superseded));
                }
            }
            Command::LiveNode(next) => {
                if let Some(Some(superseded)) = self.next_live.replace(next) {
                    self.retire(Retired::Live(superseded));
                }
            }
            Command::LiveParam { name, value } => {
                // Meant for the node that was sent last, even if it is not playing yet.
                let node = match &mut self.next_live {
                    Some(next) => next,
                    None => &mut self.live,
                };
                if value.is_finite()
                    && let Some(node) = node
                {
                    node.set_control(&name, value);
                }
                self.retire(Retired::Name(name));
            }
            Command::Eq(bank) => {
                self.core.with_mut(|core| core.set_eq(&bank));
                self.retire(Retired::Eq(bank));
            }
            other => self.core.with_mut(|core| match other {
                Command::Params(mut params) => {
                    if !params.post_gain_lin.is_finite() {
                        params.post_gain_lin = core.params.post_gain_lin;
                    }
                    core.params = params;
                }
                Command::Param { stage, index, value } => {
                    core.set_param(stage, index, value);
                }
                Command::Leveler { target_lufs, max_boost_db } => {
                    core.leveler.set_params(target_lufs, max_boost_db);
                }
                Command::ResetLoudness => core.leveler.reset_meter(),
                Command::Limiter { ceiling_db, release_ms, lookahead_ms } => {
                    core.limiter.configure(fs, ceiling_db, release_ms, lookahead_ms);
                }
                Command::Dither { bits, profile } => core.dither = StereoDither::new(bits, profile),
                Command::Eq(_)
                | Command::ImpulseResponse(_)
                | Command::LiveNode(_)
                | Command::LiveParam { .. } => unreachable!("handled above"),
            }),
        }
    }

    fn retire(&self, item: Retired) {
        // Cannot be full (see `Controller::send`); it fails only once the controller is gone, and
        // then freeing here does no harm.
        let _ = self.retired.try_send(item);
    }

    fn run(&mut self, left: &mut [f32], right: &mut [f32]) {
        let (ir, old_ir, old_ir_spare) = (&mut self.ir, &mut self.old_ir, self.old_ir_spare);
        let live = self.live.as_deref_mut();
        // The outgoing node's instance that was playing.
        let spare_live: Option<&mut dyn LiveDspNode> = match &mut self.old_live {
            Some(old) => {
                if self.old_live_spare && old.twin().is_some() { old.twin() } else { Some(&mut **old) }
            }
            None => None,
        };
        // A first response has nothing to be crossfaded from, not even its own spare.
        let incoming_ir = self.core.with(|core| core.replacing() == Some(Stage::Convolver));
        self.core.with_mut(|core| {
            type Fft = RtFftBackend;
            match (ir, old_ir) {
                (Some(ir), None) => ir.pairs.with_mut(|p| {
                    let convolver = (&mut p.left, &mut p.right, &mut *p.scratch_l, &mut *p.scratch_r);
                    let spare = (!incoming_ir).then_some((&mut p.spare_left, &mut p.spare_right));
                    core.process_with_spares(left, right, Some(convolver), spare, live, spare_live);
                }),
                (Some(ir), Some(old)) => ir.pairs.with_mut(|p| {
                    old.pairs.with_mut(|o| {
                        let convolver = (&mut p.left, &mut p.right, &mut *p.scratch_l, &mut *p.scratch_r);
                        let spare = if old_ir_spare {
                            (&mut o.spare_left, &mut o.spare_right)
                        } else {
                            (&mut o.left, &mut o.right)
                        };
                        core.process_with_spares(left, right, Some(convolver), Some(spare), live, spare_live);
                    });
                }),
                (None, Some(old)) => old.pairs.with_mut(|o| {
                    let spare = if old_ir_spare {
                        (&mut o.spare_left, &mut o.spare_right)
                    } else {
                        (&mut o.left, &mut o.right)
                    };
                    core.process_with_spares::<Fft, _>(left, right, None, Some(spare), live, spare_live);
                }),
                (None, None) => core.process_with_spares::<Fft, _>(left, right, None, None, live, spare_live),
            }
        });
    }

    fn publish(&self) {
        let meters = self.core.with(|core| Meters {
            limiter_gain_reduction_db: core.limiter.gain_reduction_db(),
            compressor_gain_db: std::array::from_fn(|i| core.compressor.gain_db(i)),
            leveler_gain_db: core.leveler.gain_db(),
            momentary_lufs: core.leveler.meter().momentary_lufs(),
            short_term_lufs: core.leveler.meter().short_term_lufs(),
            integrated_lufs: core.leveler.meter().integrated_lufs(),
        });
        for (slot, value) in self.meters.iter().zip(meters.to_array()) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
    }
}
