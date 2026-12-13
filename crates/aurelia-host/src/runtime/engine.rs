// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The audio thread's [`Engine`] and the control thread's [`Controller`].
//!
//! Changes travel one way and replaced objects travel back to be freed, both on wait-free
//! single-producer single-consumer rings (`rtrb`): the audio side only pops and pushes, with
//! atomic loads and stores, no lock and no heap (`tests/realtime.rs` counts the heap calls).
//!
//! Teardown: stop the audio thread (the Oboe stream) before dropping the [`Controller`]. While it
//! runs, the way back always has room (see [`Controller::send`]); once the controller is gone,
//! whatever the engine retires is freed on the audio thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use rtrb::{Consumer, Producer, RingBuffer};

use aurelia_core::{
    AureliaCore, AureliaError, Compressor3, CoreParams, DEFAULT_HEAD_LEN, DitherProfile, HostSlots,
    HybridNupcConvolver, LiveDspNode, ParametricEqBank, Replacement, SpareConvolvers, Stage, StereoDither,
    build_nupc_plan, core_workspace_len,
};
use aurelia_owned::{Borrower, Owned};
use rtconv_simd::ConvError;
use rtconv_simd::fft::{Backend as SimdBackend, FftSize};

use crate::TimeLessFftBackend;

/// Changes that can wait for the audio thread.
const QUEUE: usize = 256;
/// Block the convolver is partitioned for; longer and shorter blocks work too.
const CONVOLVER_BLOCK: usize = 256;

struct Pair<'a> {
    left: HybridNupcConvolver<'a, TimeLessFftBackend>,
    right: HybridNupcConvolver<'a, TimeLessFftBackend>,
    /// The same responses again, for the convolver to be moved in the chain without dropping out.
    spare_left: HybridNupcConvolver<'a, TimeLessFftBackend>,
    spare_right: HybridNupcConvolver<'a, TimeLessFftBackend>,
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

/// The node with the bound of its type tied to the borrow, as [`HostSlots`] takes it.
fn shorten<'a>(node: Option<&'a mut (dyn LiveDspNode + '_)>) -> Option<&'a mut dyn LiveDspNode> {
    node.map(|node| node as &mut dyn LiveDspNode)
}

/// The convolvers of a response that play as the spare: its second pair, or with `first` its first.
fn spare_pair<'a>(pair: &'a mut Pair<'_>, first: bool) -> SpareConvolvers<'a> {
    if first {
        (&mut pair.left, &mut pair.right)
    } else {
        (&mut pair.spare_left, &mut pair.spare_right)
    }
}

/// Where the loudest tap of either response sits: what a linear-phase filter delays by.
fn main_delay(left: &[f32], right: &[f32]) -> usize {
    let peak = |ir: &[f32]| {
        ir.iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map_or((0, 0.0), |(i, v)| (i, v.abs()))
    };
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
        // Each convolver gets its own plans, for the transform sizes its partitions use; the
        // sizing asks them which sizes they support.
        let plans = |ir: &[f32]| -> Result<[TimeLessFftBackend; 2], ConvError> {
            if let Some(index) = ir.iter().position(|c| !c.is_finite()) {
                return Err(ConvError::NonFiniteCoefficient { index });
            }
            let mut sizes = Vec::new();
            if ir.len() > DEFAULT_HEAD_LEN {
                let plan = build_nupc_plan(ir.len(), DEFAULT_HEAD_LEN, CONVOLVER_BLOCK)?;
                sizes.extend(
                    plan.stages()
                        .iter()
                        .filter_map(|stage| FftSize::from_len(stage.fft_size).ok()),
                );
            }
            Ok([
                TimeLessFftBackend::for_sizes(&sizes),
                TimeLessFftBackend::for_sizes(&sizes),
            ])
        };
        let ([fft_left, spare_fft_left], [fft_right, spare_fft_right]) = (plans(left)?, plans(right)?);
        let size = |ir: &[f32], fft| {
            HybridNupcConvolver::memory_requirements(ir.len(), DEFAULT_HEAD_LEN, CONVOLVER_BLOCK, fft)
                .map(|req| req.total_f32)
        };
        let (a, b) = (size(left, &fft_left)?, size(right, &fft_right)?);
        let simd = SimdBackend::detect_or_baseline();
        Owned::try_new(2 * (a + b + CONVOLVER_BLOCK), |memory| {
            let (wa, rest) = memory.split_at_mut(a);
            let (wb, rest) = rest.split_at_mut(b);
            let (spare_a, rest) = rest.split_at_mut(a);
            let (spare_b, rest) = rest.split_at_mut(b);
            let (scratch_l, scratch_r) = rest.split_at_mut(CONVOLVER_BLOCK);
            let build = |ir, workspace, fft| {
                HybridNupcConvolver::prepare(ir, DEFAULT_HEAD_LEN, CONVOLVER_BLOCK, workspace, simd, fft)
            };
            Ok(Pair {
                left: build(left, wa, fft_left)?,
                right: build(right, wb, fft_right)?,
                spare_left: build(left, spare_a, spare_fft_left)?,
                spare_right: build(right, spare_b, spare_fft_right)?,
                scratch_l,
                scratch_r,
            })
        })
        .map(|pairs| Self {
            pairs,
            warm_up: main_delay(left, right),
        })
    }
}

/// One change for the audio thread, applied before its next block. Values are checked by the stage
/// that receives them, as by its setter: out of range is clamped, non-finite is ignored.
#[non_exhaustive]
pub enum Command {
    /// Switches, post gain and stage order.
    Params(CoreParams),
    /// A bank designed with [`ParametricEqBank::configure_bands`] at the engine's sample rate.
    Eq(Box<ParametricEqBank>),
    /// A control of a stage's module: `index` into [`Stage::params`].
    Param {
        stage: Stage,
        index: usize,
        value: f32,
    },
    Leveler {
        target_lufs: f32,
        max_boost_db: f32,
    },
    /// Starts the loudness measurement over (a new track).
    ResetLoudness,
    /// Ceiling, release and lookahead can all be dragged without emptying the delay line: the
    /// limiter's delay is fixed by the sample rate, and the lookahead only sets how fast the gain
    /// comes down.
    Limiter {
        ceiling_db: f32,
        release_ms: f32,
        lookahead_ms: f32,
    },
    Dither {
        bits: u32,
        profile: DitherProfile,
    },
    /// Replaces (or removes) the convolver's response, crossfading from the old one to the new.
    ImpulseResponse(Option<Box<StereoIr>>),
    /// Replaces (or removes) the live node, the same way.
    LiveNode(Option<Box<dyn LiveDspNode + Send>>),
    /// A control of the live node, such as a Faust slider, by name. Sending it allocates the name.
    LiveParam {
        name: Box<str>,
        value: f64,
    },
    /// A control of the live node by its index, see [`LiveDspNode::set_control_by_index`]: for
    /// sliders being dragged, it allocates nowhere.
    LiveParamByIndex {
        index: usize,
        value: f64,
    },
}

/// What the engine is done with. Held only to be freed by the control thread.
#[allow(dead_code)]
enum Retired {
    Eq(Box<ParametricEqBank>),
    Ir(Box<StereoIr>),
    Live(Box<dyn LiveDspNode + Send>),
    Name(Box<str>),
}

/// Readings of the last block. New readings may be added: build one with `Meters::default()`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Meters {
    pub limiter_gain_reduction_db: f32,
    /// Low, middle and high band, without makeup.
    pub compressor_gain_db: [f32; 3],
    pub leveler_gain_db: f32,
    /// Loudness of the input, ahead of the leveler; minus infinity for silence.
    pub momentary_lufs: f32,
    pub short_term_lufs: f32,
    pub integrated_lufs: f32,
    /// Peak of the left and right output over the last block, in dBFS after the limiter and the
    /// dither; minus infinity for silence.
    pub peak_db: [f32; 2],
}

type SharedMeters = [AtomicU32; 10];

impl Meters {
    fn to_array(self) -> [f32; 10] {
        let [a, b, c] = self.compressor_gain_db;
        let [peak_left, peak_right] = self.peak_db;
        [
            self.limiter_gain_reduction_db,
            a,
            b,
            c,
            self.leveler_gain_db,
            self.momentary_lufs,
            self.short_term_lufs,
            self.integrated_lufs,
            peak_left,
            peak_right,
        ]
    }

    fn from_array(
        [
            gr,
            a,
            b,
            c,
            leveler,
            momentary,
            short_term,
            integrated,
            peak_left,
            peak_right,
        ]: [f32; 10],
    ) -> Self {
        Self {
            limiter_gain_reduction_db: gr,
            compressor_gain_db: [a, b, c],
            leveler_gain_db: leveler,
            momentary_lufs: momentary,
            short_term_lufs: short_term,
            integrated_lufs: integrated,
            peak_db: [peak_left, peak_right],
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
    commands: Consumer<Command>,
    retired: Producer<Retired>,
    meters: Arc<SharedMeters>,
    latency: Arc<AtomicU32>,
    /// For the compressor's frequency domain.
    spectral_fft: TimeLessFftBackend,
}

/// The control side of an [`Engine`]. Keep it on one thread; nothing here waits for the audio.
pub struct Controller {
    fs: f64,
    latency: Arc<AtomicU32>,
    commands: Producer<Command>,
    retired: Consumer<Retired>,
    meters: Arc<SharedMeters>,
}

impl Controller {
    pub fn sample_rate(&self) -> f64 {
        self.fs
    }

    /// Samples from input to output as of the last block, for a player to keep picture and sound
    /// together. It moves only with the compressor in the frequency domain, see
    /// [`AureliaCore::latency_samples`]: read it again after changing that.
    pub fn latency_samples(&self) -> usize {
        self.latency.load(Ordering::Relaxed) as usize
    }

    /// Queues a change for the next block.
    ///
    /// # Errors
    /// The command comes back with the reason: [`AureliaError::QueueFull`] when the queue (256) is
    /// full, which means the audio thread is not running (keep the last value and send it again);
    /// [`AureliaError::EngineDisconnected`] when the engine is gone; for a [`Command::Param`],
    /// [`AureliaError::UnknownStageParam`] or [`AureliaError::NonFiniteParam`] when the stage has
    /// no such control or the value is NaN or infinite.
    pub fn try_send(&mut self, command: Command) -> Result<(), (AureliaError, Command)> {
        if let Command::Param { stage, index, value } = command {
            if index >= stage.params().len() {
                return Err((AureliaError::UnknownStageParam { stage, index }, command));
            }
            if !value.is_finite() {
                return Err((AureliaError::NonFiniteParam { stage, index }, command));
            }
        }
        // Emptying the way back first guarantees the engine room to return what this replaces.
        self.collect();
        if self.commands.is_abandoned() {
            return Err((AureliaError::EngineDisconnected, command));
        }
        self.commands
            .push(command)
            .map_err(|rtrb::PushError::Full(command)| (AureliaError::QueueFull, command))
    }

    /// [`Self::try_send`] without the reason.
    pub fn send(&mut self, command: Command) -> Result<(), Command> {
        self.try_send(command).map_err(|(_, command)| command)
    }

    /// Frees what the engine has handed back. [`Self::send`] does it too.
    pub fn collect(&mut self) {
        while self.retired.pop().is_ok() {}
    }

    pub fn meters(&self) -> Meters {
        Meters::from_array(std::array::from_fn(|i| {
            f32::from_bits(self.meters[i].load(Ordering::Relaxed))
        }))
    }
}

impl Engine {
    /// [`Self::try_new`] for a rate known to be usable.
    ///
    /// # Panics
    /// If `fs` is outside `8_000.0..=384_000.0` (NaN and infinity included).
    #[allow(clippy::new_ret_no_self)]
    pub fn new(fs: f64) -> (Self, Controller) {
        Self::try_new(fs).expect("sample rate outside 8 to 384 kHz")
    }

    /// All stages off but the limiter, as [`CoreParams::default`]. Allocates: call it off the
    /// audio thread.
    ///
    /// # Errors
    /// [`AureliaError::InvalidSampleRate`] if `fs` is outside `8_000.0..=384_000.0`.
    pub fn try_new(fs: f64) -> Result<(Self, Controller), AureliaError> {
        // Checked before sizing anything by it.
        if !(8_000.0..=384_000.0).contains(&fs) {
            return Err(AureliaError::InvalidSampleRate { fs });
        }
        let core = Owned::try_new(core_workspace_len(fs), |workspace| {
            AureliaCore::try_prepare(fs, workspace)
        })?;
        let (commands, command_rx) = RingBuffer::new(QUEUE);
        // Room for one return per queued change, plus what the engine holds.
        let (retired, retired_rx) = RingBuffer::new(QUEUE + 8);
        let meters: Arc<SharedMeters> = Arc::default();
        let latency: Arc<AtomicU32> = Arc::default();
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
            latency: Arc::clone(&latency),
            spectral_fft: TimeLessFftBackend::for_sizes(Compressor3::spectral_fft_size(fs).as_slice()),
        };
        engine.publish(&[], &[]);
        Ok((
            engine,
            Controller {
                fs,
                latency,
                commands,
                retired: retired_rx,
                meters,
            },
        ))
    }

    /// Processes one block of any length in place. No locks, no heap.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        for _ in 0..QUEUE {
            let Ok(command) = self.commands.pop() else { break };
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
        self.publish(&left[..n], &right[..n]);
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
                if value.is_finite()
                    && let Some(node) = self.newest_live()
                {
                    node.set_control(&name, value);
                }
                self.retire(Retired::Name(name));
            }
            Command::LiveParamByIndex { index, value } => {
                if value.is_finite()
                    && let Some(node) = self.newest_live()
                {
                    node.set_control_by_index(index, value);
                }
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
                Command::Leveler {
                    target_lufs,
                    max_boost_db,
                } => {
                    core.leveler.set_params(target_lufs, max_boost_db);
                }
                Command::ResetLoudness => core.leveler.reset_meter(),
                Command::Limiter {
                    ceiling_db,
                    release_ms,
                    lookahead_ms,
                } => {
                    core.limiter.configure(fs, ceiling_db, release_ms, lookahead_ms);
                }
                Command::Dither { bits, profile } => core.dither = StereoDither::new(bits, profile),
                Command::Eq(_)
                | Command::ImpulseResponse(_)
                | Command::LiveNode(_)
                | Command::LiveParam { .. }
                | Command::LiveParamByIndex { .. } => {
                    unreachable!("handled above")
                }
            }),
        }
    }

    /// The live node sent last, even if it is not playing yet: what its controls are meant for.
    fn newest_live(&mut self) -> Option<&mut (dyn LiveDspNode + Send + 'static)> {
        match &mut self.next_live {
            Some(next) => next.as_deref_mut(),
            None => self.live.as_deref_mut(),
        }
    }

    fn retire(&mut self, item: Retired) {
        // Cannot be full while the controller lives (see `Controller::send`); after it is gone the
        // item is freed here, which the teardown contract above allows.
        let _ = self.retired.push(item);
    }

    fn run(&mut self, left: &mut [f32], right: &mut [f32]) {
        let (ir, old_ir, old_ir_spare) = (&mut self.ir, &mut self.old_ir, self.old_ir_spare);
        let live = self.live.as_deref_mut();
        // The outgoing node's instance that was playing.
        let spare_live: Option<&mut dyn LiveDspNode> = match &mut self.old_live {
            Some(old) => {
                if self.old_live_spare && old.twin().is_some() {
                    old.twin()
                } else {
                    Some(&mut **old)
                }
            }
            None => None,
        };
        // A first response has nothing to be crossfaded from, not even its own spare.
        let incoming_ir = self.core.with(|core| core.replacing() == Some(Stage::Convolver));
        let spectral = &self.spectral_fft;
        self.core.with_mut(|core| {
            type Slots<'a, 'w> = HostSlots<'a, 'w, TimeLessFftBackend, dyn LiveDspNode + Send>;
            match (ir, old_ir) {
                (Some(ir), None) => ir.pairs.with_mut(|p| {
                    let spare: SpareConvolvers = (&mut p.spare_left, &mut p.spare_right);
                    let slots = Slots {
                        convolver: Some((&mut p.left, &mut p.right, &mut *p.scratch_l, &mut *p.scratch_r)),
                        spare_convolver: (!incoming_ir).then_some(spare),
                        live,
                        spare_live: shorten(spare_live),
                        spectral_fft: spectral,
                    };
                    core.process_with_spares(left, right, slots);
                }),
                (Some(ir), Some(old)) => ir.pairs.with_mut(|p| {
                    old.pairs.with_mut(|o| {
                        let slots = Slots {
                            convolver: Some((&mut p.left, &mut p.right, &mut *p.scratch_l, &mut *p.scratch_r)),
                            spare_convolver: Some(spare_pair(o, !old_ir_spare)),
                            live,
                            spare_live: shorten(spare_live),
                            spectral_fft: spectral,
                        };
                        core.process_with_spares(left, right, slots);
                    });
                }),
                (None, Some(old)) => old.pairs.with_mut(|o| {
                    let slots = Slots {
                        spare_convolver: Some(spare_pair(o, !old_ir_spare)),
                        live,
                        spare_live: shorten(spare_live),
                        ..Slots::with_fft(spectral)
                    };
                    core.process_with_spares(left, right, slots);
                }),
                (None, None) => core.process_with_spares(
                    left,
                    right,
                    Slots {
                        live,
                        spare_live: shorten(spare_live),
                        ..Slots::with_fft(spectral)
                    },
                ),
            }
        });
    }

    /// `left` and `right`: the block just processed, for the peak meters.
    fn publish(&self, left: &[f32], right: &[f32]) {
        let peak = |x: &[f32]| 20.0 * x.iter().fold(0.0f32, |m, v| m.max(v.abs())).log10();
        let meters = self.core.with(|core| Meters {
            limiter_gain_reduction_db: core.limiter.gain_reduction_db(),
            compressor_gain_db: std::array::from_fn(|i| core.compressor.gain_db(i)),
            leveler_gain_db: core.leveler.gain_db(),
            momentary_lufs: core.leveler.meter().momentary_lufs(),
            short_term_lufs: core.leveler.meter().short_term_lufs(),
            integrated_lufs: core.leveler.meter().integrated_lufs(),
            peak_db: [peak(left), peak(right)],
        });
        let latency = self.core.with(|core| core.latency_samples());
        self.latency.store(latency as u32, Ordering::Relaxed);
        for (slot, value) in self.meters.iter().zip(meters.to_array()) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
    }
}
