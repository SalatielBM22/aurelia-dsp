// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The list of movable stages. This is the one place a new module is registered; the chain, the
//! switches, the ordering, the controls, the engine and the conformance tests follow from it.

use crate::{
    AnalogSaturator, AureliaCore, Bs2bCrossfeed, Compressor3, DspModule, FdnReverb, Param,
    ParametricEqBank, StereoWidener, VirtualBass,
};

macro_rules! module_ref {
    ($core:ident, host) => {
        None
    };
    ($core:ident, $field:ident: $ty:ty) => {
        Some(&$core.$field as &dyn DspModule)
    };
}

macro_rules! module_mut {
    ($core:ident, host) => {
        None
    };
    ($core:ident, $field:ident: $ty:ty) => {
        Some(&mut $core.$field as &mut dyn DspModule)
    };
}

macro_rules! controls {
    (host) => {
        &[]
    };
    ($field:ident: $ty:ty) => {
        <$ty>::PARAMS
    };
}

macro_rules! stages {
    ($($(#[$doc:meta])* $name:ident($($slot:tt)+)),+ $(,)?) => {
        /// A stage the host can move. The leveler is always first, the limiter and the dither
        /// always last; they are not listed.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Stage {
            $($(#[$doc])* $name),+
        }

        pub const STAGE_COUNT: usize = [$(Stage::$name),+].len();

        impl Stage {
            /// Every stage, in the default order.
            pub const ALL: [Self; STAGE_COUNT] = [$(Self::$name),+];

            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$name => stringify!($name)),+
                }
            }

            /// The scalar controls of the stage's module (none for the host's slots).
            pub const fn params(self) -> &'static [Param] {
                match self {
                    $(Self::$name => controls!($($slot)+)),+
                }
            }
        }

        impl AureliaCore<'_> {
            /// The module a stage runs; `None` for the host's slots.
            pub fn module(&self, stage: Stage) -> Option<&dyn DspModule> {
                let core = self;
                match stage {
                    $(Stage::$name => module_ref!(core, $($slot)+)),+
                }
            }

            pub fn module_mut(&mut self, stage: Stage) -> Option<&mut dyn DspModule> {
                let core = self;
                match stage {
                    $(Stage::$name => module_mut!(core, $($slot)+)),+
                }
            }
        }
    };
}

// The order here is the default order of the chain. `name(field: Type)` runs a module held by the
// core; `name(host)` is a slot the caller fills on each call.
stages! {
    Saturator(analog: AnalogSaturator),
    Eq(eq: ParametricEqBank),
    Convolver(host),
    Live(host),
    VirtualBass(bass: VirtualBass),
    Crossfeed(crossfeed: Bs2bCrossfeed),
    Widener(widener: StereoWidener),
    Reverb(reverb: FdnReverb<'_>),
    Compressor(compressor: Compressor3<'_>),
}

// Four bits per position in a saved order, and one bit per stage in a [`StageSet`].
const _: () = assert!(STAGE_COUNT <= 16);

impl Stage {
    /// Index of the control called `name`.
    pub fn param_index(self, name: &str) -> Option<usize> {
        self.params().iter().position(|p| p.name == name)
    }
}

/// Which stages are switched on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageSet(u16);

impl StageSet {
    pub const NONE: Self = Self(0);

    pub fn of(stages: &[Stage]) -> Self {
        stages.iter().fold(Self::NONE, |set, &s| set.with(s))
    }

    pub const fn contains(self, stage: Stage) -> bool {
        self.0 & (1 << stage as u16) != 0
    }

    #[must_use]
    pub const fn with(self, stage: Stage) -> Self {
        Self(self.0 | (1 << stage as u16))
    }

    pub fn set(&mut self, stage: Stage, on: bool) {
        let bit = 1 << stage as u16;
        self.0 = if on { self.0 | bit } else { self.0 & !bit };
    }

    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Bits of stages that do not exist are dropped.
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits & (((1u32 << STAGE_COUNT) - 1) as u16))
    }
}
