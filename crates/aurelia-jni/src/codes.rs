// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Integer and string code decoders for boundary enums (`Stage`, `EqMode`, `FilterFamily`,
//! `FilterOrder`, `DitherProfile`).

use aurelia_core::{DitherProfile, EqMode, FilterFamily, FilterOrder, Stage};

use crate::status::{BridgeError, BridgeResult};

/// Resolves a numeric stage index into [`Stage`].
pub fn stage_from_index(index: i32) -> BridgeResult<Stage> {
    usize::try_from(index)
        .ok()
        .and_then(|i| Stage::ALL.get(i).copied())
        .ok_or_else(|| BridgeError::invalid_arg(format!("unknown stage index {index}")))
}

/// Resolves a canonical `Stage::name()` string into [`Stage`].
pub fn stage_from_name(name: &str) -> BridgeResult<Stage> {
    Stage::ALL
        .iter()
        .copied()
        .find(|s| s.name() == name)
        .ok_or_else(|| BridgeError::invalid_arg(format!("unknown stage name '{name}'")))
}

/// Decodes an integer code (`0..=11`) into [`EqMode`].
pub fn eq_mode_from_code(code: i32) -> BridgeResult<EqMode> {
    const MODES: [EqMode; 12] = [
        EqMode::Bypass,
        EqMode::Lowpass,
        EqMode::Highpass,
        EqMode::BandpassSkirt,
        EqMode::BandpassPeak,
        EqMode::Notch,
        EqMode::Allpass,
        EqMode::Allpass1,
        EqMode::Peak,
        EqMode::LowShelf,
        EqMode::HighShelf,
        EqMode::TiltShelf,
    ];
    usize::try_from(code)
        .ok()
        .and_then(|i| MODES.get(i).copied())
        .ok_or_else(|| BridgeError::invalid_arg(format!("unknown EqMode code {code}")))
}

/// Decodes an integer code (`0..=3`) into [`FilterFamily`].
pub fn filter_family_from_code(code: i32) -> BridgeResult<FilterFamily> {
    const FAMILIES: [FilterFamily; 4] = [
        FilterFamily::Butterworth,
        FilterFamily::LinkwitzRiley,
        FilterFamily::Bessel,
        FilterFamily::Matched,
    ];
    usize::try_from(code)
        .ok()
        .and_then(|i| FAMILIES.get(i).copied())
        .ok_or_else(|| BridgeError::invalid_arg(format!("unknown FilterFamily code {code}")))
}

/// Decodes an integer order (`2, 4, 6, 8, 10, 12`) into [`FilterOrder`].
pub fn filter_order_from_code(order: i32) -> BridgeResult<FilterOrder> {
    match order {
        2 => Ok(FilterOrder::Order2),
        4 => Ok(FilterOrder::Order4),
        6 => Ok(FilterOrder::Order6),
        8 => Ok(FilterOrder::Order8),
        10 => Ok(FilterOrder::Order10),
        12 => Ok(FilterOrder::Order12),
        _ => Err(BridgeError::invalid_arg(format!("unknown FilterOrder {order}"))),
    }
}

/// Decodes an integer code into `Option<DitherProfile>` (`-1` => auto).
pub fn dither_profile_from_code(code: i32) -> BridgeResult<Option<DitherProfile>> {
    match code {
        -1 => Ok(None),
        0 => Ok(Some(DitherProfile::FlatTpdf)),
        1 => Ok(Some(DitherProfile::Lipshitz441)),
        2 => Ok(Some(DitherProfile::FWeighted441)),
        3 => Ok(Some(DitherProfile::Gesemann441)),
        4 => Ok(Some(DitherProfile::Gesemann48)),
        _ => Err(BridgeError::invalid_arg(format!("unknown DitherProfile code {code}"))),
    }
}
