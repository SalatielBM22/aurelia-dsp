// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Lightweight JSON metadata serializers (no `serde`) and EQ curve evaluation for UI clients.

use std::fmt::Write as _;

use aurelia_core::{ParametricEqBank, Stage};
use aurelia_host::ChainState;

/// Metadata for one writable Faust control exposed to the UI.
#[derive(Clone, Debug, PartialEq)]
pub struct FaustControlInfo {
    /// Zero-based index used with `Command::LiveParamByIndex`.
    pub index: usize,
    /// Full Faust parameter path.
    pub path: String,
    /// Display label.
    pub label: String,
    /// Minimum allowed value.
    pub min: f64,
    /// Maximum allowed value.
    pub max: f64,
    /// Initial default value.
    pub default: f64,
    /// UI step increment.
    pub step: f64,
}

/// Appends a JSON-escaped string literal (including quotes) to `out`.
fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Appends a finite JSON number (`0.0` fallback if non-finite).
fn push_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("0.0");
    }
}

/// Serializes `Stage::ALL` and each stage's `Param` descriptors into a JSON array.
///
/// Format:
/// `[{"index":0,"name":"Saturator","params":[{"index":0,"name":"drive","unit":"dB","min":0,"max":12,"default":0,"smooth":true},...]},...]`
pub fn describe_stages_json() -> String {
    let mut out = String::with_capacity(2048);
    out.push('[');
    for (stage_idx, stage) in Stage::ALL.iter().enumerate() {
        if stage_idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"index\":{stage_idx},\"name\":");
        push_json_str(&mut out, stage.name());
        out.push_str(",\"params\":[");
        for (param_idx, p) in stage.params().iter().enumerate() {
            if param_idx > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"index\":{param_idx},\"name\":");
            push_json_str(&mut out, p.name);
            out.push_str(",\"unit\":");
            push_json_str(&mut out, p.unit);
            out.push_str(",\"min\":");
            push_json_f64(&mut out, f64::from(p.min));
            out.push_str(",\"max\":");
            push_json_f64(&mut out, f64::from(p.max));
            out.push_str(",\"default\":");
            push_json_f64(&mut out, f64::from(p.default));
            let _ = write!(out, ",\"smooth\":{}}}", p.smooth);
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

/// Serializes the active [`ChainState`] snapshot (order, enabled stages, post gain, values) to JSON.
pub fn describe_state_json(state: &ChainState) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("{\"order\":[");
    for (i, stage) in state.params.order.stages().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}", *stage as usize);
    }
    out.push_str("],\"enabled\":[");
    for (i, stage) in Stage::ALL.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}", state.params.stages.contains(*stage));
    }
    let post_gain_db = if state.params.post_gain_lin > 0.0 && state.params.post_gain_lin.is_finite() {
        20.0 * f64::from(state.params.post_gain_lin).log10()
    } else {
        -120.0
    };
    out.push_str("],\"postGainDb\":");
    push_json_f64(&mut out, post_gain_db);
    let _ = write!(
        out,
        ",\"levelerEnabled\":{},\"limiterEnabled\":{},\"ditherEnabled\":{}",
        state.params.leveler_enabled, state.params.limiter_enabled, state.params.dither_enabled
    );
    out.push_str(",\"values\":[");
    for (stage_idx, stage) in Stage::ALL.iter().enumerate() {
        if stage_idx > 0 {
            out.push(',');
        }
        out.push('[');
        for param_idx in 0..stage.params().len() {
            if param_idx > 0 {
                out.push(',');
            }
            let val = state.value(*stage, param_idx).unwrap_or(0.0);
            push_json_f64(&mut out, f64::from(val));
        }
        out.push(']');
    }
    out.push_str("]}");
    out
}

/// Serializes the active Faust writable controls into a JSON array.
pub fn describe_faust_controls_json(controls: &[FaustControlInfo]) -> String {
    let mut out = String::with_capacity(256 + controls.len() * 96);
    out.push('[');
    for (i, c) in controls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"index\":{},\"path\":", c.index);
        push_json_str(&mut out, &c.path);
        out.push_str(",\"label\":");
        push_json_str(&mut out, &c.label);
        out.push_str(",\"min\":");
        push_json_f64(&mut out, c.min);
        out.push_str(",\"max\":");
        push_json_f64(&mut out, c.max);
        out.push_str(",\"default\":");
        push_json_f64(&mut out, c.default);
        out.push_str(",\"step\":");
        push_json_f64(&mut out, c.step);
        out.push('}');
    }
    out.push(']');
    out
}

/// Evaluates `ParametricEqBank::combined_magnitude_at` over `freqs_hz` into `out_mag` (linear).
pub fn eval_eq_magnitude(bank: &ParametricEqBank, sample_rate: f64, freqs_hz: &[f32], out_mag: &mut [f32]) {
    for (&freq, slot) in freqs_hz.iter().zip(out_mag.iter_mut()) {
        *slot = if freq.is_finite() && freq > 0.0 {
            bank.combined_magnitude_at(sample_rate, f64::from(freq)) as f32
        } else {
            1.0
        };
    }
}
