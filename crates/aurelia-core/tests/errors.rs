// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! What the fallible constructors say when they refuse.

#![forbid(unsafe_code)]

use aurelia_core::{
    AureliaCore, AureliaError, Compressor3, FdnReverb, Stage, compressor_workspace_len, core_workspace_len,
    fdn_workspace_len,
};

const FS: f64 = 48_000.0;

fn bad_rate(error: Option<AureliaError>, rate: f64) {
    match error {
        Some(AureliaError::InvalidSampleRate { fs }) => assert!(fs.to_bits() == rate.to_bits(), "{fs}"),
        other => panic!("{other:?} for {rate}"),
    }
}

#[test]
fn a_rate_outside_8_to_384_khz_is_named() {
    let mut memory = vec![0.0; core_workspace_len(FS)];
    for rate in [7_999.0, 384_001.0, f64::NAN, f64::INFINITY, 0.0, -48_000.0] {
        bad_rate(AureliaCore::try_prepare(rate, &mut memory).err(), rate);
        bad_rate(Compressor3::try_prepare(rate, &mut memory).err(), rate);
        bad_rate(FdnReverb::try_prepare(rate, &mut memory).err(), rate);
    }
}

#[test]
fn too_little_memory_says_how_much_is_needed() {
    let short = |required: usize| vec![0.0; required - 1];
    let error = |required: usize| {
        Some(AureliaError::WorkspaceTooSmall {
            required,
            provided: required - 1,
        })
    };
    let required = core_workspace_len(FS);
    assert_eq!(
        AureliaCore::try_prepare(FS, &mut short(required)).err(),
        error(required)
    );
    let required = compressor_workspace_len(FS);
    assert_eq!(
        Compressor3::try_prepare(FS, &mut short(required)).err(),
        error(required)
    );
    let required = fdn_workspace_len(FS);
    assert_eq!(FdnReverb::try_prepare(FS, &mut short(required)).err(), error(required));
    // The `Option` constructors are the same check.
    assert!(AureliaCore::prepare(FS, &mut short(core_workspace_len(FS))).is_none());
    assert!(AureliaCore::prepare(FS, &mut vec![0.0; core_workspace_len(FS)]).is_some());
}

#[test]
fn errors_read_as_sentences() {
    let error = AureliaError::UnknownStageParam {
        stage: Stage::Reverb,
        index: 9,
    };
    assert_eq!(error.to_string(), "stage Reverb has no control 9");
    let source: &dyn core::error::Error = &AureliaError::QueueFull;
    assert_eq!(source.to_string(), "the queue to the audio thread is full");
}
