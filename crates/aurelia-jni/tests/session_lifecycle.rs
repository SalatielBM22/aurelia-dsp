// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Lifecycle, contract status mapping, WAV IR resampling, preset round-trip, and C ABI tests.

use std::ptr;

use aurelia_core::{AureliaError, DitherProfile, EqBand, EqMode, FilterFamily, FilterOrder, ParametricEqBank, Stage};
use aurelia_jni::ffi::c_api::{
    aurelia_capture_stats, aurelia_create, aurelia_meters, aurelia_process, aurelia_process_interleaved_from_ring,
    aurelia_push_capture_interleaved, aurelia_return_audio, aurelia_return_capture, aurelia_set_test_tone,
    aurelia_take_audio, aurelia_take_capture, aurelia_try_destroy,
};
use aurelia_jni::{
    AureliaSession, CAPTURE_STATS_LEN, METERS_LEN, STATUS_AUDIO_TAKEN, STATUS_ENGINE_DISCONNECTED, STATUS_FAUST_ERROR,
    STATUS_INVALID_ARGUMENT, STATUS_INVALID_CHAIN_ORDER, STATUS_INVALID_HANDLE, STATUS_INVALID_IR,
    STATUS_INVALID_SAMPLE_RATE, STATUS_INVALID_WAV, STATUS_NON_FINITE_PARAM, STATUS_OK, STATUS_QUEUE_FULL,
    STATUS_UNKNOWN_STAGE_PARAM, STATUS_WORKSPACE_TOO_SMALL, describe_stages_json, status_from_error,
};

/// Builds a minimal valid PCM-16 stereo WAV file in memory at `sample_rate` Hz.
fn make_pcm16_stereo_wav(sample_rate: u32, frames: &[[f32; 2]]) -> Vec<u8> {
    let channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * u32::from(block_align);
    let data_bytes = (frames.len() * usize::from(block_align)) as u32;
    let riff_size = 36 + data_bytes;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &[l, r] in frames {
        let li = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let ri = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&ri.to_le_bytes());
    }
    out
}

#[test]
fn status_codes_match_ffi_contract_exactly() {
    assert_eq!(
        status_from_error(&AureliaError::InvalidSampleRate { fs: 0.0 }),
        STATUS_INVALID_SAMPLE_RATE
    );
    assert_eq!(
        status_from_error(&AureliaError::WorkspaceTooSmall {
            required: 10,
            provided: 1,
        }),
        STATUS_WORKSPACE_TOO_SMALL
    );
    assert_eq!(
        status_from_error(&AureliaError::UnknownStageParam {
            stage: Stage::Reverb,
            index: 99,
        }),
        STATUS_UNKNOWN_STAGE_PARAM
    );
    assert_eq!(
        status_from_error(&AureliaError::NonFiniteParam {
            stage: Stage::Reverb,
            index: 0,
        }),
        STATUS_NON_FINITE_PARAM
    );
    assert_eq!(status_from_error(&AureliaError::QueueFull), STATUS_QUEUE_FULL);
    assert_eq!(
        status_from_error(&AureliaError::EngineDisconnected),
        STATUS_ENGINE_DISCONNECTED
    );
    assert_eq!(
        status_from_error(&AureliaError::InvalidChainOrder),
        STATUS_INVALID_CHAIN_ORDER
    );
    assert_eq!(
        status_from_error(&AureliaError::InvalidIr { reason: "empty" }),
        STATUS_INVALID_IR
    );
    assert_eq!(
        status_from_error(&AureliaError::InvalidWav { reason: "truncated" }),
        STATUS_INVALID_WAV
    );
    assert_eq!(STATUS_OK, 0);
    assert_eq!(STATUS_INVALID_SAMPLE_RATE, -1);
    assert_eq!(STATUS_WORKSPACE_TOO_SMALL, -2);
    assert_eq!(STATUS_UNKNOWN_STAGE_PARAM, -3);
    assert_eq!(STATUS_NON_FINITE_PARAM, -4);
    assert_eq!(STATUS_QUEUE_FULL, -5);
    assert_eq!(STATUS_ENGINE_DISCONNECTED, -6);
    assert_eq!(STATUS_INVALID_CHAIN_ORDER, -7);
    assert_eq!(STATUS_INVALID_IR, -8);
    assert_eq!(STATUS_INVALID_WAV, -9);
    assert_eq!(STATUS_INVALID_HANDLE, -101);
    assert_eq!(STATUS_INVALID_ARGUMENT, -103);
    assert_eq!(STATUS_AUDIO_TAKEN, -104);
    assert_eq!(STATUS_FAUST_ERROR, -105);
}

#[test]
fn safe_session_error_paths_cover_all_contract_codes() {
    assert_eq!(
        AureliaSession::try_new(1000.0).err().unwrap().code,
        STATUS_INVALID_SAMPLE_RATE
    );
    assert_eq!(
        AureliaSession::try_new(f64::NAN).err().unwrap().code,
        STATUS_INVALID_SAMPLE_RATE
    );

    let mut session = AureliaSession::try_new(48_000.0).expect("48 kHz session");
    assert_eq!(
        session.set_param(Stage::Reverb, 99, 0.5).err().unwrap().code,
        STATUS_UNKNOWN_STAGE_PARAM
    );
    assert_eq!(
        session.set_param(Stage::Reverb, 0, f32::NAN).err().unwrap().code,
        STATUS_NON_FINITE_PARAM
    );
    assert_eq!(
        session.set_post_gain_db(f32::INFINITY).err().unwrap().code,
        STATUS_NON_FINITE_PARAM
    );
    assert_eq!(
        session
            .set_chain_order([Stage::Saturator; aurelia_core::STAGE_COUNT])
            .err()
            .unwrap()
            .code,
        STATUS_INVALID_CHAIN_ORDER
    );
    assert_eq!(
        session.load_ir_wav_bytes(b"not a wav").err().unwrap().code,
        STATUS_INVALID_WAV
    );
    assert_eq!(
        session.load_graphic_eq("GraphicEQ: ", 512).err().unwrap().code,
        STATUS_INVALID_IR
    );
    assert_eq!(session.move_stage(0, 99).err().unwrap().code, STATUS_INVALID_ARGUMENT);

    // QueueFull (-5): push > 256 commands without draining on the audio thread.
    let mut saw_queue_full = false;
    for _ in 0..300 {
        if let Err(err) = session.reset_loudness() {
            assert_eq!(err.code, STATUS_QUEUE_FULL);
            saw_queue_full = true;
            break;
        }
    }
    assert!(saw_queue_full, "expected QueueFull (-5) when engine does not drain");

    // EngineDisconnected (-6): drop AudioHalf without returning it.
    let audio = session.take_audio().expect("take audio");
    assert_eq!(session.take_audio().err().unwrap().code, STATUS_AUDIO_TAKEN);
    assert!(!session.can_destroy());
    drop(audio);
    assert_eq!(session.reset_loudness().err().unwrap().code, STATUS_ENGINE_DISCONNECTED);
}

#[test]
fn c_abi_lifecycle_double_take_and_try_destroy_enforcement() {
    let mut handle = ptr::null_mut();
    // Invalid sample rate writes no handle.
    assert_eq!(
        // SAFETY: `&mut handle` is valid and writable.
        unsafe { aurelia_create(123.0, &mut handle) },
        STATUS_INVALID_SAMPLE_RATE
    );
    assert!(handle.is_null());
    // Null out pointer -> -103.
    assert_eq!(
        // SAFETY: Passing null intentionally to verify boundary guard.
        unsafe { aurelia_create(48_000.0, ptr::null_mut()) },
        STATUS_INVALID_ARGUMENT
    );
    // Null handle -> -101.
    assert_eq!(
        // SAFETY: Passing null intentionally to verify boundary guard.
        unsafe { aurelia_try_destroy(ptr::null_mut()) },
        STATUS_INVALID_HANDLE
    );

    assert_eq!(
        // SAFETY: `&mut handle` is valid and writable.
        unsafe { aurelia_create(48_000.0, &mut handle) },
        STATUS_OK
    );
    assert!(!handle.is_null());

    // Take audio + reject double take + reject try_destroy while out.
    let mut audio = ptr::null_mut();
    assert_eq!(
        // SAFETY: `handle` is live and `&mut audio` is valid.
        unsafe { aurelia_take_audio(handle, &mut audio) },
        STATUS_OK
    );
    assert!(!audio.is_null());
    let mut audio_dup = ptr::null_mut();
    assert_eq!(
        // SAFETY: `handle` is live and `&mut audio_dup` is valid.
        unsafe { aurelia_take_audio(handle, &mut audio_dup) },
        STATUS_AUDIO_TAKEN
    );
    assert!(audio_dup.is_null());
    assert_eq!(
        // SAFETY: `handle` is live; must refuse without freeing.
        unsafe { aurelia_try_destroy(handle) },
        STATUS_AUDIO_TAKEN
    );

    // Take capture + reject double take + push capture + process planar & ring.
    let mut capture = ptr::null_mut();
    assert_eq!(
        // SAFETY: `handle` is live and `&mut capture` is valid.
        unsafe { aurelia_take_capture(handle, &mut capture) },
        STATUS_OK
    );
    let mut capture_dup = ptr::null_mut();
    assert_eq!(
        // SAFETY: `handle` is live.
        unsafe { aurelia_take_capture(handle, &mut capture_dup) },
        STATUS_AUDIO_TAKEN
    );

    let input = [0.25f32; 128];
    let mut written = 0usize;
    assert_eq!(
        // SAFETY: `capture` is live and `input` has 64 stereo frames.
        unsafe { aurelia_push_capture_interleaved(capture, input.as_ptr(), 64, &mut written) },
        STATUS_OK
    );
    assert_eq!(written, 64);

    let mut left = [0.1f32; 64];
    let mut right = [-0.1f32; 64];
    assert_eq!(
        // SAFETY: `audio` is live; `left` and `right` are disjoint buffers of 64 floats.
        unsafe { aurelia_process(audio, left.as_mut_ptr(), right.as_mut_ptr(), 64) },
        STATUS_OK
    );
    // Aliased left == right rejected with -103.
    assert_eq!(
        // SAFETY: Testing alias guard.
        unsafe { aurelia_process(audio, left.as_mut_ptr(), left.as_mut_ptr(), 64) },
        STATUS_INVALID_ARGUMENT
    );

    let mut interleaved = [0.0f32; 128];
    assert_eq!(
        // SAFETY: `audio` is live and `interleaved` holds 64 stereo frames.
        unsafe { aurelia_process_interleaved_from_ring(audio, interleaved.as_mut_ptr(), 64) },
        STATUS_OK
    );

    let mut meters = [0.0f32; METERS_LEN];
    assert_eq!(
        // SAFETY: `handle` is live and `meters` has 14 floats.
        unsafe { aurelia_meters(handle, meters.as_mut_ptr()) },
        STATUS_OK
    );
    assert_eq!(meters[11], 48_000.0);
    assert_eq!(meters[12], 0.0);
    assert_eq!(meters[13], 0.0);

    let mut stats = [0u32; CAPTURE_STATS_LEN];
    assert_eq!(
        // SAFETY: `handle` is live and `stats` has 4 u32s.
        unsafe { aurelia_capture_stats(handle, stats.as_mut_ptr()) },
        STATUS_OK
    );
    assert_eq!(stats[3], 64);

    assert_eq!(
        // SAFETY: `handle` is live.
        unsafe { aurelia_set_test_tone(handle, 1) },
        STATUS_OK
    );

    // Return audio only: still cannot destroy while capture is out!
    assert_eq!(
        // SAFETY: `handle` and `audio` are live.
        unsafe { aurelia_return_audio(handle, audio) },
        STATUS_OK
    );
    assert_eq!(
        // SAFETY: `handle` is live; capture is still out so must return -104.
        unsafe { aurelia_try_destroy(handle) },
        STATUS_AUDIO_TAKEN
    );

    // Return capture, then destroy succeeds.
    assert_eq!(
        // SAFETY: `handle` and `capture` are live.
        unsafe { aurelia_return_capture(handle, capture) },
        STATUS_OK
    );
    assert_eq!(
        // SAFETY: Both halves are back; `handle` is freed cleanly.
        unsafe { aurelia_try_destroy(handle) },
        STATUS_OK
    );
}

#[test]
fn load_ir_wav_resamples_44100_to_48000_and_updates_latency() {
    let mut session = AureliaSession::try_new(48_000.0).expect("48 kHz session");
    let mut audio = session.take_audio().expect("take audio");

    // Create a 44.1 kHz stereo Dirac impulse WAV (512 frames).
    let mut ir_frames = vec![[0.0f32; 2]; 512];
    ir_frames[0] = [0.8, 0.8];
    let wav = make_pcm16_stereo_wav(44_100, &ir_frames);

    session
        .set_stage_enabled(Stage::Convolver, true)
        .expect("enable convolver");
    session
        .load_ir_wav_bytes(&wav)
        .expect("load + resample 44.1k WAV to 48k");

    // Process enough blocks for the crossfade + resample lead to settle and publish latency.
    let mut max_out = 0.0f32;
    for b in 0..16 {
        let mut l = [0.0f32; 256];
        let mut r = [0.0f32; 256];
        if b == 4 {
            l[0] = 0.5;
            r[0] = 0.5;
        }
        audio.process_planar(&mut l, &mut r);
        for &s in l.iter().chain(&r) {
            assert!(s.is_finite());
            max_out = max_out.max(s.abs());
        }
    }
    assert!(max_out > 0.05, "expected convolved impulse output, got max={max_out}");
    let meters = session.read_meters();
    // Base latency at 48 kHz is 280 samples; resampled IR adds resample_lead (~96 samples).
    assert!(
        meters[10] > 280.0,
        "expected latency > 280 with resampled IR, got {}",
        meters[10]
    );
    assert_eq!(meters[11], 48_000.0);

    // GraphicEQ synthesis + clear_ir also succeed cleanly.
    session
        .load_graphic_eq("GraphicEQ: 20 3.0; 100 1.5; 1000 0.0; 10000 -2.0", 512)
        .expect("load GraphicEQ");
    session.clear_ir().expect("clear IR");
    session.return_audio(audio).ok().expect("return audio");
}

#[test]
fn preset_round_trip_across_sample_rate_change_48k_to_96k() {
    let mut s48 = AureliaSession::try_new(48_000.0).expect("48 kHz session");
    s48.set_stage_enabled(Stage::Eq, true).expect("enable eq");
    s48.set_stage_enabled(Stage::Reverb, true).expect("enable reverb");
    s48.move_stage(0, 5).expect("move stage");
    let wet = Stage::Reverb.param_index("wet").expect("wet param");
    s48.set_param(Stage::Reverb, wet, 0.35).expect("set wet");
    s48.set_post_gain_db(-2.5).expect("post gain");
    s48.set_leveler(true, -18.0, 8.0).expect("leveler");
    s48.set_limiter(true, -1.5, 60.0, 2.0).expect("limiter");
    s48.set_dither(true, 16, Some(DitherProfile::FlatTpdf)).expect("dither");

    let bands = vec![EqBand {
        enabled: true,
        mode: EqMode::Peak,
        family: FilterFamily::Matched,
        freq_hz: 1_000.0,
        q: 1.4,
        gain_db: 6.0,
        order: FilterOrder::Order2,
    }];
    s48.set_eq_bands(bands.clone()).expect("eq bands");

    // Verify EQ magnitude curve helper matches ParametricEqBank::combined_magnitude_at.
    let freqs = [100.0f32, 1_000.0, 10_000.0];
    let mut mags = [0.0f32; 3];
    s48.eval_eq_magnitude(&freqs, &mut mags).expect("eval eq curve");
    let mut ref_bank = ParametricEqBank::new();
    ref_bank.configure_bands(48_000.0, &bands);
    for (f, m) in freqs.iter().zip(mags.iter()) {
        let expected = ref_bank.combined_magnitude_at(48_000.0, f64::from(*f)) as f32;
        assert!((m - expected).abs() < 1e-6);
    }
    assert!(mags[1] > 1.9, "expected ~+6 dB (~2x) peak at 1 kHz, got {}", mags[1]);

    let preset = s48.export_preset();
    let mut s96 = AureliaSession::try_new(96_000.0).expect("96 kHz session");
    s96.import_preset(&preset).expect("import preset at 96 kHz");
    assert_eq!(s96.export_preset(), preset);

    // Confirm redesigned EQ at 96 kHz still boosts ~+6 dB at 1 kHz.
    let mut mags96 = [0.0f32; 3];
    s96.eval_eq_magnitude(&freqs, &mut mags96)
        .expect("eval 96 kHz eq curve");
    assert!(mags96[1] > 1.9, "expected ~+6 dB at 96 kHz, got {}", mags96[1]);

    // Stages metadata JSON lists all 9 stages.
    let stages_json = describe_stages_json();
    for stage in Stage::ALL {
        assert!(stages_json.contains(stage.name()), "missing stage {}", stage.name());
    }
    assert!(s96.describe_state_json().contains("\"order\":["));
}

#[test]
fn faust_contract_matches_feature_flag() {
    let mut session = AureliaSession::try_new(48_000.0).expect("48 kHz session");
    let src = "g = hslider(\"gain\", 0.5, 0, 1, 0.01); process = *(g), *(g);";

    #[cfg(not(feature = "faust"))]
    {
        assert_eq!(session.load_faust("g", src).err().unwrap().code, STATUS_FAUST_ERROR);
        assert_eq!(
            session.set_live_param_by_index(0, 0.25).err().unwrap().code,
            STATUS_FAUST_ERROR
        );
    }

    #[cfg(feature = "faust")]
    {
        assert_eq!(
            session.load_faust("bad", "process = ???;").err().unwrap().code,
            STATUS_FAUST_ERROR
        );
        session.load_faust("g", src).expect("compile Faust via Interp");
        assert_eq!(session.faust_controls().len(), 1);
        assert!(session.describe_faust_controls_json().contains("\"label\":\"gain\""));
        session.set_live_param_by_index(0, 0.25).expect("live param by index");
        assert_eq!(
            session.set_live_param_by_index(9, 0.25).err().unwrap().code,
            STATUS_UNKNOWN_STAGE_PARAM
        );
        assert_eq!(
            session.set_live_param_by_index(0, f64::NAN).err().unwrap().code,
            STATUS_NON_FINITE_PARAM
        );
        session.clear_faust().expect("clear Faust");
        assert!(session.faust_controls().is_empty());
    }
}
