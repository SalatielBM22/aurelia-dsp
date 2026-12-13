// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

use super::*;
use crate::Engine;

fn index(stage: Stage, name: &str) -> usize {
    stage.param_index(name).unwrap()
}

/// Something away from every default.
fn sample() -> ChainState {
    let mut state = ChainState::default();
    state.params.order = state.params.order.moved(STAGE_COUNT - 1, 0);
    state.params.stages = StageSet::of(&[Stage::Eq, Stage::Reverb, Stage::Compressor]);
    state.params.leveler_enabled = true;
    state.params.post_gain_lin = 0.8;
    state
        .set_value(Stage::Reverb, index(Stage::Reverb, "wet"), 0.4)
        .unwrap();
    state
        .set_value(Stage::Compressor, index(Stage::Compressor, "mid ratio"), 3.5)
        .unwrap();
    state.eq_bands = vec![
        EqBand {
            enabled: true,
            mode: EqMode::Peak,
            freq_hz: 1234.5,
            gain_db: -3.25,
            ..EqBand::default()
        },
        EqBand {
            enabled: true,
            mode: EqMode::Highpass,
            family: FilterFamily::LinkwitzRiley,
            order: FilterOrder::Order4,
            freq_hz: 40.0,
            ..EqBand::default()
        },
    ];
    state.limiter_ceiling_db = -0.3;
    state.dither_bits = 16;
    state.dither_profile = Some(DitherProfile::Lipshitz441);
    state
}

#[test]
fn the_text_reads_back_to_the_same_state_and_the_same_text() {
    let state = sample();
    let text = state.to_string();
    let back: ChainState = text.parse().unwrap();
    assert_eq!(back, state);
    assert_eq!(back.to_string(), text);
    assert_eq!("".parse::<ChainState>(), Ok(ChainState::default()));
    assert_eq!(
        ChainState::default().to_string().parse::<ChainState>(),
        Ok(ChainState::default())
    );
}

#[test]
fn controls_are_saved_by_stage_and_control_name() {
    let text = sample().to_string();
    assert!(text.contains("\nReverb.wet = 0.4\n"), "{text}");
    assert!(text.contains("\nCompressor.mid ratio = 3.5\n"), "{text}");
    assert!(text.contains("\norder = Compressor Saturator Eq "), "{text}");
}

#[test]
fn keys_stages_controls_and_fields_it_does_not_know_are_skipped() {
    let extra = "future.key = 3\nReverb.size = 2\nTape.speed = 15\nno equals sign\n\
                 on = Eq Tape Reverb\neq = enabled=on mode=Notch shape=round\n";
    let state: ChainState = format!("{}{extra}", sample()).parse().unwrap();
    assert_eq!(state.params.stages, StageSet::of(&[Stage::Eq, Stage::Reverb]));
    assert_eq!(state.value(Stage::Reverb, index(Stage::Reverb, "wet")), Some(0.4));
    assert_eq!(state.eq_bands[..2], sample().eq_bands[..]);
    assert_eq!(
        state.eq_bands[2],
        EqBand {
            enabled: true,
            mode: EqMode::Notch,
            ..EqBand::default()
        }
    );

    // A stage it does not know is dropped from the order; one the text does not name goes last.
    let state: ChainState = "order = Compressor Tape Eq".parse().unwrap();
    let stages = state.params.order.stages();
    assert_eq!(stages[..3], [Stage::Compressor, Stage::Eq, Stage::Saturator]);
}

#[test]
fn a_stage_named_twice_or_a_control_that_is_not_a_number_is_an_error() {
    assert_eq!(
        "order = Eq Reverb Eq".parse::<ChainState>(),
        Err(AureliaError::InvalidChainOrder)
    );
    let wet = AureliaError::NonFiniteParam {
        stage: Stage::Reverb,
        index: index(Stage::Reverb, "wet"),
    };
    assert_eq!("Reverb.wet = NaN".parse::<ChainState>(), Err(wet));
    assert_eq!("Reverb.wet = loud".parse::<ChainState>(), Err(wet));
    // As the engine does, a fixed setting that is not finite is ignored.
    let state: ChainState = "limiter.ceiling_db = inf\ndither.bits = many".parse().unwrap();
    assert_eq!((state.limiter_ceiling_db, state.dither_bits), (-1.0, 24));
}

#[test]
fn set_value_refuses_what_the_engine_would_refuse_and_clamps_the_rest() {
    let mut state = ChainState::default();
    let wet = index(Stage::Reverb, "wet");
    let unknown = AureliaError::UnknownStageParam {
        stage: Stage::Convolver,
        index: 0,
    };
    assert_eq!(state.set_value(Stage::Convolver, 0, 1.0), Err(unknown));
    let infinite = AureliaError::NonFiniteParam {
        stage: Stage::Reverb,
        index: wet,
    };
    assert_eq!(state.set_value(Stage::Reverb, wet, f32::INFINITY), Err(infinite));
    state.set_value(Stage::Reverb, wet, 7.0).unwrap();
    assert_eq!(state.value(Stage::Reverb, wet), Some(1.0));
}

#[test]
fn applying_the_state_sounds_like_sending_the_commands_by_hand() {
    const FS: f64 = 48_000.0;
    let state = sample();
    let (mut applied, mut control) = Engine::new(FS);
    state.apply_to(&mut control).unwrap();

    let (mut by_hand, mut manual) = Engine::new(FS);
    let mut bank = Box::new(ParametricEqBank::new());
    bank.configure_bands(FS, &state.eq_bands);
    let commands = [
        Command::Params(state.params),
        Command::Param {
            stage: Stage::Reverb,
            index: index(Stage::Reverb, "wet"),
            value: 0.4,
        },
        Command::Param {
            stage: Stage::Compressor,
            index: index(Stage::Compressor, "mid ratio"),
            value: 3.5,
        },
        Command::Eq(bank),
        Command::Limiter {
            ceiling_db: -0.3,
            release_ms: 50.0,
            lookahead_ms: 2.5,
        },
        Command::Dither {
            bits: 16,
            profile: DitherProfile::Lipshitz441,
        },
    ];
    for command in commands {
        manual.try_send(command).map_err(|(error, _)| error).unwrap();
    }

    let mut seed = 7u32;
    for _ in 0..40 {
        let mut left = [0.0f32; 256];
        for x in &mut left {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *x = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
        }
        let (mut a, mut b) = ((left, left), (left, left));
        applied.process(&mut a.0, &mut a.1);
        by_hand.process(&mut b.0, &mut b.1);
        assert_eq!(a, b);
    }
    // And at another rate, as after the device changes it.
    let (_engine, mut control) = Engine::new(96_000.0);
    assert_eq!(state.apply_to(&mut control), Ok(()));
}

#[test]
fn legacy_compressor_frequency_domain_key_maps_to_transform() {
    let transform = index(Stage::Compressor, "transform");
    let freq: ChainState = "Compressor.frequency domain = 1".parse().unwrap();
    assert_eq!(freq.value(Stage::Compressor, transform), Some(2.0));
    let time: ChainState = "Compressor.frequency domain = 0".parse().unwrap();
    assert_eq!(time.value(Stage::Compressor, transform), Some(0.0));
}
