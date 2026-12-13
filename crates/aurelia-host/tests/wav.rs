// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The WAV reader on files built here byte by byte: every format it takes, and the malformed,
//! truncated and unsupported ones it must refuse.

#![forbid(unsafe_code)]

use aurelia_host::{AureliaError, StereoIr, decode_wav_stereo};

const PCM: u16 = 1;
const FLOAT: u16 = 3;

fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn fmt(tag: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let align = channels * bits / 8;
    let mut b = Vec::new();
    for v in [tag, channels] {
        b.extend(v.to_le_bytes());
    }
    b.extend(rate.to_le_bytes());
    b.extend((rate * u32::from(align)).to_le_bytes());
    b.extend(align.to_le_bytes());
    b.extend(bits.to_le_bytes());
    b
}

/// `fmt` as `WAVE_FORMAT_EXTENSIBLE`, with `sub` as the subformat tag.
fn extensible(sub: u16, channels: u16, rate: u32, bits: u16, valid: u16) -> Vec<u8> {
    let mut b = fmt(0xFFFE, channels, rate, bits);
    b.extend(22u16.to_le_bytes());
    b.extend(valid.to_le_bytes());
    b.extend(3u32.to_le_bytes());
    b.extend(sub.to_le_bytes());
    b.extend([0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
    b
}

fn riff(chunks: &[Vec<u8>]) -> Vec<u8> {
    let body: Vec<u8> = chunks.concat();
    let mut out = b"RIFF".to_vec();
    out.extend((body.len() as u32 + 4).to_le_bytes());
    out.extend(b"WAVE");
    out.extend(body);
    out
}

fn wav(format: Vec<u8>, data: &[u8]) -> Vec<u8> {
    riff(&[chunk(b"fmt ", &format), chunk(b"data", data)])
}

fn refused(bytes: &[u8]) -> &'static str {
    match decode_wav_stereo(bytes) {
        Err(AureliaError::InvalidWav { reason }) => reason,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn every_supported_format_decodes_exactly() {
    let pcm16: Vec<u8> = [0i16, i16::MIN, i16::MAX, -1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (rate, l, r) = decode_wav_stereo(&wav(fmt(PCM, 2, 44_100, 16), &pcm16)).unwrap();
    assert_eq!(
        (rate, l, r),
        (44_100, vec![0.0, 32_767.0 / 32_768.0], vec![-1.0, -1.0 / 32_768.0])
    );

    let pcm24 = [0x00, 0x00, 0x80, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF];
    let (_, l, r) = decode_wav_stereo(&wav(fmt(PCM, 1, 48_000, 24), &pcm24)).unwrap();
    assert_eq!(l, [-1.0, 8_388_607.0 / 8_388_608.0, -1.0 / 8_388_608.0]);
    assert_eq!(l, r, "mono is the same on both sides");

    let pcm32: Vec<u8> = [i32::MIN, 1 << 30].iter().flat_map(|v| v.to_le_bytes()).collect();
    let (_, l, r) = decode_wav_stereo(&wav(fmt(PCM, 2, 96_000, 32), &pcm32)).unwrap();
    assert_eq!((l, r), (vec![-1.0], vec![0.5]));

    let float: Vec<u8> = [0.25f32, -0.75].iter().flat_map(|v| v.to_le_bytes()).collect();
    let (_, l, r) = decode_wav_stereo(&wav(fmt(FLOAT, 2, 48_000, 32), &float)).unwrap();
    assert_eq!((l, r), (vec![0.25], vec![-0.75]));

    // 20 valid bits in a 24-bit container, as many recorders write it.
    let (_, l, _) = decode_wav_stereo(&wav(extensible(PCM, 1, 48_000, 24, 20), &pcm24)).unwrap();
    assert_eq!(l[0], -1.0);
    let (_, l, _) = decode_wav_stereo(&wav(extensible(FLOAT, 2, 48_000, 32, 32), &float)).unwrap();
    assert_eq!(l, [0.25]);
}

#[test]
fn unknown_chunks_and_padding_are_skipped() {
    let data = [1u8, 0, 2, 0];
    let bytes = riff(&[
        chunk(b"LIST", b"odd"),
        chunk(b"fmt ", &fmt(PCM, 1, 8_000, 16)),
        chunk(b"fact", &[0; 4]),
        chunk(b"data", &data),
        chunk(b"cue ", &[0; 5]),
    ]);
    let (_, l, _) = decode_wav_stereo(&bytes).unwrap();
    assert_eq!(l, [1.0 / 32_768.0, 2.0 / 32_768.0]);
    // Trailing bytes after the RIFF chunk are not part of the file.
    let mut longer = bytes.clone();
    longer.extend(b"ID3 tag");
    assert_eq!(decode_wav_stereo(&longer).unwrap().1, l);
}

#[test]
fn malformed_truncated_and_unsupported_files_are_refused() {
    let good = wav(fmt(PCM, 2, 48_000, 16), &[0; 8]);
    assert!(refused(b"RIFX\0\0\0\0WAVE").contains("RIFF"));
    assert!(refused(&good[..good.len() - 3]).contains("truncated"));
    // The data chunk claims more than there is, as an unfinished recording does.
    let mut long_data = good.clone();
    let at = long_data.len() - 12;
    long_data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(refused(&long_data).contains("truncated"));
    assert!(
        refused(&riff(&[
            chunk(b"data", &[0; 4]),
            chunk(b"fmt ", &fmt(PCM, 1, 8_000, 16))
        ]))
        .contains("before fmt")
    );
    assert!(refused(&riff(&[chunk(b"fmt ", &fmt(PCM, 1, 8_000, 16))])).contains("no data"));
    assert!(refused(&riff(&[chunk(b"data", &[0; 4])])).contains("before fmt"));
    let two_fmt = riff(&[
        chunk(b"fmt ", &fmt(PCM, 1, 8_000, 16)),
        chunk(b"fmt ", &fmt(PCM, 1, 8_000, 16)),
    ]);
    assert!(refused(&two_fmt).contains("two fmt"));
    assert!(refused(&wav(fmt(PCM, 3, 48_000, 16), &[0; 6])).contains("more than two channels"));
    assert!(refused(&wav(fmt(PCM, 0, 48_000, 16), &[])).contains("no channels"));
    assert!(refused(&wav(fmt(0x0011, 2, 48_000, 4), &[0; 8])).contains("compressed"));
    assert!(refused(&wav(fmt(PCM, 1, 48_000, 8), &[0; 2])).contains("bit depth"));
    assert!(refused(&wav(fmt(FLOAT, 1, 48_000, 64), &[0; 8])).contains("bit depth"));
    assert!(refused(&wav(fmt(PCM, 2, 48_000, 16), &[0; 6])).contains("whole number of frames"));
    assert!(refused(&wav(fmt(PCM, 2, 48_000, 16), &[])).contains("no samples"));
    let mut misaligned = fmt(PCM, 2, 48_000, 16);
    misaligned[12] = 2;
    assert!(refused(&wav(misaligned, &[0; 8])).contains("block align"));
    let mut byte_rate = fmt(PCM, 2, 48_000, 16);
    byte_rate[8] ^= 1;
    assert!(refused(&wav(byte_rate, &[0; 8])).contains("byte rate"));
    assert!(refused(&wav(fmt(PCM, 2, 48_000, 16)[..14].to_vec(), &[0; 8])).contains("shorter than 16"));
    let nan: Vec<u8> = [0.0f32, f32::NAN].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(refused(&wav(fmt(FLOAT, 2, 48_000, 32), &nan)).contains("NaN"));
    let mut guid = extensible(PCM, 1, 48_000, 16, 16);
    *guid.last_mut().unwrap() = 0;
    assert!(refused(&wav(guid, &[0; 2])).contains("subformat"));
    assert!(refused(&wav(extensible(PCM, 1, 48_000, 16, 24), &[0; 2])).contains("valid bits"));
}

#[test]
fn a_wav_file_becomes_a_response_at_the_engine_rate() {
    let taps: Vec<u8> = (0..300)
        .flat_map(|n| ((0.9f32.powi(n) * 0.5).to_le_bytes()).repeat(2))
        .collect();
    let bytes = wav(fmt(FLOAT, 2, 44_100, 32), &taps);
    assert!(StereoIr::from_wav_bytes(&bytes, 48_000.0).is_ok());
    assert!(StereoIr::from_wav_bytes(&bytes, 44_100.0).is_ok());
    assert!(matches!(
        StereoIr::from_wav_bytes(&bytes, 1_000.0),
        Err(AureliaError::InvalidSampleRate { .. })
    ));
    assert!(matches!(
        StereoIr::from_wav_bytes(b"not a wav", 48_000.0),
        Err(AureliaError::InvalidWav { .. })
    ));
}
