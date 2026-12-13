// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A strict reader of RIFF/WAVE files: PCM 16, 24 and 32-bit, IEEE float 32-bit, one or two
//! channels, also as `WAVE_FORMAT_EXTENSIBLE`. Anything else is refused with the reason.
//!
//! Every length is checked against the bytes there are before it is used. Chunks are word aligned
//! (a pad byte after an odd size); `fmt ` comes before `data` and each comes once; chunks this
//! reader does not know (`LIST`, `fact`, `cue `, ...) are skipped. Bytes after the RIFF chunk are
//! ignored.

use aurelia_core::AureliaError;

const PCM: u16 = 1;
const FLOAT: u16 = 3;
const EXTENSIBLE: u16 = 0xFFFE;
/// Bytes 2..16 of the `KSDATAFORMAT_SUBTYPE_*` GUIDs; the first two are the format tag.
const SUBTYPE_TAIL: [u8; 14] = [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71];

fn bad(reason: &'static str) -> AureliaError {
    AureliaError::InvalidWav { reason }
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Sample rate and the left and right channels (a mono file gives the same channel twice), as `f32`
/// in `-1.0..1.0` for PCM. Allocates.
///
/// # Errors
/// [`AureliaError::InvalidWav`], with the reason, for a malformed or truncated file, a compressed
/// or unsupported format, more than two channels, no samples, or a NaN or infinite float sample.
pub fn decode_wav_stereo(bytes: &[u8]) -> Result<(u32, Vec<f32>, Vec<f32>), AureliaError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("not a RIFF/WAVE file"));
    }
    let riff_end = (u32_at(bytes, 4) as usize)
        .checked_add(8)
        .filter(|&end| end <= bytes.len());
    let riff_end = riff_end.ok_or(bad("the RIFF chunk is longer than the file (truncated)"))?;
    let (mut format, mut data) = (None, None);
    let mut at = 12;
    while at < riff_end {
        let header_end = at + 8;
        if header_end > riff_end {
            return Err(bad("a chunk header is cut short"));
        }
        let size = u32_at(bytes, at + 4) as usize;
        let end = header_end.checked_add(size).filter(|&end| end <= riff_end);
        let body = &bytes[header_end..end.ok_or(bad("a chunk is longer than the file (truncated)"))?];
        match &bytes[at..at + 4] {
            b"fmt " if format.is_some() => return Err(bad("two fmt chunks")),
            b"fmt " => format = Some(Format::parse(body)?),
            b"data" if format.is_none() => return Err(bad("the data chunk comes before fmt")),
            b"data" if data.is_some() => return Err(bad("two data chunks")),
            b"data" => data = Some(body),
            _ => {}
        }
        // Word alignment; a missing pad byte at the very end is tolerated.
        at = (header_end + size + (size & 1)).min(riff_end);
    }
    let format = format.ok_or(bad("no fmt chunk"))?;
    let data = data.ok_or(bad("no data chunk"))?;
    format.decode(data)
}

struct Format {
    float: bool,
    channels: usize,
    rate: u32,
    /// Bytes per sample of one channel.
    width: usize,
}

impl Format {
    fn parse(body: &[u8]) -> Result<Self, AureliaError> {
        if body.len() < 16 {
            return Err(bad("the fmt chunk is shorter than 16 bytes"));
        }
        let mut tag = u16_at(body, 0);
        let channels = u16_at(body, 2);
        let rate = u32_at(body, 4);
        let byte_rate = u32_at(body, 8);
        let block_align = u16_at(body, 12);
        let bits = u16_at(body, 14);
        if tag == EXTENSIBLE {
            if body.len() < 40 || u16_at(body, 16) < 22 {
                return Err(bad("the extensible fmt chunk is cut short"));
            }
            if u16_at(body, 18) > bits {
                return Err(bad("more valid bits than the container holds"));
            }
            if body[26..40] != SUBTYPE_TAIL {
                return Err(bad("unknown extensible subformat"));
            }
            tag = u16_at(body, 24);
        }
        let float = match (tag, bits) {
            (PCM, 16 | 24 | 32) => false,
            (FLOAT, 32) => true,
            (PCM | FLOAT, _) => return Err(bad("unsupported bit depth: PCM 16/24/32-bit or float 32-bit only")),
            _ => return Err(bad("compressed or unsupported format: PCM or IEEE float only")),
        };
        let channels = match channels {
            1 | 2 => usize::from(channels),
            0 => return Err(bad("no channels")),
            _ => return Err(bad("more than two channels")),
        };
        let width = usize::from(bits / 8);
        if usize::from(block_align) != channels * width {
            return Err(bad("block align does not match channels and bit depth"));
        }
        if rate == 0 || u64::from(byte_rate) != u64::from(rate) * u64::from(block_align) {
            return Err(bad("sample rate and byte rate do not agree"));
        }
        Ok(Self {
            float,
            channels,
            rate,
            width,
        })
    }

    fn decode(&self, data: &[u8]) -> Result<(u32, Vec<f32>, Vec<f32>), AureliaError> {
        let frame = self.channels * self.width;
        if data.is_empty() {
            return Err(bad("no samples"));
        }
        if !data.len().is_multiple_of(frame) {
            return Err(bad("the data does not hold a whole number of frames"));
        }
        let sample = |s: &[u8]| -> f32 {
            match (self.float, self.width) {
                (true, _) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (false, 2) => f32::from(i16::from_le_bytes([s[0], s[1]])) / 32_768.0,
                // Sign-extended through the top byte of an i32.
                (false, 3) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
                (false, _) => (f64::from(i32::from_le_bytes([s[0], s[1], s[2], s[3]])) / 2_147_483_648.0) as f32,
            }
        };
        let frames = data.len() / frame;
        let (mut left, mut right) = (Vec::with_capacity(frames), Vec::with_capacity(frames));
        for f in data.chunks_exact(frame) {
            let (l, r) = f.split_at(self.width);
            let l = sample(l);
            let r = if self.channels == 2 { sample(r) } else { l };
            if !(l.is_finite() && r.is_finite()) {
                return Err(bad("a float sample is NaN or infinite"));
            }
            left.push(l);
            right.push(r);
        }
        Ok((self.rate, left, right))
    }
}
