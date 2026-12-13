// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The compressor as a stage of the chain: its scalar controls and what reads and sets them.

use super::{CROSSOVER_HZ, Compressor3, CompressorBand, SplitDomain};
use crate::module::{DspModule, Param};

/// The five controls of one band, in the order of [`Compressor3::PARAMS`].
const FIELDS: usize = 5;

impl Compressor3<'_> {
    #[rustfmt::skip]
    pub const PARAMS: &'static [Param] = &[
        Param::new("low threshold", "dB", -60.0, 0.0, -24.0),
        Param::new("low ratio", ":1", 1.0, 20.0, 2.5),
        Param::new("low lift below", "dB", -70.0, 0.0, -45.0),
        Param::new("low lift ratio", ":1", 1.0, 10.0, 1.5),
        Param::new("low makeup", "dB", -12.0, 12.0, 0.0),
        Param::new("mid threshold", "dB", -60.0, 0.0, -24.0),
        Param::new("mid ratio", ":1", 1.0, 20.0, 2.5),
        Param::new("mid lift below", "dB", -70.0, 0.0, -45.0),
        Param::new("mid lift ratio", ":1", 1.0, 10.0, 1.5),
        Param::new("mid makeup", "dB", -12.0, 12.0, 0.0),
        Param::new("high threshold", "dB", -60.0, 0.0, -24.0),
        Param::new("high ratio", ":1", 1.0, 20.0, 2.5),
        Param::new("high lift below", "dB", -70.0, 0.0, -45.0),
        Param::new("high lift ratio", ":1", 1.0, 10.0, 1.5),
        Param::new("high makeup", "dB", -12.0, 12.0, 0.0),
        Param::stepped("attack", "ms", 0.5, 500.0, 10.0),
        Param::stepped("release", "ms", 5.0, 5000.0, 150.0),
        Param::new("low crossover", "Hz", 40.0, 1000.0, CROSSOVER_HZ[0]),
        Param::new("high crossover", "Hz", 1000.0, 16_000.0, CROSSOVER_HZ[1]),
        // 0 splits in the time domain, 1 in the frequency domain.
        Param::stepped("frequency domain", "", 0.0, 1.0, 0.0),
    ];
}

/// Positions in [`Compressor3::PARAMS`] after the three bands.
const ATTACK: usize = 3 * FIELDS;
const RELEASE: usize = ATTACK + 1;
const LOW_CROSSOVER: usize = ATTACK + 2;
const HIGH_CROSSOVER: usize = ATTACK + 3;
const FREQUENCY_DOMAIN: usize = ATTACK + 4;

fn fields(b: &CompressorBand) -> [f32; FIELDS] {
    [b.threshold_db, b.ratio, b.lift_below_db, b.lift_ratio, b.makeup_db]
}

impl DspModule for Compressor3<'_> {
    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.run(&rtconv_simd::fft::MicroFft, left, right);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }

    fn params(&self) -> &'static [Param] {
        Compressor3::PARAMS
    }

    fn pending(&self) -> Option<f32> {
        (self.wanted != self.active).then(|| self.target_latency_samples() as f32)
    }

    fn adopt(&mut self) {
        self.take_up();
    }

    fn get(&self, index: usize) -> f32 {
        let [low_hz, high_hz] = self.crossover_hz;
        match index {
            ATTACK => self.times_ms[0],
            RELEASE => self.times_ms[1],
            LOW_CROSSOVER => low_hz,
            HIGH_CROSSOVER => high_hz,
            FREQUENCY_DOMAIN => f32::from(u8::from(self.wanted == SplitDomain::Frequency)),
            _ => self
                .bands
                .get(index / FIELDS)
                .map_or(0.0, |band| fields(band)[index % FIELDS]),
        }
    }

    fn set(&mut self, index: usize, value: f32) {
        let [low_hz, high_hz] = self.crossover_hz;
        match index {
            ATTACK => self.set_times(value, self.times_ms[1]),
            RELEASE => self.set_times(self.times_ms[0], value),
            LOW_CROSSOVER => self.set_crossovers(value, high_hz),
            HIGH_CROSSOVER => self.set_crossovers(low_hz, value),
            FREQUENCY_DOMAIN => self.set_domain(if value >= 0.5 {
                SplitDomain::Frequency
            } else {
                SplitDomain::Time
            }),
            _ => {
                if let Some(band) = self.bands.get(index / FIELDS) {
                    let mut v = fields(band);
                    v[index % FIELDS] = value;
                    let [threshold_db, ratio, lift_below_db, lift_ratio, makeup_db] = v;
                    let band = CompressorBand {
                        threshold_db,
                        ratio,
                        lift_below_db,
                        lift_ratio,
                        makeup_db,
                    };
                    self.set_band(index / FIELDS, band);
                }
            }
        }
    }
}
