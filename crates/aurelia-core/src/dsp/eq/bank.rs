// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2016-2026 Dan Casarin / KFR (Butterworth Nth-order SOS pole placement, GPL-2.0-or-later)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The bank of sections the chain runs: bands in, cascaded biquads out.

use core::f64::consts::PI;

use super::{EqBand, EqMode, FilterFamily, FilterOrder, RbjBiquadStereo, all_finite, glide};
use crate::module::{DspModule, Param};

pub const MAX_EQ_BANDS: usize = 64;

#[derive(Clone, Copy)]
pub struct ParametricEqBank {
    pub(super) bands: [RbjBiquadStereo; MAX_EQ_BANDS],
    pub(super) active_bands: usize,
    pub(super) glide: glide::Glide,
}

impl Default for ParametricEqBank {
    fn default() -> Self {
        Self::new()
    }
}

impl ParametricEqBank {
    pub const fn new() -> Self {
        Self {
            bands: [RbjBiquadStereo {
                mode: EqMode::Bypass,
                b0: 1.0,
                b1: 0.0,
                b2: 0.0,
                a1: 0.0,
                a2: 0.0,
                s1_l: 0.0,
                s2_l: 0.0,
                s1_r: 0.0,
                s2_r: 0.0,
            }; MAX_EQ_BANDS],
            active_bands: 0,
            glide: glide::Glide::REST,
        }
    }

    pub fn set_band(&mut self, index: usize, fs: f64, mode: EqMode, freq_hz: f64, q: f64, gain_db: f64) {
        if index < MAX_EQ_BANDS {
            self.finish_glide();
            self.bands[index].set_params(fs, mode, freq_hz, q, gain_db);
            if mode != EqMode::Bypass && index + 1 > self.active_bands {
                self.active_bands = index + 1;
            }
        }
    }

    pub fn configure_bands(&mut self, fs: f64, eq_bands: &[EqBand]) -> usize {
        if !fs.is_finite() {
            return self.active_bands;
        }
        self.finish_glide();
        let mut idx = 0usize;
        for b in eq_bands {
            if !b.enabled || b.mode == EqMode::Bypass || !all_finite(&[b.freq_hz, b.q, b.gain_db]) {
                continue;
            }
            match b.mode {
                EqMode::Lowpass | EqMode::Highpass => match b.family {
                    FilterFamily::Butterworth | FilterFamily::Matched => {
                        let sections = b.order.sos_count();
                        for k in 0..sections {
                            if idx >= MAX_EQ_BANDS {
                                break;
                            }
                            let q_k = if sections == 1 { b.q } else { b.order.butterworth_q(k) };
                            self.bands[idx].set_params(fs, b.mode, b.freq_hz, q_k, 0.0);
                            idx += 1;
                        }
                    }
                    FilterFamily::LinkwitzRiley => {
                        let half_order = match b.order {
                            FilterOrder::Order2 | FilterOrder::Order4 => FilterOrder::Order2,
                            FilterOrder::Order6 | FilterOrder::Order8 => FilterOrder::Order4,
                            FilterOrder::Order10 | FilterOrder::Order12 => FilterOrder::Order6,
                        };
                        let half_sos = half_order.sos_count();
                        for _pass in 0..2 {
                            for k in 0..half_sos {
                                if idx >= MAX_EQ_BANDS {
                                    break;
                                }
                                let q_k = half_order.butterworth_q(k);
                                self.bands[idx].set_params(fs, b.mode, b.freq_hz, q_k, 0.0);
                                idx += 1;
                            }
                        }
                    }
                    FilterFamily::Bessel => {
                        let bessel_ord = match b.order {
                            FilterOrder::Order2 => FilterOrder::Order2,
                            FilterOrder::Order4 => FilterOrder::Order4,
                            _ => FilterOrder::Order6,
                        };
                        let sections = bessel_ord.sos_count();
                        // Prewarp once at the cutoff, then place every section relative to it;
                        // warping each section on its own moves the -3 dB point near Nyquist.
                        let fs_c = fs.max(8_000.0);
                        let warped = libm::tan(PI * b.freq_hz.clamp(10.0, fs_c * 0.49) / fs_c);
                        for k in 0..sections {
                            if idx >= MAX_EQ_BANDS {
                                break;
                            }
                            let (f_scale, q_k) = bessel_ord.bessel_section(k);
                            let warped_k = if b.mode == EqMode::Lowpass {
                                warped * f_scale
                            } else {
                                warped / f_scale
                            };
                            let fc_k = libm::atan(warped_k) * fs_c / PI;
                            self.bands[idx].set_params(fs, b.mode, fc_k, q_k, 0.0);
                            idx += 1;
                        }
                    }
                },
                _ => {
                    if idx < MAX_EQ_BANDS {
                        let section = &mut self.bands[idx];
                        if b.family == FilterFamily::Matched {
                            section.set_matched(fs, b.mode, b.freq_hz, b.q, b.gain_db);
                        } else {
                            section.set_params(fs, b.mode, b.freq_hz, b.q, b.gain_db);
                        }
                        idx += 1;
                    }
                }
            }
        }
        for s in &mut self.bands[idx..MAX_EQ_BANDS] {
            s.set_params(fs, EqMode::Bypass, 1000.0, 0.707, 0.0);
        }
        self.active_bands = idx;
        idx
    }

    /// Takes over the filters of a bank designed elsewhere (off the audio thread) and keeps the
    /// signal history, so that a band can be moved while audio runs.
    pub fn copy_coefficients_from(&mut self, design: &ParametricEqBank) {
        for (i, (mine, new)) in self.bands.iter_mut().zip(&design.bands).enumerate() {
            (mine.mode, mine.b0, mine.b1, mine.b2, mine.a1, mine.a2) =
                (new.mode, new.b0, new.b1, new.b2, new.a1, new.a2);
            // A section that was not running holds history from some earlier use.
            if i >= self.active_bands {
                mine.reset();
            }
        }
        self.active_bands = design.active_bands;
        self.glide.stop();
    }

    pub fn combined_response_at(&self, fs: f64, f_hz: f64) -> (f64, f64) {
        let mut re = 1.0f64;
        let mut im = 0.0f64;
        for s in &self.bands[..self.active_bands] {
            let (sr, si) = s.response_at(fs, f_hz);
            let nr = re * sr - im * si;
            let ni = re * si + im * sr;
            re = nr;
            im = ni;
        }
        (re, im)
    }

    pub fn combined_magnitude_at(&self, fs: f64, f_hz: f64) -> f64 {
        let (re, im) = self.combined_response_at(fs, f_hz);
        libm::sqrt((re * re + im * im).max(0.0))
    }

    #[inline]
    pub const fn active_sections(&self) -> usize {
        self.active_bands
    }

    pub fn reset(&mut self) {
        self.finish_glide();
        for b in &mut self.bands {
            b.reset();
        }
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        for b in &mut self.bands[..self.active_bands] {
            b.process_in_place(left, right);
        }
    }
}

impl ParametricEqBank {
    /// The bank has no scalar controls: it takes whole designs.
    pub const PARAMS: &'static [Param] = &[];
}

impl DspModule for ParametricEqBank {
    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.process_in_place(left, right);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}
