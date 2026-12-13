// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Off-thread GraphicEQ / AutoEq parser and minimum-phase FIR generator powered by `timeless-fft`.

use timeless_fft::Rfft;

#[derive(Clone, Copy, Debug)]
pub struct EqNode {
    pub freq_hz: f32,
    pub gain_db: f32,
}

pub fn parse_graphic_eq(input: &str) -> Vec<EqNode> {
    let body = input.find(':').map(|i| &input[i + 1..]).unwrap_or(input);
    let mut vals = Vec::new();
    for tok in body.split(|c: char| c.is_whitespace() || c == ';' || c == ',') {
        if let Ok(v) = tok.parse::<f32>()
            && v.is_finite()
        {
            vals.push(v);
        }
    }
    let mut nodes: Vec<EqNode> = vals
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| EqNode {
            freq_hz: p[0].max(0.0),
            gain_db: p[1].clamp(-64.0, 64.0),
        })
        .collect();
    nodes.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
    let mut dedup: Vec<EqNode> = Vec::with_capacity(nodes.len());
    for n in nodes {
        if let Some(last) = dedup.last_mut()
            && (last.freq_hz - n.freq_hz).abs() < 1e-6
        {
            last.gain_db = n.gain_db;
            continue;
        }
        dedup.push(n);
    }
    dedup
}

pub fn design_minimum_phase_fir(fs: f32, ir_len: usize, nodes: &[EqNode]) -> Vec<f32> {
    // Eight times the response keeps the folded cepstrum from aliasing onto itself.
    let fft_len = (ir_len.max(1) * 8).next_power_of_two().clamp(512, 32768);
    let mut fft = Rfft::<f64>::try_new(fft_len.trailing_zeros() as usize).expect("order 9..=15 is supported");
    let (half, bins) = (fft_len / 2, fft_len / 2 + 1);
    let log_floor = libm::log(1e-5);

    let mut re = vec![0.0f64; bins];
    let mut im = vec![0.0f64; bins];
    for (k, r) in re.iter_mut().enumerate() {
        let freq = k as f64 * f64::from(fs) / fft_len as f64;
        let db = f64::from(interp_log_db(nodes, freq as f32));
        // ln(10^(dB/20)), floored at -100 dB.
        *r = (db * core::f64::consts::LN_10 / 20.0).max(log_floor);
    }

    let mut cepstrum = vec![0.0f64; fft_len];
    fft.try_backward_soa_normalized(&re, &im, &mut cepstrum)
        .expect("buffers sized from the plan");
    // Fold the anticausal half onto the causal one.
    for v in &mut cepstrum[1..half] {
        *v *= 2.0;
    }
    cepstrum[half + 1..].fill(0.0);

    fft.try_forward_soa(&cepstrum, &mut re, &mut im)
        .expect("buffers sized from the plan");
    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
        let magnitude = libm::exp(*r);
        let (s, c) = libm::sincos(*i);
        (*r, *i) = (magnitude * c, magnitude * s);
    }
    im[0] = 0.0;
    im[bins - 1] = 0.0;

    let mut ir = vec![0.0f64; fft_len];
    fft.try_backward_soa_normalized(&re, &im, &mut ir)
        .expect("buffers sized from the plan");
    let len = ir_len.min(half);
    // A half-Hann over the last quarter: truncating at full height would ripple the magnitude.
    let taper = len / 4;
    for (j, v) in ir[len - taper..len].iter_mut().enumerate() {
        *v *= 0.5 + 0.5 * libm::cos(core::f64::consts::PI * (j + 1) as f64 / (taper + 1) as f64);
    }
    ir[..len].iter().map(|&v| v as f32).collect()
}

fn interp_log_db(nodes: &[EqNode], freq: f32) -> f32 {
    if nodes.is_empty() {
        return 0.0;
    }
    if nodes.len() == 1 || freq <= nodes[0].freq_hz {
        return nodes[0].gain_db;
    }
    let last = nodes[nodes.len() - 1];
    if freq >= last.freq_hz {
        return last.gain_db;
    }
    let pos = nodes.partition_point(|n| n.freq_hz < freq).clamp(1, nodes.len() - 1);
    let a = nodes[pos - 1];
    let b = nodes[pos];
    let la = if a.freq_hz < 2.0 {
        a.freq_hz
    } else {
        libm::logf(a.freq_hz)
    };
    let lb = if b.freq_hz < 2.0 {
        b.freq_hz
    } else {
        libm::logf(b.freq_hz)
    };
    let lf = if freq < 2.0 { freq } else { libm::logf(freq) };
    let denom = lb - la;
    if denom.abs() < 1e-9 {
        return a.gain_db;
    }
    let t = ((lf - la) / denom).clamp(0.0, 1.0);
    a.gain_db + t * (b.gain_db - a.gain_db)
}
