// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Off-thread GraphicEQ / AutoEq parser and minimum-phase FIR generator powered by `rtfft`.

use rtfft::{Backend, FftSize, RtFftPlan};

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
    let fft_len = (ir_len * 2).next_power_of_two().clamp(128, 16384);
    let size = FftSize::from_len(fft_len).expect("clamped to a supported power of two");
    let plan = RtFftPlan::with_backend(size, Backend::auto_tuned());
    let bins = plan.bins();
    let mut scratch = vec![0.0f32; plan.scratch_len()];

    let threshold = libm::powf(10.0, -5.0);
    let log_thresh = libm::logf(threshold);

    let mut re = vec![0.0f32; bins];
    let mut im = vec![0.0f32; bins];
    for (k, r) in re.iter_mut().enumerate() {
        let freq = (k as f32) * fs / (fft_len as f32);
        let db = interp_log_db(nodes, freq);
        let lin = libm::powf(10.0, db * 0.05);
        *r = if lin < threshold {
            log_thresh
        } else {
            libm::logf(lin)
        };
    }

    let mut cepstrum = vec![0.0f32; fft_len];
    plan.inverse(&re, &im, &mut cepstrum, &mut scratch)
        .expect("buffers sized from the plan");

    let half = fft_len / 2;
    for v in &mut cepstrum[1..half] {
        *v *= 2.0;
    }
    for v in &mut cepstrum[half + 1..fft_len] {
        *v = 0.0;
    }

    plan.forward(&cepstrum, &mut re, &mut im, &mut scratch)
        .expect("buffers sized from the plan");
    for k in 0..bins {
        let er = libm::expf(re[k]);
        let (s, c) = libm::sincosf(im[k]);
        re[k] = er * c;
        im[k] = er * s;
    }
    im[0] = 0.0;
    im[bins - 1] = 0.0;

    let mut ir = vec![0.0f32; fft_len];
    plan.inverse(&re, &im, &mut ir, &mut scratch)
        .expect("buffers sized from the plan");
    ir.truncate(ir_len.min(half));
    ir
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
    let pos = nodes
        .partition_point(|n| n.freq_hz < freq)
        .clamp(1, nodes.len() - 1);
    let a = nodes[pos - 1];
    let b = nodes[pos];
    let la = if a.freq_hz < 2.0 { a.freq_hz } else { libm::logf(a.freq_hz) };
    let lb = if b.freq_hz < 2.0 { b.freq_hz } else { libm::logf(b.freq_hz) };
    let lf = if freq < 2.0 { freq } else { libm::logf(freq) };
    let denom = lb - la;
    if denom.abs() < 1e-9 {
        return a.gain_db;
    }
    let t = ((lf - la) / denom).clamp(0.0, 1.0);
    a.gain_db + t * (b.gain_db - a.gain_db)
}
