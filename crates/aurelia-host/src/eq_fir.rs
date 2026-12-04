// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa / sm-fir-compiler (Type-I WLS Householder QR & Arbitrary Phase policy, GPL-3.0-or-later)
// SPDX-FileCopyrightText: 2016-2026 Dan Casarin / KFR (Kaiser Bessel I_0 window foundation, GPL-2.0-or-later)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! **AureliaEq** FIR Synthesis Engine (`#![forbid(unsafe_code)]`):
//! Type-I WLS Householder QR, Power/Fractional Kaiser window, analytically-sized `f64` DHT,
//! Arbitrary Phase synthesis (group-delay blend), and Orchard-Willson / Cholesky Spectral
//! Factorization.

use core::f64::consts::PI;
use std::fmt;

use aurelia_core::eq::{EqBand, ParametricEqBank};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqPhaseMode {
    ZeroLatencyIir,
    LinearPhaseFir,
    MinimumPhaseFir,
    ArbitraryPhaseFir,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirWindow {
    pub beta: f64,
    pub gamma: f64,
}

impl FirWindow {
    pub fn kaiser_from_attenuation_db(atten_db: f64) -> Self {
        let a = atten_db.max(21.0);
        let beta = if a > 50.0 {
            0.1102 * (a - 8.7)
        } else {
            0.5842 * libm::pow(a - 21.0, 0.4) + 0.07886 * (a - 21.0)
        };
        Self { beta, gamma: 1.0 }
    }

    pub fn power_kaiser(beta: f64, gamma: f64) -> Self {
        Self {
            beta: beta.clamp(0.0, 20.0),
            gamma: gamma.clamp(0.25, 4.0),
        }
    }

    #[inline]
    pub fn eval(self, u: f64) -> f64 {
        let u = u.clamp(-1.0, 1.0);
        let arg = self.beta * libm::sqrt((1.0 - u * u).max(0.0));
        let base = (bessel_i0(arg) / bessel_i0(self.beta)).clamp(0.0, 1.0);
        if (self.gamma - 1.0).abs() < 1e-12 {
            base
        } else {
            libm::pow(base, self.gamma)
        }
    }
}

fn bessel_i0(x: f64) -> f64 {
    let half_x = 0.5 * x;
    let half_x2 = half_x * half_x;
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    for k in 1..48 {
        let kf = k as f64;
        term *= half_x2 / (kf * kf);
        sum += term;
        if term < sum * 1e-16 {
            break;
        }
    }
    sum
}

fn fft_radix2_f64(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / (len as f64);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for k in 0..n {
            re[k] *= inv_n;
            im[k] *= inv_n;
        }
    }
}

#[inline]
pub fn analytical_dht_fft_len(ir_len: usize) -> usize {
    (ir_len.saturating_mul(8))
        .next_power_of_two()
        .clamp(512, 32768)
}

/// Window for responses whose energy is not centred in the IR: flat over the first three
/// quarters of the way from the main energy (`r = 0`) to an edge (`r = 1`), tapered after.
fn edge_taper(window: FirWindow, r: f64) -> f64 {
    window.eval(((r - 0.75) / 0.25).clamp(0.0, 1.0))
}

const QR_DIAG_RATIO_LIMIT: f64 = 1e-12;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WlsError {
    InvalidInput(String),
    Underdetermined,
    RankDeficient(String),
    ResourceLimitExceeded(String),
    NumericalFailure(String),
}

impl fmt::Display for WlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid WLS input: {msg}"),
            Self::Underdetermined => write!(f, "underdetermined WLS system: grid < basis columns"),
            Self::RankDeficient(msg) => write!(f, "rank-deficient WLS matrix: {msg}"),
            Self::ResourceLimitExceeded(msg) => write!(f, "WLS resource limit exceeded: {msg}"),
            Self::NumericalFailure(msg) => write!(f, "WLS numerical failure: {msg}"),
        }
    }
}

impl std::error::Error for WlsError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WlsResourceEstimate {
    pub grid_points: usize,
    pub taps: usize,
    pub half_cols: usize,
    pub total_bytes: u64,
    pub estimated_flops: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WlsSolution {
    pub coefficients: Vec<f64>,
    pub weighted_rms_residual: f64,
    pub qr_diag_ratio: f64,
    pub estimate: WlsResourceEstimate,
}

pub fn estimate_wls_resources(grid_points: usize, taps: usize) -> Option<WlsResourceEstimate> {
    if taps < 3 || taps % 2 == 0 || grid_points == 0 {
        return None;
    }
    let half_cols = (taps - 1) / 2 + 1;
    let matrix_elems = (grid_points as u128).checked_mul(half_cols as u128)?;
    let matrix_bytes = matrix_elems.checked_mul(8)?;
    let vector_bytes = (grid_points as u128)
        .checked_mul(4)?
        .checked_add(half_cols as u128)?
        .checked_add(taps as u128)?
        .checked_mul(8)?;
    let total_bytes = matrix_bytes.checked_add(vector_bytes)?;
    let p = half_cols as u128;
    let k = grid_points as u128;
    let qr_core = if k >= p {
        2u128
            .checked_mul(p.checked_mul(p)?)?
            .checked_mul(k.saturating_sub(p / 3).max(1))?
    } else {
        0
    };
    let estimated_flops = qr_core.saturating_add(matrix_elems.saturating_mul(24));
    Some(WlsResourceEstimate {
        grid_points,
        taps,
        half_cols,
        total_bytes: u64::try_from(total_bytes).ok()?,
        estimated_flops: u64::try_from(estimated_flops).ok()?,
    })
}

pub fn fit_wls_type1_qr(
    omega: &[f64],
    desired: &[f64],
    sqrt_w: &[f64],
    taps: usize,
    max_bytes_allowed: Option<f64>,
    max_flops_allowed: Option<f64>,
) -> Result<WlsSolution, WlsError> {
    if taps < 3 || taps % 2 == 0 {
        return Err(WlsError::InvalidInput("taps must be odd >= 3".to_owned()));
    }
    let rows = omega.len();
    if rows == 0 || desired.len() != rows || sqrt_w.len() != rows {
        return Err(WlsError::InvalidInput("mismatched input lengths".to_owned()));
    }
    if omega.iter().chain(desired).chain(sqrt_w).any(|v| !v.is_finite()) {
        return Err(WlsError::InvalidInput(
            "omega, desired, and sqrt_w must be finite".to_owned(),
        ));
    }
    if sqrt_w.iter().any(|&w| w < 0.0) {
        return Err(WlsError::InvalidInput(
            "sqrt_w weights must be non-negative".to_owned(),
        ));
    }
    let m = (taps - 1) / 2;
    let cols = m + 1;
    if rows < cols {
        return Err(WlsError::Underdetermined);
    }
    let est = estimate_wls_resources(rows, taps)
        .ok_or_else(|| WlsError::ResourceLimitExceeded("estimate overflow".to_owned()))?;
    if let Some(lim) = max_bytes_allowed
        && (!(lim.is_finite() && lim > 0.0) || (est.total_bytes as f64) > lim)
    {
        return Err(WlsError::ResourceLimitExceeded(format!(
            "{} bytes > {:.0}",
            est.total_bytes, lim
        )));
    }
    if let Some(lim) = max_flops_allowed
        && (!(lim.is_finite() && lim > 0.0) || (est.estimated_flops as f64) > lim)
    {
        return Err(WlsError::ResourceLimitExceeded(format!(
            "{} FLOPs > {:.0}",
            est.estimated_flops, lim
        )));
    }

    let mut a = vec![0.0_f64; rows * cols];
    for row in 0..rows {
        let sw = sqrt_w[row];
        let w = omega[row];
        a[row] = sw;
        for col in 1..cols {
            a[col * rows + row] = sw * 2.0 * ((col as f64) * w).cos();
        }
    }
    let mut rhs: Vec<f64> = desired.iter().zip(sqrt_w).map(|(&d, &sw)| d * sw).collect();

    for k in 0..cols {
        let col_off = k * rows;
        let mut norm_sq = 0.0_f64;
        for row in k..rows {
            let v = a[col_off + row];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(WlsError::RankDeficient(format!("zero norm at col {k}")));
        }
        let alpha = a[col_off + k];
        let r_diag = if alpha >= 0.0 { -norm } else { norm };
        let v0 = alpha - r_diag;
        a[col_off + k] = v0;
        let v_norm_sq = norm_sq - alpha * alpha + v0 * v0;
        if !(v_norm_sq.is_finite() && v_norm_sq > 0.0) {
            return Err(WlsError::NumericalFailure(format!("degenerate reflector at {k}")));
        }
        let beta = 2.0 / v_norm_sq;
        for j in (k + 1)..cols {
            let j_off = j * rows;
            let mut dot = 0.0_f64;
            for row in k..rows {
                dot += a[col_off + row] * a[j_off + row];
            }
            let scale = beta * dot;
            for row in k..rows {
                a[j_off + row] -= scale * a[col_off + row];
            }
        }
        let mut rhs_dot = 0.0_f64;
        for row in k..rows {
            rhs_dot += a[col_off + row] * rhs[row];
        }
        let rhs_scale = beta * rhs_dot;
        for row in k..rows {
            rhs[row] -= rhs_scale * a[col_off + row];
        }
        a[col_off + k] = r_diag;
    }

    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for k in 0..cols {
        let d = a[k * rows + k].abs();
        if !d.is_finite() {
            return Err(WlsError::NumericalFailure(
                "non-finite diagonal after QR".to_owned(),
            ));
        }
        max_diag = max_diag.max(d);
        min_diag = min_diag.min(d);
    }
    let qr_diag_ratio = if max_diag > 0.0 { min_diag / max_diag } else { 0.0 };
    if max_diag <= 0.0 || qr_diag_ratio < QR_DIAG_RATIO_LIMIT {
        return Err(WlsError::RankDeficient(format!("ratio {qr_diag_ratio:.3e}")));
    }

    let mut h_half = vec![0.0_f64; cols];
    for i in (0..cols).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..cols {
            sum -= a[j * rows + i] * h_half[j];
        }
        h_half[i] = sum / a[i * rows + i];
        if !h_half[i].is_finite() {
            return Err(WlsError::NumericalFailure(
                "non-finite tap during back-substitution".to_owned(),
            ));
        }
    }

    let residual_sq: f64 = rhs[cols..rows].iter().map(|&r| r * r).sum();
    let weighted_rms_residual = (residual_sq / (rows as f64)).sqrt();

    let mut coefficients = vec![0.0_f64; taps];
    coefficients[m] = h_half[0];
    for k in 1..=m {
        coefficients[m - k] = h_half[k];
        coefficients[m + k] = h_half[k];
    }
    Ok(WlsSolution {
        coefficients,
        weighted_rms_residual,
        qr_diag_ratio,
        estimate: est,
    })
}

pub fn design_eq_wls_fir(fs: f64, bands: &[EqBand], taps: usize) -> Result<Vec<f32>, WlsError> {
    let taps = taps.clamp(15, 511) | 1;
    let grid = (taps * 4).max(257);
    let mut bank = ParametricEqBank::new();
    bank.configure_bands(fs, bands);

    let mut omega = Vec::with_capacity(grid);
    let mut desired = Vec::with_capacity(grid);
    let mut sqrt_w = Vec::with_capacity(grid);
    for i in 0..grid {
        let w = PI * (i as f64) / ((grid - 1) as f64);
        let f_hz = w * fs / (2.0 * PI);
        let mag = bank.combined_magnitude_at(fs, f_hz);
        omega.push(w);
        desired.push(mag);
        let weight = if mag < 0.05 { 2.0 } else { 1.0 };
        sqrt_w.push(weight);
    }
    let sol = fit_wls_type1_qr(&omega, &desired, &sqrt_w, taps, Some(64e6), None)?;
    Ok(sol.coefficients.into_iter().map(|v| v as f32).collect())
}

pub fn design_eq_linear_phase_fir(
    fs: f64,
    bands: &[EqBand],
    ir_len: usize,
    window: FirWindow,
) -> Vec<f32> {
    let ir_len = ir_len.clamp(65, 16383) | 1;
    let fft_len = (ir_len * 2).next_power_of_two().clamp(256, 32768);
    let mut bank = ParametricEqBank::new();
    bank.configure_bands(fs, bands);

    let mut re = vec![0.0_f64; fft_len];
    let mut im = vec![0.0_f64; fft_len];
    let half_fft = fft_len / 2;
    for k in 0..=half_fft {
        let f_hz = (k as f64) * fs / (fft_len as f64);
        let mag = bank.combined_magnitude_at(fs, f_hz);
        re[k] = mag;
        if k > 0 && k < half_fft {
            re[fft_len - k] = mag;
        }
    }
    fft_radix2_f64(&mut re, &mut im, true);

    let half = (ir_len - 1) / 2;
    let mut ir = vec![0.0_f32; ir_len];
    ir[half] = re[0] as f32;
    for k in 1..=half {
        let u = (k as f64) / (half as f64);
        let val = (re[k] * window.eval(u)) as f32;
        ir[half + k] = val;
        ir[half - k] = val;
    }
    ir
}

fn compute_f64_dht_spectrum(fs: f64, bands: &[EqBand], fft_len: usize) -> (Vec<f64>, Vec<f64>) {
    let mut bank = ParametricEqBank::new();
    bank.configure_bands(fs, bands);

    let half_fft = fft_len / 2;
    let floor = 1e-7_f64;
    let mut re = vec![0.0_f64; fft_len];
    let mut im = vec![0.0_f64; fft_len];
    let mut mags = vec![0.0_f64; half_fft + 1];

    for k in 0..=half_fft {
        let f_hz = (k as f64) * fs / (fft_len as f64);
        let m = bank.combined_magnitude_at(fs, f_hz);
        mags[k] = m;
        let lm = m.max(floor).ln();
        re[k] = lm;
        if k > 0 && k < half_fft {
            re[fft_len - k] = lm;
        }
    }

    fft_radix2_f64(&mut re, &mut im, true);
    for v in &mut re[1..half_fft] {
        *v *= 2.0;
    }
    for v in &mut re[half_fft + 1..fft_len] {
        *v = 0.0;
    }
    im.fill(0.0);

    fft_radix2_f64(&mut re, &mut im, false);
    let mut phi_min = vec![0.0_f64; half_fft + 1];
    for k in 1..half_fft {
        phi_min[k] = im[k];
    }
    (mags, phi_min)
}

pub fn design_eq_minimum_phase_fir(
    fs: f64,
    bands: &[EqBand],
    ir_len: usize,
    window: FirWindow,
) -> Vec<f32> {
    let ir_len = ir_len.clamp(64, 4096);
    let fft_len = analytical_dht_fft_len(ir_len);
    let half_fft = fft_len / 2;
    let (mags, phi_min) = compute_f64_dht_spectrum(fs, bands, fft_len);

    let mut re = vec![0.0_f64; fft_len];
    let mut im = vec![0.0_f64; fft_len];
    re[0] = mags[0];
    re[half_fft] = mags[half_fft];
    for k in 1..half_fft {
        let (s, c) = phi_min[k].sin_cos();
        re[k] = mags[k] * c;
        im[k] = mags[k] * s;
        re[fft_len - k] = re[k];
        im[fft_len - k] = -im[k];
    }

    fft_radix2_f64(&mut re, &mut im, true);

    let denom = (ir_len - 1).max(1) as f64;
    let mut ir = vec![0.0_f32; ir_len];
    for (i, out) in ir.iter_mut().enumerate() {
        *out = (re[i] * edge_taper(window, (i as f64) / denom)) as f32;
    }
    ir
}

#[derive(Clone, Copy, Debug)]
pub struct ArbitraryPhaseSpec {
    pub split_hz: f64,
    pub transition_octaves: f64,
    pub linear_delay_samples: f64,
}

impl ArbitraryPhaseSpec {
    pub fn low_min_high_linear(ir_len: usize, split_hz: f64) -> Self {
        Self {
            split_hz: split_hz.clamp(20.0, 4000.0),
            transition_octaves: 1.0,
            linear_delay_samples: ((ir_len.saturating_sub(1)) as f64) * 0.5,
        }
    }
}

pub fn design_eq_arbitrary_phase_fir(
    fs: f64,
    bands: &[EqBand],
    ir_len: usize,
    spec: ArbitraryPhaseSpec,
    excess_phase_rad: Option<&dyn Fn(f64) -> f64>,
    window: FirWindow,
) -> Vec<f32> {
    let ir_len = ir_len.clamp(65, 4096) | 1;
    let fft_len = analytical_dht_fft_len(ir_len);
    let half_fft = fft_len / 2;
    let (mags, phi_min) = compute_f64_dht_spectrum(fs, bands, fft_len);

    let log_split = spec.split_hz.max(1.0).log2();
    let half_bw = (spec.transition_octaves.max(0.1)) * 0.5;
    let tau = spec.linear_delay_samples.clamp(0.0, (ir_len - 1) as f64);
    let alpha: Vec<f64> = (0..=half_fft)
        .map(|k| {
            let f_hz = (k as f64) * fs / (fft_len as f64);
            let x = ((f_hz.max(1.0).log2() - log_split) / half_bw).clamp(-1.0, 1.0);
            0.5 * (1.0 + (PI * 0.5 * x).sin())
        })
        .collect();

    // Blend group delay, not phase (the sm-fir-compiler Arbitrary Phase definition):
    // integrate (1 - alpha) * d(phi_min) down from Nyquist. Blending phase directly adds a
    // spurious phi_min * d(alpha)/dw delay across the transition.
    let mut phi_blend = vec![0.0_f64; half_fft + 1];
    for k in (0..half_fft).rev() {
        let weight = 1.0 - 0.5 * (alpha[k] + alpha[k + 1]);
        phi_blend[k] = phi_blend[k + 1] - weight * (phi_min[k + 1] - phi_min[k]);
    }
    // A real FIR needs a multiple of pi at DC; the correction is a constant delay <= 0.5 sample.
    let excess_dc = phi_blend[0] - PI * (phi_blend[0] / PI).round();
    for (k, phi) in phi_blend.iter_mut().enumerate() {
        *phi -= excess_dc * (1.0 - (k as f64) / (half_fft as f64));
    }

    let mut re = vec![0.0_f64; fft_len];
    let mut im = vec![0.0_f64; fft_len];
    re[0] = mags[0] * phi_blend[0].cos();
    re[half_fft] = mags[half_fft] * (if (tau.round() as usize) % 2 == 0 { 1.0 } else { -1.0 });

    for k in 1..half_fft {
        let f_hz = (k as f64) * fs / (fft_len as f64);
        let w = 2.0 * PI * f_hz / fs;
        let extra = excess_phase_rad.map_or(0.0, |f| f(f_hz));
        let phi_causal = -w * tau + phi_blend[k] + extra;
        let (s, c) = phi_causal.sin_cos();
        re[k] = mags[k] * c;
        im[k] = mags[k] * s;
        re[fft_len - k] = re[k];
        im[fft_len - k] = -im[k];
    }

    fft_radix2_f64(&mut re, &mut im, true);

    let mut ir = vec![0.0_f32; ir_len];
    for (i, out) in ir.iter_mut().enumerate() {
        let offset = (i as f64) - tau;
        let span = if offset < 0.0 { tau } else { (ir_len - 1) as f64 - tau };
        *out = (re[i] * edge_taper(window, offset.abs() / span.max(1.0))) as f32;
    }
    ir
}

fn solve_linear_system(a: &mut [f64], b: &mut [f64], n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = row;
            }
        }
        if piv_val < 1e-15 || !piv_val.is_finite() {
            return None;
        }
        if piv_row != col {
            for c in col..n {
                a.swap(col * n + c, piv_row * n + c);
            }
            b.swap(col, piv_row);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            a[row * n + col] = 0.0;
            for c in (col + 1)..n {
                a[row * n + c] -= factor * a[col * n + c];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * x[j];
        }
        x[i] = s / a[i * n + i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

pub fn spectral_factorize_minphase(r: &[f64], max_iters: usize) -> Option<(Vec<f64>, f64)> {
    let n = r.len();
    if n == 0 || r[0] <= 0.0 {
        return None;
    }

    let mut l_mat = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = r[i - j];
            for k in 0..j {
                sum -= l_mat[i * n + k] * l_mat[j * n + k];
            }
            if i == j {
                if sum <= 0.0 {
                    return None;
                }
                l_mat[i * n + j] = sum.sqrt();
            } else {
                l_mat[i * n + j] = sum / l_mat[j * n + j];
            }
        }
    }
    let mut h = vec![0.0_f64; n];
    for k in 0..n {
        h[k] = l_mat[(n - 1) * n + (n - 1 - k)];
    }

    let mut jac = vec![0.0_f64; n * n];
    let mut res = vec![0.0_f64; n];
    let mut max_err = f64::INFINITY;

    for _iter in 0..max_iters.max(1) {
        max_err = 0.0;
        for k in 0..n {
            let mut acc = 0.0;
            for j in 0..(n - k) {
                acc += h[j] * h[j + k];
            }
            let e = r[k] - acc;
            res[k] = e;
            max_err = max_err.max(e.abs());
        }
        if max_err < 1e-13 * r[0] {
            break;
        }
        jac.fill(0.0);
        for k in 0..n {
            for m in 0..n {
                let mut val = 0.0;
                if m + k < n {
                    val += h[m + k];
                }
                if m >= k {
                    val += h[m - k];
                }
                jac[k * n + m] = val;
            }
        }
        let delta = solve_linear_system(&mut jac, &mut res, n)?;
        for m in 0..n {
            h[m] += delta[m];
        }
    }

    if h[0] < 0.0 {
        for v in &mut h {
            *v = -*v;
        }
    }
    Some((h, max_err))
}
