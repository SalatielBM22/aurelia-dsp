// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Type-I linear-phase FIR by weighted least squares, solved with Householder QR.

use core::f64::consts::PI;
use std::fmt;

use aurelia_core::eq::{EqBand, ParametricEqBank};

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
    if taps < 3 || taps.is_multiple_of(2) || grid_points == 0 {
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
    if taps < 3 || taps.is_multiple_of(2) {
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
        return Err(WlsError::InvalidInput("sqrt_w weights must be non-negative".to_owned()));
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
            return Err(WlsError::NumericalFailure("non-finite diagonal after QR".to_owned()));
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
