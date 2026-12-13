// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Minimum-phase spectral factorization of an autocorrelation (Orchard-Willson Newton).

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

/// Minimum-phase `h` whose autocorrelation is `r[0..n]`, by Newton iteration on the
/// Orchard-Willson equations. Returns `h` and its worst residual, or `None` when `r` has no real
/// factor or `max_iters` was too few.
pub fn spectral_factorize_minphase(r: &[f64], max_iters: usize) -> Option<(Vec<f64>, f64)> {
    let n = r.len();
    if n == 0 || !r.iter().all(|v| v.is_finite()) || r[0] <= 0.0 {
        return None;
    }

    // Wilson (1969): from a minimum-phase start every Newton iterate stays minimum phase. A
    // Cholesky row of the n x n Toeplitz matrix is not such a start for every `r`.
    let mut h = vec![0.0_f64; n];
    h[0] = r[0].sqrt();

    let mut jac = vec![0.0_f64; n * n];
    let mut res = vec![0.0_f64; n];
    let mut iter = 0;

    loop {
        let mut max_err = 0.0_f64;
        for k in 0..n {
            let mut acc = 0.0;
            for j in 0..(n - k) {
                acc += h[j] * h[j + k];
            }
            let e = r[k] - acc;
            if !e.is_finite() {
                return None;
            }
            res[k] = e;
            max_err = max_err.max(e.abs());
        }
        if max_err < 1e-13 * r[0] || iter >= max_iters {
            return (max_err < 1e-9 * r[0]).then_some((h, max_err));
        }
        iter += 1;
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
}
