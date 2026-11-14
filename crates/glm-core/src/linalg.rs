//! Small dense linear algebra for the p x p normal equations (p is a few hundred).

/// In-place Cholesky of a symmetric matrix (row-major, only upper triangle read) with
/// sequential alias detection: a column whose residual diagonal falls below
/// `tol * original_diag` is marked aliased and excluded (like R's LINPACK dqrdc2 rule:
/// later columns that are linear combinations of earlier ones are dropped).
///
/// On return `a` holds U (upper) with A = U^T U on the non-aliased columns.
/// If `aliased` is pre-populated with `true` entries, those columns are forced out.
pub fn cholesky_alias(a: &mut [f64], p: usize, tol: f64, aliased: &mut [bool]) {
    for k in 0..p {
        if aliased[k] {
            continue;
        }
        let orig = a[k * p + k];
        let mut d = orig;
        for i in 0..k {
            if !aliased[i] {
                let u = a[i * p + k];
                d -= u * u;
            }
        }
        if !(orig > 0.0) || d <= tol * orig {
            aliased[k] = true;
            continue;
        }
        let dk = d.sqrt();
        a[k * p + k] = dk;
        for j in (k + 1)..p {
            if aliased[j] {
                continue;
            }
            let mut s = a[k * p + j];
            for i in 0..k {
                if !aliased[i] {
                    s -= a[i * p + k] * a[i * p + j];
                }
            }
            a[k * p + j] = s / dk;
        }
    }
}

/// Solve U^T U x = b in place on the non-aliased columns; aliased entries set to 0.
pub fn chol_solve(u: &[f64], p: usize, aliased: &[bool], b: &mut [f64]) {
    // forward: U^T y = b
    for k in 0..p {
        if aliased[k] {
            b[k] = 0.0;
            continue;
        }
        let mut s = b[k];
        for i in 0..k {
            if !aliased[i] {
                s -= u[i * p + k] * b[i];
            }
        }
        b[k] = s / u[k * p + k];
    }
    // backward: U x = y
    for k in (0..p).rev() {
        if aliased[k] {
            continue;
        }
        let mut s = b[k];
        for j in (k + 1)..p {
            if !aliased[j] {
                s -= u[k * p + j] * b[j];
            }
        }
        b[k] = s / u[k * p + k];
    }
}

/// diag((U^T U)^{-1}) for non-aliased columns (NaN for aliased).
pub fn chol_inv_diag(u: &[f64], p: usize, aliased: &[bool]) -> Vec<f64> {
    // Inverse of U (upper), then diag(Uinv Uinv^T) = row sums of squares of Uinv.
    let mut inv = vec![0.0; p * p];
    for k in 0..p {
        if aliased[k] {
            continue;
        }
        inv[k * p + k] = 1.0 / u[k * p + k];
        for j in (k + 1)..p {
            if aliased[j] {
                continue;
            }
            let mut s = 0.0;
            for i in k..j {
                if !aliased[i] {
                    s += inv[k * p + i] * u[i * p + j];
                }
            }
            inv[k * p + j] = -s / u[j * p + j];
        }
    }
    (0..p)
        .map(|k| {
            if aliased[k] {
                f64::NAN
            } else {
                (k..p).filter(|&j| !aliased[j]).map(|j| inv[k * p + j].powi(2)).sum()
            }
        })
        .collect()
}
