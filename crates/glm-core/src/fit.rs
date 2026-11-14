//! IRLS / Fisher scoring for GLMs whose design is an intercept plus one-hot factors.
//!
//! Each factor is stored as one u8 level code per row (row-major n x k). The design matrix
//! is never materialised: eta is a gather-sum of level coefficients, and X'WX is accumulated
//! by scatter-adding the working weight into the (active_col_a, active_col_b) cells.

use crate::family::{observed_weight, Family, Link};
use crate::linalg::{chol_inv_diag, chol_solve, cholesky_alias};
use rayon::prelude::*;
use std::time::Instant;

pub struct Data<'a> {
    /// Row-major level codes, length n * k.
    pub codes: &'a [u8],
    /// Number of levels of each factor (length k).
    pub n_levels: &'a [usize],
    pub y: &'a [f64],
    pub weight: Option<&'a [f64]>,
    pub offset: Option<&'a [f64]>,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub family: Family,
    pub link: Link,
    /// Base level per factor; None = level with the largest total weight.
    pub base_levels: Option<Vec<usize>>,
    pub tol: f64,
    pub max_iter: usize,
    pub alias_tol: f64,
    /// Rows per parallel work item.
    pub chunk_rows: usize,
}

impl Options {
    pub fn new(family: Family) -> Self {
        Options {
            family,
            link: family.canonical_link(),
            base_levels: None,
            tol: 1e-8,
            max_iter: 25,
            alias_tol: 1e-7,
            chunk_rows: 16_384,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FitResult {
    /// Coefficients per design column; col 0 is the intercept.
    pub coef: Vec<f64>,
    pub se: Vec<f64>,
    pub aliased: Vec<bool>,
    /// For each factor and level: design column index, or -1 for the base level.
    pub col_of_level: Vec<Vec<i64>>,
    pub base_levels: Vec<usize>,
    pub deviance: f64,
    pub pearson_chi2: f64,
    pub dispersion: f64,
    pub n_obs: usize,
    pub df_resid: f64,
    pub iterations: usize,
    pub converged: bool,
    pub timings: Timings,
}

#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub setup_s: f64,
    pub passes_s: f64,
    pub solve_s: f64,
    pub total_s: f64,
    pub n_passes: usize,
}

#[derive(Debug)]
pub enum GlmError {
    Shape(String),
    BadResponse(usize, f64),
    Diverged,
}

impl std::fmt::Display for GlmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GlmError::Shape(s) => write!(f, "shape error: {s}"),
            GlmError::BadResponse(i, y) => write!(f, "invalid response y[{i}] = {y} for family"),
            GlmError::Diverged => write!(f, "IRLS failed: non-finite deviance"),
        }
    }
}
impl std::error::Error for GlmError {}

/// Per-chunk accumulators of one data pass.
struct Acc {
    h: Vec<f64>, // upper triangle of X'WX, dense p x p row-major
    g: Vec<f64>, // X' W z-ish score: sum w * (y-mu)/V * dmu/deta * x
    dev: f64,
    pearson: f64,
}

impl Acc {
    fn new(p: usize, want_h: bool) -> Self {
        Acc { h: if want_h { vec![0.0; p * p] } else { Vec::new() }, g: vec![0.0; p], dev: 0.0, pearson: 0.0 }
    }
    fn merge(mut self, o: Acc) -> Acc {
        for (a, b) in self.h.iter_mut().zip(o.h.iter()) {
            *a += *b;
        }
        for (a, b) in self.g.iter_mut().zip(o.g.iter()) {
            *a += *b;
        }
        self.dev += o.dev;
        self.pearson += o.pearson;
        self
    }
}

struct Design {
    k: usize,
    p: usize,
    /// Flattened (factor, level) -> column, u16::MAX for base. Index = f * stride + level.
    col: Vec<u16>,
    stride: usize,
}

const NO_COL: u16 = u16::MAX;

impl Design {
    #[inline(always)]
    fn eta(&self, row: &[u8], beta_lvl: &[f64], icpt: f64) -> f64 {
        let mut e = icpt;
        for (f, &c) in row.iter().enumerate() {
            e += unsafe { *beta_lvl.get_unchecked(f * self.stride + c as usize) };
        }
        e
    }
}

/// One data pass at the current linear-predictor coefficients.
fn pass(
    d: &Data,
    des: &Design,
    beta_lvl: &[f64],
    icpt: f64,
    fam: Family,
    link: Link,
    want_h: bool,
    observed: bool,
    chunk_rows: usize,
) -> Acc {
    let k = des.k;
    let p = des.p;
    let n = d.y.len();
    let n_chunks = n.div_ceil(chunk_rows);
    (0..n_chunks)
        .into_par_iter()
        .fold(
            || Acc::new(p, want_h),
            |mut acc, ci| {
                let s = ci * chunk_rows;
                let e = (s + chunk_rows).min(n);
                let mut act = [0u16; 256];
                for i in s..e {
                    let w = d.weight.map_or(1.0, |w| w[i]);
                    if w == 0.0 {
                        continue;
                    }
                    let row = &d.codes[i * k..(i + 1) * k];
                    let off = d.offset.map_or(0.0, |o| o[i]);
                    let eta = des.eta(row, beta_lvl, icpt) + off;
                    let mu = link.inverse(eta);
                    let y = d.y[i];
                    let var = fam.variance(mu);
                    let dmu = link.dmu_deta(mu);
                    let r = y - mu;
                    acc.dev += w * fam.unit_deviance(y, mu);
                    acc.pearson += w * r * r / var;
                    let sc = w * r * dmu / var; // score contribution
                    let expected = dmu * dmu / var;
                    let ww = w * if observed { observed_weight(fam, link, y, mu, expected) } else { expected };
                    // active columns, ascending (factor blocks are laid out in order)
                    let mut m = 1usize;
                    act[0] = 0;
                    for (f, &c) in row.iter().enumerate() {
                        let col = unsafe { *des.col.get_unchecked(f * des.stride + c as usize) };
                        if col != NO_COL {
                            act[m] = col;
                            m += 1;
                        }
                    }
                    for a in 0..m {
                        unsafe { *acc.g.get_unchecked_mut(act[a] as usize) += sc };
                    }
                    if want_h {
                        for a in 0..m {
                            let base = act[a] as usize * p;
                            let hrow = &mut acc.h[base..base + p];
                            for b in a..m {
                                unsafe { *hrow.get_unchecked_mut(act[b] as usize) += ww };
                            }
                        }
                    }
                }
                acc
            },
        )
        .reduce(|| Acc::new(p, want_h), Acc::merge)
}

pub fn fit(d: &Data, opt: &Options) -> Result<FitResult, GlmError> {
    let t0 = Instant::now();
    let n = d.y.len();
    let k = d.n_levels.len();
    if d.codes.len() != n * k {
        return Err(GlmError::Shape(format!("codes len {} != n*k = {}", d.codes.len(), n * k)));
    }
    if k > 255 {
        return Err(GlmError::Shape("at most 255 factors".into()));
    }
    if d.weight.is_some_and(|w| w.len() != n) || d.offset.is_some_and(|o| o.len() != n) {
        return Err(GlmError::Shape("weight/offset length mismatch".into()));
    }
    let fam = opt.family;
    let link = opt.link;
    for (i, &y) in d.y.iter().enumerate() {
        let w = d.weight.map_or(1.0, |w| w[i]);
        if w != 0.0 && !fam.validate_y(y) {
            return Err(GlmError::BadResponse(i, y));
        }
    }
    let stride = d.n_levels.iter().copied().max().unwrap_or(1).max(1);

    // Weighted level totals -> base levels and empty-level detection.
    let lvl_w: Vec<f64> = (0..n)
        .into_par_iter()
        .with_min_len(65_536)
        .fold(
            || vec![0.0; k * stride],
            |mut acc, i| {
                let w = d.weight.map_or(1.0, |w| w[i]);
                for f in 0..k {
                    acc[f * stride + d.codes[i * k + f] as usize] += w;
                }
                acc
            },
        )
        .reduce(|| vec![0.0; k * stride], |mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        });
    for f in 0..k {
        // codes beyond n_levels would index other factors' slots
        let nl = d.n_levels[f];
        if (nl..stride).any(|l| lvl_w[f * stride + l] != 0.0) {
            return Err(GlmError::Shape(format!("factor {f} has codes >= n_levels {nl}")));
        }
    }
    let base_levels: Vec<usize> = match &opt.base_levels {
        Some(b) => b.clone(),
        None => (0..k)
            .map(|f| {
                (0..d.n_levels[f])
                    .max_by(|&a, &b| lvl_w[f * stride + a].total_cmp(&lvl_w[f * stride + b]))
                    .unwrap_or(0)
            })
            .collect(),
    };

    // Column layout: 0 = intercept, then each factor's non-base levels in order.
    let mut col = vec![NO_COL; k * stride];
    let mut col_of_level = Vec::with_capacity(k);
    let mut p = 1usize;
    for f in 0..k {
        let mut v = vec![-1i64; d.n_levels[f]];
        for l in 0..d.n_levels[f] {
            if l != base_levels[f] {
                col[f * stride + l] = p as u16;
                v[l] = p as i64;
                p += 1;
            }
        }
        col_of_level.push(v);
    }
    if p >= NO_COL as usize {
        return Err(GlmError::Shape("too many parameters".into()));
    }
    let des = Design { k, p, col, stride };
    // Columns of empty levels are structurally aliased.
    let mut aliased = vec![false; p];
    for f in 0..k {
        for l in 0..d.n_levels[f] {
            let c = des.col[f * stride + l];
            if c != NO_COL && lvl_w[f * stride + l] == 0.0 {
                aliased[c as usize] = true;
            }
        }
    }

    // Starting values: intercept-only fit approximation.
    let (sw, swy, swe) = (0..n)
        .into_par_iter()
        .with_min_len(65_536)
        .map(|i| {
            let w = d.weight.map_or(1.0, |w| w[i]);
            let off = d.offset.map_or(0.0, |o| o[i]);
            (w, w * d.y[i], w * link.inverse(off))
        })
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let ybar = (swy / sw).clamp(1e-10, if fam == Family::Binomial { 1.0 - 1e-10 } else { f64::MAX });
    let icpt0 = match link {
        Link::Log => (swy / swe.max(1e-300)).max(1e-10).ln(),
        Link::Identity => {
            let so: f64 = d.offset.map_or(0.0, |o| (0..n).map(|i| d.weight.map_or(1.0, |w| w[i]) * o[i]).sum());
            (swy - so) / sw
        }
        Link::Logit => link.link(ybar),
    };

    let mut beta = vec![0.0; p];
    beta[0] = icpt0;
    let mut beta_lvl = vec![0.0; k * stride];
    let set_lvl = |beta: &[f64], bl: &mut [f64]| {
        for (j, &c) in des.col.iter().enumerate() {
            bl[j] = if c == NO_COL { 0.0 } else { beta[c as usize] };
        }
    };

    let mut tm = Timings { setup_s: t0.elapsed().as_secs_f64(), ..Default::default() };
    let run_pass = |beta: &[f64], bl: &mut [f64], observed: bool, tm: &mut Timings| {
        set_lvl(beta, bl);
        let t = Instant::now();
        let a = pass(d, &des, bl, beta[0], fam, link, true, observed, opt.chunk_rows);
        tm.passes_s += t.elapsed().as_secs_f64();
        tm.n_passes += 1;
        a
    };

    let mut acc = run_pass(&beta, &mut beta_lvl, true, &mut tm);
    if !acc.dev.is_finite() {
        return Err(GlmError::Diverged);
    }
    let mut dev_old = acc.dev;
    let mut converged = false;
    let mut iterations = 0;
    let mut u = vec![0.0; p * p];
    let mut alias_fixed = false;

    for it in 1..=opt.max_iter {
        iterations = it;
        // Newton / Fisher step: (X'WX) delta = score
        let t = Instant::now();
        u.copy_from_slice(&acc.h);
        if !alias_fixed {
            cholesky_alias(&mut u, p, opt.alias_tol, &mut aliased);
            alias_fixed = true;
        } else {
            let mut al = aliased.clone();
            cholesky_alias(&mut u, p, opt.alias_tol, &mut al);
        }
        let mut delta = acc.g.clone();
        chol_solve(&u, p, &aliased, &mut delta);
        tm.solve_s += t.elapsed().as_secs_f64();

        // Newton decrement g'delta = predicted deviance decrease of the full step. Unlike a
        // difference of two deviances it has no cancellation error, so it stays a reliable
        // stopping signal right down to the optimum.
        let decrement: f64 = acc.g.iter().zip(&delta).map(|(g, d)| g * d).sum();
        let small = decrement.abs() / (dev_old.abs() + 0.1) < opt.tol;

        // Step halving on non-finite or increasing deviance (skipped for the final tiny step,
        // where the deviance change is below rounding noise).
        let mut step = 1.0;
        let mut new_beta;
        let mut new_acc;
        loop {
            new_beta = beta.iter().zip(&delta).map(|(b, dl)| b + step * dl).collect::<Vec<_>>();
            // final pass uses expected information (for standard errors, as R/statsmodels do)
            new_acc = run_pass(&new_beta, &mut beta_lvl, !small, &mut tm);
            let ok = new_acc.dev.is_finite()
                && (small || new_acc.dev <= dev_old + 1e-10 * (dev_old.abs() + 0.1));
            if ok || step < 1e-4 {
                break;
            }
            step *= 0.5;
        }
        if !new_acc.dev.is_finite() {
            return Err(GlmError::Diverged);
        }
        beta = new_beta;
        acc = new_acc;
        dev_old = acc.dev;
        if small {
            converged = true;
            break;
        }
    }

    if !converged {
        acc = run_pass(&beta, &mut beta_lvl, false, &mut tm);
    }
    // Standard errors from the expected information X'WX at the final coefficients.
    let t = Instant::now();
    u.copy_from_slice(&acc.h);
    let mut al = aliased.clone();
    cholesky_alias(&mut u, p, opt.alias_tol, &mut al);
    let inv_diag = chol_inv_diag(&u, p, &aliased);
    let n_obs = match d.weight {
        Some(w) => w.iter().filter(|&&x| x != 0.0).count(),
        None => n,
    };
    let rank = aliased.iter().filter(|&&a| !a).count();
    let df_resid = n_obs as f64 - rank as f64;
    let dispersion = if fam.fixed_dispersion() { 1.0 } else { acc.pearson / df_resid };
    let se = inv_diag.iter().map(|v| (v * dispersion).sqrt()).collect();
    let mut coef = beta;
    for (c, &a) in coef.iter_mut().zip(&aliased) {
        if a {
            *c = 0.0;
        }
    }
    tm.solve_s += t.elapsed().as_secs_f64();
    tm.total_s = t0.elapsed().as_secs_f64();

    Ok(FitResult {
        coef,
        se,
        aliased,
        col_of_level,
        base_levels,
        deviance: acc.dev,
        pearson_chi2: acc.pearson,
        dispersion,
        n_obs,
        df_resid,
        iterations,
        converged,
        timings: tm,
    })
}
