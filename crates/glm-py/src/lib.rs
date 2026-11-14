use glm_core::{fit, Data, Family, Link, Options};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn parse_family(name: &str, power: f64) -> PyResult<Family> {
    Ok(match name {
        "normal" | "gaussian" => Family::Normal,
        "poisson" => Family::Poisson,
        "gamma" => Family::Gamma,
        "binomial" => Family::Binomial,
        "tweedie" => Family::Tweedie(power),
        _ => return Err(PyValueError::new_err(format!("unknown family {name}"))),
    })
}

fn parse_link(name: &str) -> PyResult<Link> {
    Ok(match name {
        "identity" => Link::Identity,
        "log" => Link::Log,
        "logit" => Link::Logit,
        _ => return Err(PyValueError::new_err(format!("unknown link {name}"))),
    })
}

/// Low-level fit. `codes` must be a C-contiguous (n, k) uint8 array.
#[pyfunction]
#[pyo3(signature = (codes, n_levels, y, weight=None, offset=None, family="poisson", link=None,
                    tweedie_power=1.5, base_levels=None, tol=1e-8, max_iter=25, alias_tol=1e-7,
                    chunk_rows=16384))]
#[allow(clippy::too_many_arguments)]
fn fit_codes<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray2<'py, u8>,
    n_levels: Vec<usize>,
    y: PyReadonlyArray1<'py, f64>,
    weight: Option<PyReadonlyArray1<'py, f64>>,
    offset: Option<PyReadonlyArray1<'py, f64>>,
    family: &str,
    link: Option<&str>,
    tweedie_power: f64,
    base_levels: Option<Vec<usize>>,
    tol: f64,
    max_iter: usize,
    alias_tol: f64,
    chunk_rows: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let fam = parse_family(family, tweedie_power)?;
    let mut opt = Options::new(fam);
    if let Some(l) = link {
        opt.link = parse_link(l)?;
    }
    opt.base_levels = base_levels;
    opt.tol = tol;
    opt.max_iter = max_iter;
    opt.alias_tol = alias_tol;
    opt.chunk_rows = chunk_rows.max(1);

    let codes_s = codes.as_slice().map_err(|_| PyValueError::new_err("codes must be C-contiguous"))?;
    let y_s = y.as_slice().map_err(|_| PyValueError::new_err("y must be contiguous"))?;
    let w_s = match &weight {
        Some(w) => Some(w.as_slice().map_err(|_| PyValueError::new_err("weight must be contiguous"))?),
        None => None,
    };
    let o_s = match &offset {
        Some(o) => Some(o.as_slice().map_err(|_| PyValueError::new_err("offset must be contiguous"))?),
        None => None,
    };
    if codes.as_array().ncols() != n_levels.len() {
        return Err(PyValueError::new_err("codes.shape[1] != len(n_levels)"));
    }
    let data = Data { codes: codes_s, n_levels: &n_levels, y: y_s, weight: w_s, offset: o_s };
    let res = py.detach(|| fit(&data, &opt)).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let d = PyDict::new(py);
    d.set_item("coef", PyArray1::from_vec(py, res.coef))?;
    d.set_item("se", PyArray1::from_vec(py, res.se))?;
    d.set_item("aliased", PyArray1::from_vec(py, res.aliased))?;
    d.set_item("col_of_level", res.col_of_level)?;
    d.set_item("base_levels", res.base_levels)?;
    d.set_item("deviance", res.deviance)?;
    d.set_item("pearson_chi2", res.pearson_chi2)?;
    d.set_item("dispersion", res.dispersion)?;
    d.set_item("n_obs", res.n_obs)?;
    d.set_item("df_resid", res.df_resid)?;
    d.set_item("iterations", res.iterations)?;
    d.set_item("converged", res.converged)?;
    let t = PyDict::new(py);
    t.set_item("setup_s", res.timings.setup_s)?;
    t.set_item("passes_s", res.timings.passes_s)?;
    t.set_item("solve_s", res.timings.solve_s)?;
    t.set_item("total_s", res.timings.total_s)?;
    t.set_item("n_passes", res.timings.n_passes)?;
    d.set_item("timings", t)?;
    Ok(d)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_codes, m)?)?;
    Ok(())
}
