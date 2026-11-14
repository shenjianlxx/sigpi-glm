"""Oracle tests: sigpi-glm vs statsmodels on the 100k synthetic dataset (data/small)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import statsmodels.api as sm

import sigpi_glm

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "small")


@pytest.fixture(scope="module")
def ds():
    if not os.path.exists(os.path.join(DATA, "meta.json")):
        gen = os.path.join(os.path.dirname(__file__), "..", "bench", "gen_data.py")
        subprocess.run([sys.executable, gen, "--n", "100000", "--out", DATA], check=True)
    d = {k: np.load(os.path.join(DATA, f"{k}.npy"))
         for k in ("codes", "exposure", "weight", "claims", "amount", "renew", "ynorm")}
    d["meta"] = json.load(open(os.path.join(DATA, "meta.json")))
    d["n_levels"] = [f["n_levels"] for f in d["meta"]["factors"]]
    return d


def design(codes, res):
    """Dense design matching sigpi's column layout."""
    n = codes.shape[0]
    p = len(res.coef)
    X = np.zeros((n, p))
    X[:, 0] = 1.0
    for f, cols in enumerate(res.raw["col_of_level"]):
        cols = np.asarray(cols)
        c = cols[codes[:, f]]
        m = c >= 0
        X[np.nonzero(m)[0], c[m]] = 1.0
    return X


def cases(d):
    w = d["weight"]
    yield "poisson", dict(y=d["claims"], weight=w, offset=np.log(d["exposure"]), family="poisson"), \
        sm.families.Poisson()
    pos = (d["claims"] > 0) & (w > 0)
    yield "gamma", dict(y=d["amount"][pos] / d["claims"][pos], weight=d["claims"][pos], family="gamma",
                        rows=pos), sm.families.Gamma(sm.families.links.Log())
    yield "tweedie", dict(y=d["amount"] / d["exposure"] / 1000, weight=w * d["exposure"], family="tweedie",
                          tweedie_power=1.5), sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log())
    yield "binomial", dict(y=d["renew"], weight=w, family="binomial"), sm.families.Binomial()
    yield "normal", dict(y=d["ynorm"], weight=w, family="normal"), sm.families.Gaussian()


@pytest.mark.parametrize("name", ["poisson", "gamma", "tweedie", "binomial", "normal"])
def test_matches_statsmodels(ds, name):
    kw, smfam = {c[0]: c for c in cases(ds)}[name][1:]
    kw = dict(kw)
    rows = kw.pop("rows", slice(None))
    codes = ds["codes"][rows]
    res = sigpi_glm.fit(codes, n_levels=ds["n_levels"], tol=1e-12, max_iter=50, **kw)
    assert res.converged

    X = design(codes, res)[:, ~res.aliased]
    # aliasing must be exactly the rank deficiency of the full design
    assert np.linalg.matrix_rank(design(codes, res)) == X.shape[1]
    keep = kw["weight"] > 0
    off = kw.get("offset")
    m = sm.GLM(kw["y"][keep], X[keep], family=smfam, var_weights=kw["weight"][keep],
               offset=None if off is None else off[keep]).fit(tol=1e-13, maxiter=100)

    b = res.coef[~res.aliased]
    np.testing.assert_allclose(b, m.params, rtol=0, atol=1e-7)
    np.testing.assert_allclose(res.deviance, m.deviance, rtol=1e-9)
    np.testing.assert_allclose(res.se[~res.aliased], m.bse, rtol=1e-5)


def test_aliasing_traps(ds):
    res = sigpi_glm.fit(ds["codes"], ds["claims"], n_levels=ds["n_levels"], weight=ds["weight"],
                        offset=np.log(ds["exposure"]), family="poisson",
                        factor_names=[f["name"] for f in ds["meta"]["factors"]])
    # region_group is a coarsening of region -> all its columns aliased
    assert np.isnan(res.level_coef("region_group")[np.asarray(res.raw["col_of_level"][3]) >= 0]).all()
    # occupation level 8 never occurs
    assert np.isnan(res.level_coef("occupation")[8])
    # no other aliasing
    assert res.aliased.sum() == 3 + 1
