"""Synthetic motor-insurance style dataset generator.

Usage:  python bench/gen_data.py --n 100000 --out data/small
Writes  codes.npy (uint8, n x 30), exposure/weight/claims/amount/renew/ynorm .npy and meta.json.

Design (see README / design discussion):
- 30 factors, 2..10 levels, skewed level frequencies incl. very sparse levels
- correlated factors via a Gaussian copula with a few latent drivers
- deliberate traps: `region_group` is a deterministic coarsening of `region` (extrinsic alias),
  `occupation` level 8 never occurs (empty level), 0.5% rows have weight 0,
  `noise1`/`noise2` have no effect
- responses generated from known true log-relativities (stored in meta.json)
"""
import argparse
import json
import os

import numpy as np
from scipy.special import ndtri

# name, n_levels, kind  (kind: "ord" ordinal / "nom" nominal); latent loading group
FACTORS = [
    ("driver_age", 10, "ushape", 0), ("veh_age", 8, "mono", 1), ("region", 10, "nom", None),
    ("region_group", 4, "derived", None), ("veh_group", 10, "mono", 1), ("ncd", 6, "mono", 0),
    ("gender", 2, "nom", None), ("use", 3, "nom", None), ("payment", 2, "nom", None),
    ("cover", 3, "nom", None), ("mileage", 7, "mono", 2), ("garage", 3, "nom", None),
    ("licence_yrs", 8, "mono", 0), ("occupation", 9, "nom", None), ("veh_value", 10, "mono", 1),
    ("engine", 7, "mono", 1), ("fuel", 3, "nom", None), ("body", 6, "nom", None),
    ("seats", 4, "nom", None), ("channel", 4, "nom", 2), ("prior_claims", 5, "mono", 0),
    ("num_drivers", 4, "nom", 2), ("youngest_age", 8, "mono", 0), ("credit", 7, "mono", 2),
    ("tenure", 6, "mono", 0), ("deductible", 5, "mono", None), ("telematics", 2, "nom", 2),
    ("colour", 8, "nom", None), ("noise1", 5, "noise", None), ("noise2", 6, "noise", None),
]
REGION_MAP = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3, 3], dtype=np.uint8)
N_LATENT = 3


def level_probs(rng, name, k):
    p = rng.dirichlet(np.full(k, 1.2))
    if name in ("veh_group", "body", "colour", "credit"):
        p[-1] = 0.0005  # sparse level
    if name == "occupation":
        p[-1] = 0.0  # empty level
    return p / p.sum()


def true_effects(rng, kind, k, scale):
    if kind in ("noise", "derived"):
        return np.zeros(k)
    if kind == "mono":
        b = np.cumsum(np.abs(rng.normal(0, scale / 2, k))) * rng.choice([-1, 1])
    elif kind == "ushape":
        x = np.linspace(-1, 1, k)
        b = scale * 2.5 * x**2 + rng.normal(0, scale / 5, k)
    else:
        b = rng.normal(0, scale, k)
    return b - b.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261114)
    ap.add_argument("--chunk", type=int, default=1_000_000)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    nf = len(FACTORS)
    probs = [level_probs(rng, f[0], f[1]) for f in FACTORS]
    cuts = [ndtri(np.clip(np.cumsum(p)[:-1], 1e-12, 1 - 1e-12)) for p in probs]
    load = np.zeros((nf, N_LATENT))
    for j, f in enumerate(FACTORS):
        if f[3] is not None:
            load[j, f[3]] = rng.uniform(0.5, 0.75) * rng.choice([-1, 1])
        else:
            load[j, rng.integers(N_LATENT)] = rng.uniform(0, 0.25)
    resid = np.sqrt(1 - (load**2).sum(1))

    eff = {
        "freq": [true_effects(rng, f[2], f[1], 0.15) for f in FACTORS],
        "sev": [true_effects(rng, f[2], f[1], 0.08) for f in FACTORS],
        "renew": [true_effects(rng, f[2], f[1], 0.20) for f in FACTORS],
        "norm": [true_effects(rng, f[2], f[1], 0.50) for f in FACTORS],
    }
    icpt = {"freq": np.log(0.08), "sev": np.log(3000.0), "renew": 1.0, "norm": 5.0}
    gamma_shape = 1.5

    n = a.n
    os.makedirs(a.out, exist_ok=True)
    codes = np.empty((n, nf), dtype=np.uint8)
    out = {k: np.empty(n) for k in ("exposure", "weight", "claims", "amount", "renew", "ynorm")}

    for s in range(0, n, a.chunk):
        e = min(n, s + a.chunk)
        m = e - s
        z = rng.standard_normal((m, N_LATENT)) @ load.T + rng.standard_normal((m, nf)) * resid
        c = np.empty((m, nf), dtype=np.uint8)
        for j in range(nf):
            c[:, j] = np.searchsorted(cuts[j], z[:, j])
        c[:, 3] = REGION_MAP[c[:, 2]]
        codes[s:e] = c

        def lin(key):
            eta = np.full(m, icpt[key])
            for j in range(nf):
                eta += eff[key][j][c[:, j]]
            return eta

        expo = np.where(rng.random(m) < 0.7, 1.0, rng.uniform(0.02, 1.0, m))
        w = np.where(rng.random(m) < 0.005, 0.0, 1.0)
        claims = rng.poisson(expo * np.exp(lin("freq"))).astype(np.float64)
        sev_mean = np.exp(lin("sev"))
        amount = np.zeros(m)
        pos = claims > 0
        amount[pos] = rng.gamma(gamma_shape * claims[pos], sev_mean[pos] / gamma_shape)
        renew = (rng.random(m) < 1 / (1 + np.exp(-lin("renew")))).astype(np.float64)
        ynorm = lin("norm") + rng.standard_normal(m)

        for k, v in (("exposure", expo), ("weight", w), ("claims", claims), ("amount", amount),
                     ("renew", renew), ("ynorm", ynorm)):
            out[k][s:e] = v
        print(f"  rows {e:,}/{n:,}", flush=True)

    np.save(os.path.join(a.out, "codes.npy"), codes)
    for k, v in out.items():
        np.save(os.path.join(a.out, f"{k}.npy"), v)
    meta = {
        "n": n, "seed": a.seed,
        "factors": [{"name": f[0], "n_levels": f[1], "kind": f[2]} for f in FACTORS],
        "level_probs": [p.tolist() for p in probs],
        "true_intercept": icpt, "gamma_shape": gamma_shape,
        "true_effects": {k: [b.tolist() for b in v] for k, v in eff.items()},
    }
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"claims freq={out['claims'].sum() / out['exposure'].sum():.4f} "
          f"claimants={int((out['claims'] > 0).sum()):,} renew={out['renew'].mean():.3f}")


if __name__ == "__main__":
    main()
