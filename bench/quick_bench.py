"""Quick timing of sigpi-glm on a generated dataset: python bench/quick_bench.py data/large"""
import json, sys, time
import numpy as np
import sigpi_glm

D = sys.argv[1] if len(sys.argv) > 1 else "data/large"
d = {k: np.load(f"{D}/{k}.npy") for k in ("codes", "exposure", "weight", "claims", "amount")}
nl = [f["n_levels"] for f in json.load(open(f"{D}/meta.json"))["factors"]]
w = d["weight"]
pos = (d["claims"] > 0) & (w > 0)
cases = {
    "poisson": dict(codes=d["codes"], y=d["claims"], weight=w, offset=np.log(d["exposure"]), family="poisson"),
    "gamma": dict(codes=np.ascontiguousarray(d["codes"][pos]), y=d["amount"][pos] / d["claims"][pos],
                  weight=d["claims"][pos], family="gamma"),
    "tweedie": dict(codes=d["codes"], y=d["amount"] / d["exposure"], weight=w * d["exposure"], family="tweedie"),
}
print(f"n={len(w):,} k={d['codes'].shape[1]}")
for name, kw in cases.items():
    best = None
    for _ in range(3):
        t = time.perf_counter(); r = sigpi_glm.fit(n_levels=nl, **kw); el = time.perf_counter() - t
        best = el if best is None else min(best, el)
    tm = r.timings
    print(f"{name:8s} rows={len(kw['y']):>10,} p={len(r.coef)} iters={r.iterations} passes={tm['n_passes']} "
          f"wall={best:.3f}s  (passes {tm['passes_s']:.3f}s, solve {tm['solve_s']*1e3:.1f}ms, "
          f"per-pass {tm['passes_s']/tm['n_passes']*1e3:.0f}ms)")
