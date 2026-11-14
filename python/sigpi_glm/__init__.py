"""sigpi-glm: fast GLM fitting for categorical rating factors."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._core import fit_codes

__all__ = ["fit", "GLMResult", "fit_codes"]


@dataclass
class GLMResult:
    raw: dict
    factor_names: list[str]
    intercept: float = field(init=False)
    coef: np.ndarray = field(init=False)  # per design column
    se: np.ndarray = field(init=False)
    aliased: np.ndarray = field(init=False)

    def __post_init__(self):
        r = self.raw
        self.coef, self.se, self.aliased = r["coef"], r["se"], r["aliased"]
        self.intercept = float(self.coef[0])

    def __getattr__(self, name):
        try:
            return self.raw[name]
        except KeyError:
            raise AttributeError(name) from None

    def level_coef(self, factor: int | str) -> np.ndarray:
        """Log-scale coefficient for each level (0 at base, NaN when aliased)."""
        f = self.factor_names.index(factor) if isinstance(factor, str) else factor
        cols = np.asarray(self.raw["col_of_level"][f])
        out = np.zeros(len(cols))
        m = cols >= 0
        out[m] = np.where(self.aliased[cols[m]], np.nan, self.coef[cols[m]])
        return out

    def relativities(self, factor: int | str) -> np.ndarray:
        return np.exp(self.level_coef(factor))


def fit(codes, y, *, n_levels=None, weight=None, offset=None, family="poisson", link=None,
        tweedie_power=1.5, base_levels=None, factor_names=None, **kw) -> GLMResult:
    """Fit a GLM with an intercept plus one-hot categorical factors.

    codes: (n, k) integer level codes (converted to C-contiguous uint8).
    """
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    if n_levels is None:
        n_levels = (codes.max(axis=0).astype(np.int64) + 1).tolist()
    f64 = lambda a: None if a is None else np.ascontiguousarray(a, dtype=np.float64)
    raw = fit_codes(codes, list(map(int, n_levels)), f64(y), f64(weight), f64(offset), family=family,
                    link=link, tweedie_power=tweedie_power, base_levels=base_levels, **kw)
    names = list(factor_names) if factor_names is not None else [f"f{i}" for i in range(codes.shape[1])]
    return GLMResult(raw, names)
