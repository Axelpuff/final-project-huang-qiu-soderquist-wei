"""Statistics shared by every Phase 3 analysis: a cluster bootstrap, the Holm
correction, and the random-direction null."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import t as t_dist


def nanmean(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Mean over the finite entries along `axis`; NaN (without a warning) where
    there are none."""
    n = np.isfinite(x).sum(axis)
    return np.where(n > 0, np.nansum(x, axis) / np.maximum(n, 1), np.nan)


def bootstrap(stat, clusters, n_boot: int, seed: int) -> dict:
    """Bootstrap that resamples whole clusters (event groups, documents: never
    tokens). `stat` maps an array of row indices to a number or an array.
    Returns est (on all rows), lo, hi (95% percentile interval), and p, a
    two-sided p-value for est = 0 from est / (bootstrap standard error) referred
    to a t distribution with (clusters - 1) degrees of freedom. (The share of
    resamples beyond zero cannot go below 1 / n_boot, which is too coarse to
    survive a multiple-comparison correction.) With fewer than two clusters every
    resample is the data, which says nothing about uncertainty: lo, hi and p are NaN."""
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    mem = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    est = np.asarray(stat(np.arange(len(inv))), dtype=float)
    if len(mem) < 2:
        nan = np.full(est.shape, np.nan)
        return {"est": est, "lo": nan, "hi": nan, "p": nan}
    rng = np.random.default_rng(seed)
    boot = np.stack([np.asarray(stat(np.concatenate([mem[i] for i in rng.integers(len(mem), size=len(mem))])),
                                dtype=float) for _ in range(n_boot)])
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)             # entries that are NaN in every resample stay NaN
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        z = est / np.nanstd(boot, axis=0, ddof=1)                   # 0 / 0 (no variation, no effect) -> NaN -> p = 1
    p = np.where(np.isnan(z), 1.0, 2 * t_dist.sf(np.abs(z), len(mem) - 1))
    return {"est": est, "lo": lo, "hi": hi, "p": np.where(np.isfinite(est), p, np.nan)}


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error rate). NaN entries are
    not tests: they stay NaN and do not count towards the family size."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ix = np.flatnonzero(np.isfinite(p))
    order = ix[np.argsort(p[ix])]
    m = len(order)
    out[order] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    return out


def add_holm(rows: list[dict], family) -> None:
    """Set row["p_holm"] on the rows for which family(row) is true, corrected as one family."""
    fam = [r for r in rows if family(r)]
    for r, q in zip(fam, holm([r["p"] for r in fam])):
        r["p_holm"] = float(q)


def null_summary(est: float, null: np.ndarray) -> dict:
    """Where `est` falls among the same statistic computed for random unit
    directions: their central 95% range and the share at least as extreme."""
    lo, hi = np.percentile(null, [2.5, 97.5])
    return {"null_lo": float(lo), "null_hi": float(hi),
            "null_p": float((1 + (np.abs(null) >= abs(est)).sum()) / (len(null) + 1))}


def to_json(x):
    """Nested dicts / lists / arrays -> plain JSON values, non-finite numbers as null."""
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_json(x.tolist())
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x
