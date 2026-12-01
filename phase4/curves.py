"""Descriptive fits and trajectories across the 4a interpolation grid.

Two models are compared by BIC (Gaussian errors), dBIC = BIC(linear) - BIC(jump),
positive when the jump model is preferred:

  linear    v = a + b * alpha                                      2 parameters
  step      v = a + d * [alpha >= c]                               3 (c: change point)
  sigmoid   v = a + d * sigmoid((alpha - c) / width)               4

  per family   linear against step on the K + 1 levels of one (event, paraphrase,
               order) family. An event's dBIC is the mean over its families. Each
               event may jump at its own alpha.
  pooled       linear against sigmoid on the points of all families, each family
               as its change from alpha = 0. This asks for one curve shared by all
               events: if events jump at different alphas the pooled curve is
               smooth. Per-family fits describe this variation.

`kept.*` (tokens still verbatim) is not read as the mean over those tokens: that
set shrinks with alpha, so its mean drifts even when no token's value changes,
and a step fits such a drift much better than it fits the drift's shuffle. It is
the change of each verbatim segment from its own value at alpha = 0, averaged
over the segments still verbatim (`kept_change`): 0 at every level when nothing
changes.

Confidence intervals resample events. BIC under-counts the freedom of a searched
change point, so on pure noise dBIC is not centred exactly on its nominal value;
`null_dbic` gives the reference: the same fits on the same alphas with the values
permuted within each family.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from phase3.stats import nanmean


def _wls(B: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Weighted least squares of y on [1, b] for every row b of B (G, n).
    -> rss (G,), intercept (G,), coefficient (G,)."""
    sw = w.sum()
    mb, my = B @ w / sw, w @ y / sw
    sbb = (B * B) @ w - sw * mb ** 2
    sby = B @ (w * y) - sw * mb * my
    coef = np.where(sbb > 1e-12, sby / np.maximum(sbb, 1e-12), 0.0)
    return np.maximum(w @ (y * y) - sw * my ** 2 - coef * sby, 0.0), my - coef * mb, coef


def _bic(rss: float, tss: float, n: float, k: int) -> float:
    return n * np.log(max(rss, 1e-9 * tss, 1e-300) / n) + k * np.log(n)      # floored: an exact fit is not -inf


def fit_linear(x, y, w=None) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones(len(x)) if w is None else w
    (rss,), (a,), (b,) = _wls(x[None], y, w)
    tss = _wls(np.zeros((1, len(x))), y, w)[0][0]
    return {"bic": _bic(rss, tss, w.sum(), 2), "rss": float(rss), "intercept": float(a), "slope": float(b)}


def fit_jump(x, y, widths=(0.0,), w=None) -> dict:
    """Best v = a + d * s((alpha - c) / width) over the change points c (midpoints
    between neighbouring alpha levels) and the given widths; width 0 is a step.
    One width: 3 parameters; a searched width: 4."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones(len(x)) if w is None else w
    lv = np.unique(x)
    grid = [(c, s) for s in widths for c in (lv[:-1] + lv[1:]) / 2]
    B = np.stack([(x >= c).astype(float) if s == 0 else expit((x - c) / s) for c, s in grid])
    rss, a, d = _wls(B, y, w)
    i = int(rss.argmin())
    tss = _wls(np.zeros((1, len(x))), y, w)[0][0]
    return {"bic": _bic(rss[i], tss, w.sum(), 3 + (len(widths) > 1)), "rss": float(rss[i]),
            "c": float(grid[i][0]), "width": float(grid[i][1]), "lo": float(a[i]), "jump": float(d[i])}


def dbic_step(alpha, v) -> tuple[float, float]:
    """(dBIC, change point) of one family: linear against step."""
    step = fit_jump(alpha, v)
    return fit_linear(alpha, v)["bic"] - step["bic"], step["c"]


def _read(r: dict | None, name: str, li: int) -> float:
    """logprob, entropy or a direction (at layer index li) of one region's means."""
    if r is None:
        return np.nan
    if name in r:
        return r[name]
    return r["proj"][name][li] if name in r["proj"] else np.nan      # a row written before that Phase 2 file existed


def value(row: dict, measure: str, li: int) -> float:
    """`<region>.<name>` of an interp.jsonl row as stored: region is span or kept,
    name is logprob, entropy or a direction (read at layer index li). For kept this
    is the plain mean over the verbatim tokens: a description, not what is tested."""
    region, name = measure.split(".", 1)
    return _read(row[region], name, li)


def kept_change(row: dict, base: dict | None, name: str, li: int) -> float:
    """`kept.<name>` as tested: the mean, over the segments still verbatim in `row`
    and weighted by their tokens, of the segment's value minus the same segment's
    value in `base`, its family's alpha = 0 row. A segment whose token count is not
    the one it had at alpha = 0 (a token shared with a rewritten neighbour) is left
    out. NaN when no segment is left, or for rows without `kept_segs`."""
    segs, segs0 = row.get("kept_segs") or {}, (base or {}).get("kept_segs") or {}
    num = den = 0.0
    for i, s in segs.items():
        s0 = segs0.get(i)
        d = _read(s, name, li) - _read(s0, name, li) if s0 and s0["n"] == s["n"] else np.nan
        if np.isfinite(d):
            num, den = num + s["n"] * d, den + s["n"]
    return num / den if den else np.nan


def families(rows: list[dict], measure: str, li: int, min_levels: int) -> list[dict]:
    """{event_id, alpha, v} per family, levels sorted, levels where the measure is
    undefined dropped. Families without alpha = 0 or with fewer than min_levels
    levels are left out. v is `value` for span.* and `kept_change` for kept.*."""
    region, name = measure.split(".", 1)
    by_fam: dict[tuple, list] = {}
    for r in rows:
        by_fam.setdefault((r["event_id"], r["source"], r["order"]), []).append(r)
    out = []
    for (event_id, source, order), rs in sorted(by_fam.items()):
        base = next((r for r in rs if r["alpha"] == 0), None)
        pts = [(r["alpha"], kept_change(r, base, name, li) if region == "kept" else value(r, measure, li)) for r in rs]
        a, v = np.array(sorted(p for p in pts if np.isfinite(p[1]))).reshape(-1, 2).T
        if len(a) >= min_levels and a[0] == 0:
            out.append({"event_id": event_id, "source": source, "order": order, "alpha": a, "v": v})
    return out


def mean_trajectory(fams):
    """Average within event, then across events. Each family ends at its last observed level."""
    grid = np.linspace(0, 1, 11)
    by_event = {}
    for f in fams:
        change = f["v"] - f["v"][0]
        values = np.interp(grid, f["alpha"], change, left=np.nan, right=np.nan)
        by_event.setdefault(f["event_id"], []).append(values)
    curves = np.array([nanmean(np.stack(v)) for v in by_event.values()])
    mean = nanmean(curves)
    return {"alpha": grid.tolist(), "delta": [float(x) if np.isfinite(x) else None for x in mean],
            "n_events": np.isfinite(curves).sum(axis=0).tolist()}


def plot_trajectories(panels, path):
    """Event-weighted means and up to four individual families selected by ID before scores."""
    from matplotlib.figure import Figure
    panels = [(label, fams) for label, fams in panels if fams]
    if not panels:
        path.unlink(missing_ok=True)
        return
    fig = Figure(figsize=(7.5, 2.5 * len(panels)), layout="constrained")
    axes = fig.subplots(len(panels), sharex=True, squeeze=False)[:, 0]
    for ax, (label, fams) in zip(axes, panels):
        seen = set()
        for f in fams:  # families() sorts by event ID, source, and order
            if f["event_id"] in seen:
                continue
            ax.plot(f["alpha"], f["v"] - f["v"][0], ".-", color="0.66", linewidth=0.8,
                    label="Individual order" if not seen else None)
            seen.add(f["event_id"])
            if len(seen) == 4:
                break
        mean = mean_trajectory(fams)
        ax.plot(mean["alpha"], mean["delta"], "o-", color="#21639d", markersize=3, label="Event mean")
        ax.axhline(0, color="0.8", linewidth=0.6, zorder=0)
        ax.set_ylabel(label)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("Fraction of editable phrases replaced")
    fig.savefig(path, dpi=150)


def _ci(est: float, boot: list[float]) -> list[float]:
    return [float(est), *np.percentile(boot, [2.5, 97.5]).tolist()]


def discontinuity(fams: list[dict], cc: dict, seed: int) -> dict | None:
    """Descriptive fits and event-bootstrap intervals for one measure."""
    events = sorted({f["event_id"] for f in fams})
    if len(events) < 2:
        return None
    rng = np.random.default_rng(seed)
    ix = {e: i for i, e in enumerate(events)}
    per_fam = np.array([dbic_step(f["alpha"], f["v"]) for f in fams])            # (F, 2)
    null_fam = np.array([np.mean([dbic_step(f["alpha"], rng.permutation(f["v"]))[0] for _ in range(cc["n_null"])])
                         for f in fams])
    ev = np.array([ix[f["event_id"]] for f in fams])
    by_event = lambda x: np.array([x[ev == i].mean() for i in range(len(events))])
    dbic, null, c = by_event(per_fam[:, 0]), by_event(null_fam), by_event(per_fam[:, 1])

    x = np.concatenate([f["alpha"] for f in fams])
    y = np.concatenate([f["v"] - f["v"][0] for f in fams])
    pe = np.concatenate([np.full(len(f["alpha"]), ix[f["event_id"]]) for f in fams])

    def pooled(w):
        lin, sig = fit_linear(x, y, w), fit_jump(x, y, cc["widths"], w)
        return lin["bic"] - sig["bic"], sig["c"], sig["width"], sig["jump"], lin["slope"]
    est, boot_p, boot_e = pooled(np.ones(len(x))), [], []
    for _ in range(cc["n_boot"]):
        n = np.bincount(rng.integers(len(events), size=len(events)), minlength=len(events)).astype(float)
        boot_p.append(pooled(n[pe]))
        boot_e.append((n @ dbic / n.sum(), n @ (dbic > null) / n.sum(), n @ (dbic - null) / n.sum()))
    boot_p, boot_e = np.array(boot_p), np.array(boot_e)
    excess = _ci((dbic - null).mean(), boot_e[:, 2])
    return {
        "n_events": len(events), "n_families": len(fams),
        "per_event": {"dbic_mean": _ci(dbic.mean(), boot_e[:, 0]), "null_dbic": float(null.mean()),
                      "dbic_minus_null": excess, "share_above_null": _ci((dbic > null).mean(), boot_e[:, 1]),
                      "change_point_median": float(np.median(c))},
        "pooled": {k: _ci(est[i], boot_p[:, i]) for i, k in enumerate(["dbic", "change_point", "width", "jump"])}
                  | {"linear_slope": float(est[4])},
        "mean_curve": mean_trajectory(fams),
        "events": {e: {"dbic": float(dbic[i]), "null_dbic": float(null[i]), "change_point": float(c[i])}
                   for e, i in ix.items()},
    }
