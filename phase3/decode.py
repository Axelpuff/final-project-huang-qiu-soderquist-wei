"""RQ3: is the source type linearly decodable from the residual stream during a
reproduction span? One sample per event (its mean activation over the span), a
one-vs-rest logistic probe, folds by event group (events sharing a source
document or a prompt; phase2.probes.event_groups)."""
from __future__ import annotations

import numpy as np

from phase2.probes import fit_logreg, group_folds

from .stats import bootstrap

POST = "olmo_post"


def ovr_fit(X: np.ndarray, y: np.ndarray, K: int, C: float) -> tuple[np.ndarray, np.ndarray]:
    """One-vs-rest probes for classes 0..K-1: score = X @ W.T + b with W (K, d),
    b (K,). A class that is absent from y, or is all of y, cannot be fitted and
    gets a NaN score (W = 0, b = NaN)."""
    W, b = np.zeros((K, X.shape[1]), dtype=np.float32), np.full(K, np.nan, dtype=np.float32)
    for c in range(K):
        if 0 < (y == c).sum() < len(y):
            W[c], b[c] = fit_logreg(X, (y == c).astype(int), C)
    return W, b


def cv_predict(X: np.ndarray, y: np.ndarray, folds: np.ndarray, K: int, C: float) -> np.ndarray:
    """Held-out predicted class for every sample: each fold is predicted by
    probes fitted on the other folds."""
    pred = np.full(len(y), -1)
    for f in np.unique(folds):
        te = folds == f
        W, b = ovr_fit(X[~te], y[~te], K, C)
        pred[te] = np.nan_to_num(X[te] @ W.T + b, nan=-np.inf).argmax(1)
    return pred


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean recall over the classes present in y; chance is 1 / (number of classes)
    whatever the class sizes."""
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def kept_types(meta: list[dict], min_events: int) -> list[str]:
    """Source types with at least min_events labelled M_post events, sorted."""
    types = [m["source_type"] for m in meta if m["arm"] == POST and m["source_type"]]
    return sorted(t for t in set(types) if types.count(t) >= min_events)


def decode(D: dict, meta: list[dict], primary: int, cfg: dict, pc: dict) -> dict:
    """Balanced accuracy per layer, with a bootstrap over event groups, for
        span      the events' span activations
        negative  the matched negatives, labelled with their event's type: the
                  baseline for what the prompt alone gives away
        shuffled  span activations with the labels permuted across events
                  (primary layer only; `p_shuffled` is the permutation p-value)
    and span - negative with its interval and bootstrap p-value."""
    types = kept_types(meta, cfg["min_type_events"])
    if len(types) < 2:
        return {"skipped": f"fewer than 2 source types with >= {cfg['min_type_events']} events", "types": types}
    sel = np.array([m["arm"] == POST and m["source_type"] in types for m in meta])
    y = np.array([types.index(m["source_type"]) for m, s in zip(meta, sel) if s])
    groups = np.array([m["group"] for m, s in zip(meta, sel) if s])
    folds = group_folds(groups, pc["folds"], cfg["seed"])
    if len(set(folds)) < 2:
        return {"skipped": "all events are in one group: nothing can be held out", "types": types}
    boot = lambda stat: bootstrap(stat, groups, cfg["n_boot"], cfg["seed"])
    level = lambda stat: {k: v for k, v in boot(stat).items() if k != "p"}   # that p would test accuracy = 0
    out = {"types": types, "n_events": np.bincount(y).tolist(), "n_groups": len(set(groups)),
           "chance": 1 / len(types), "layers": {}}
    for l, layer in enumerate(D["layers"].tolist()):
        X = D["acts_E"][sel, l]
        hit = cv_predict(X, y, folds, len(types), pc["C"])
        miss = cv_predict(D["acts_N"][sel, l], y, folds, len(types), pc["C"])
        res = {"span": level(lambda ix: balanced_accuracy(y[ix], hit[ix])),
               "negative": level(lambda ix: balanced_accuracy(y[ix], miss[ix])),
               "span_minus_negative": boot(lambda ix: balanced_accuracy(y[ix], hit[ix]) - balanced_accuracy(y[ix], miss[ix]))}
        if layer == primary:
            rng = np.random.default_rng(cfg["seed"])
            null = []
            for _ in range(cfg["decode"]["n_perm"]):
                ys = rng.permutation(y)
                null.append(balanced_accuracy(ys, cv_predict(X, ys, folds, len(types), pc["C"])))
            acc = res["span"]["est"]
            res["shuffled"] = {"mean": float(np.mean(null)), "q95": float(np.percentile(null, 95))}
            res["p_shuffled"] = float((1 + (np.array(null) >= acc).sum()) / (len(null) + 1))
        out["layers"][layer] = res
    return out
