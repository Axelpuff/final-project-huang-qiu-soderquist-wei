"""RQ3: is a property of the reproduced text linearly decodable from the residual
stream during a reproduction span? One sample per event (its mean activation over
the span), a logistic probe, folds by event group (events sharing a source
document or a prompt; phase2.probes.event_groups).

The properties are the binary splits that replaced source type (phase3/README.md,
"Why source type was dropped"): code vs. prose, few vs. many corpus copies, generic vs. specific
wording. The LLM's multi-class source type is no longer decoded. The statistic
is the held-out AUROC: the classes are very unequal (9 code events against about
130) and with d >> n and a small C the held-out scores stay on the majority side
of zero, so any thresholded accuracy sits at chance whatever the signal."""
from __future__ import annotations

import numpy as np

from phase2.probes import auroc, fit_logreg, group_folds

from .stats import bootstrap

POST = "olmo_post"
SPLITS = {"code": ("prose", "code"), "dup": ("dup_low", "dup_high"), "generic": ("specific", "generic")}   # split -> (class 0, class 1)


def ovr_fit(X: np.ndarray, y: np.ndarray, K: int, C: float) -> tuple[np.ndarray, np.ndarray]:
    """One-vs-rest probes for classes 0..K-1: score = X @ W.T + b with W (K, d),
    b (K,). A class that is absent from y, or is all of y, cannot be fitted and
    gets a NaN score (W = 0, b = NaN)."""
    W, b = np.zeros((K, X.shape[1]), dtype=np.float32), np.full(K, np.nan, dtype=np.float32)
    for c in range(K):
        if 0 < (y == c).sum() < len(y):
            W[c], b[c] = fit_logreg(X, (y == c).astype(int), C)
    return W, b


def cv_scores(X: np.ndarray, y: np.ndarray, folds: np.ndarray, K: int, C: float) -> np.ndarray:
    """Held-out one-vs-rest scores (n, K): each fold is scored by probes fitted
    on the other folds. NaN for a class those folds could not fit (ovr_fit)."""
    s = np.full((len(y), K), np.nan, dtype=np.float32)
    for f in np.unique(folds):
        te = folds == f
        W, b = ovr_fit(X[~te], y[~te], K, C)
        s[te] = X[te] @ W.T + b
    return s


def cv_predict(X: np.ndarray, y: np.ndarray, folds: np.ndarray, K: int, C: float) -> np.ndarray:
    """Held-out predicted class for every sample: the largest score of cv_scores."""
    return np.nan_to_num(cv_scores(X, y, folds, K, C), nan=-np.inf).argmax(1)


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean recall over the classes present in y; chance is 1 / (number of classes)
    whatever the class sizes."""
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def heldout_auroc(y: np.ndarray, s: np.ndarray, folds: np.ndarray) -> float:
    """AUROC of held-out scores s for classes y (0 / 1), comparing only samples of
    the same fold: the share of (class 1, class 0) pairs within a fold that are
    ranked correctly, over all folds. Each fold is scored by its own probe, and a
    fold with few class-1 samples is scored by a probe trained on many, so its
    intercept is higher: pooling scores across folds puts noise well below 0.5.
    Samples without a score are left out; NaN if no fold has both classes (a
    bootstrap resample can lose the small class)."""
    u = pairs = 0
    for f in np.unique(folds):
        ok = (folds == f) & np.isfinite(s)
        n1 = int(y[ok].sum())
        if 0 < n1 < ok.sum():
            u, pairs = u + auroc(y[ok], s[ok]) * n1 * (ok.sum() - n1), pairs + n1 * (ok.sum() - n1)
    return float(u / pairs) if pairs else float("nan")


def permute_groups(y: np.ndarray, groups: np.ndarray, rng) -> np.ndarray:
    """Labels shuffled between groups, not between events: each group's label
    vector is kept intact and handed to a random group of the same size. Labels and
    activations are both clustered by group, so shuffling single events gives a
    null that is too narrow. A group whose size no other group has keeps its
    labels, which makes the null conservative."""
    by_size, out = {}, y.copy()
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        by_size.setdefault(len(ix), []).append(ix)
    for blocks in by_size.values():
        for src, dst in zip(blocks, rng.permutation(len(blocks))):
            out[blocks[dst]] = y[src]
    return out


def kept_types(meta: list[dict], min_events: int) -> list[str]:
    """Source types with at least min_events labelled M_post events, sorted."""
    types = [m["source_type"] for m in meta if m["arm"] == POST and m["source_type"]]
    return sorted(t for t in set(types) if types.count(t) >= min_events)


def splits(meta: list[dict]) -> dict[str, np.ndarray]:
    """The binary splits of the M_post events: split -> class of every event,
    0 / 1 in the order of SPLITS, -1 for M_base events and for events the split
    has no value for.
        code     labels.jsonl source_type == "code" against every other label
        dup      events.jsonl `count` (copies of the span in the corpus) above
                 against at or below the median over these M_post events
        generic  the hand label (meta "generic": True / False, None = not labelled)"""
    post = np.array([m["arm"] == POST for m in meta])
    count = np.array([np.nan if m.get("count") is None else m["count"] for m in meta], dtype=float)
    med = np.median(count[post & np.isfinite(count)]) if (post & np.isfinite(count)).any() else np.nan
    cls = {"code": [m["source_type"] == "code" if m["source_type"] else None for m in meta],
           "dup": [None if np.isnan(c) else c > med for c in count],
           "generic": [m.get("generic") for m in meta]}
    return {k: np.where(post, [-1 if v is None else int(v) for v in vals], -1) for k, vals in cls.items()}


def decode(D: dict, meta: list[dict], primary: int, cfg: dict, pc: dict) -> dict:
    """split -> held-out AUROC (heldout_auroc) of class 1 against class 0 per
    layer, with a bootstrap over event groups, for
        span      the events' span activations
        negative  the matched negatives, labelled with their event's class: the
                  baseline for what the prompt alone gives away
        shuffled  span activations with the labels permuted between groups
                  (permute_groups; primary layer only; `p_shuffled` is the
                  permutation p-value)
    and span - negative with its interval and bootstrap p-value. `balanced_acc`
    (scores thresholded at 0, no interval) is kept for reference only: see the
    module docstring. A split is skipped if a class has fewer than
    cfg min_group_events events or nothing can be held out."""
    lo, out = cfg.get("min_group_events", 8), {}
    for name, cls in splits(meta).items():
        sel = cls >= 0
        y, groups = cls[sel], np.array([m["group"] for m in meta])[sel]
        res = out[name] = {"classes": list(SPLITS[name]), "n_events": np.bincount(y, minlength=2).tolist(),
                           "n_groups": len(set(groups)), "chance": 0.5}
        if min(res["n_events"]) < lo:
            res["skipped"] = f"a class has fewer than {lo} events"
            continue
        folds = group_folds(groups, pc["folds"], cfg["seed"])
        if len(set(folds)) < 2:
            res["skipped"] = "all events are in one group: nothing can be held out"
            continue
        boot = lambda stat: bootstrap(stat, groups, cfg["n_boot"], cfg["seed"])
        level = lambda stat: {k: v for k, v in boot(stat).items() if k != "p"}   # that p would test AUROC = 0
        score = lambda X, labels: cv_scores(X, labels, folds, 2, pc["C"]) @ np.array([-1, 1], dtype=np.float32)
        res["layers"] = {}
        for l, layer in enumerate(D["layers"].tolist()):
            X = D["acts_E"][sel, l]
            hit, miss = score(X, y), score(D["acts_N"][sel, l], y)
            auc = lambda s, ix: heldout_auroc(y[ix], s[ix], folds[ix])
            r = {"span": level(lambda ix: auc(hit, ix)), "negative": level(lambda ix: auc(miss, ix)),
                 "span_minus_negative": boot(lambda ix: auc(hit, ix) - auc(miss, ix)),
                 "balanced_acc": {"span": balanced_accuracy(y, (hit > 0).astype(int)),
                                  "negative": balanced_accuracy(y, (miss > 0).astype(int))}}
            if layer == primary:
                rng = np.random.default_rng(cfg["seed"])
                perms = [permute_groups(y, groups, rng) for _ in range(cfg["decode"]["n_perm"])]
                null = np.array([heldout_auroc(ys, score(X, ys), folds) for ys in perms])
                r["shuffled"] = {"mean": float(np.nanmean(null)), "q95": float(np.nanpercentile(null, 95))}
                r["p_shuffled"] = float((1 + (null >= r["span"]["est"]).sum()) / (len(null) + 1))
            res["layers"][layer] = r
    return out
