"""I3 (memorization probe), I4 (controls) and I2 (source vectors), all computed on
CPU from the saved token signals. Every array of directions is (L, d) with rows in
the order of the `layers` entry saved next to it."""
from __future__ import annotations

import random
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from phase1.common import read_jsonl

from .acts import span_mask
from .signals import load_signals, window


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def auroc(y, s) -> float:
    """P(score of a positive > score of a negative), ties counted half."""
    y = np.asarray(y, dtype=bool)
    n1, n0 = y.sum(), (~y).sum()
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def group_folds(groups, k: int, seed: int) -> np.ndarray:
    """Fold index (0..k-1) per sample; all samples of a group share a fold, so no
    group is ever on both sides of a train/test split."""
    uniq = sorted(set(groups))
    random.Random(seed).shuffle(uniq)
    fold = {g: i % k for i, g in enumerate(uniq)}
    return np.array([fold[g] for g in groups])


def fit_logreg(X, y, C: float):
    """L2 logistic regression on standardised features, returned in raw activation
    space: score = X @ w + b."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=2000).fit((X - mu) / sd, y)
    w = clf.coef_[0] / sd
    return w, float(clf.intercept_[0] - mu @ w)


def fit_mean_diff(X, y):
    """Difference of class means, thresholded halfway between them."""
    m1, m0 = X[y == 1].mean(0), X[y == 0].mean(0)
    w = m1 - m0
    return w, float(-w @ (m1 + m0) / 2)


def cv_scores(X, y, groups, fit, k: int, seed: int) -> np.ndarray:
    """Held-out score for every sample: each fold is scored by a probe fitted on
    the other folds. Scores include the bias so folds can be pooled."""
    folds, s = group_folds(groups, k, seed), np.empty(len(y))
    for f in range(k):
        te = folds == f
        w, b = fit(X[~te], y[~te])
        s[te] = X[te] @ w + b
    return s


def auroc_ci(y, s, groups, n_boot: int, seed: int) -> list[float]:
    """[AUROC, 2.5%, 97.5%] with a bootstrap that resamples whole groups."""
    y, s = np.asarray(y), np.asarray(s)
    members = [np.flatnonzero(np.asarray(groups) == g) for g in sorted(set(groups))]
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n_boot):
        ix = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        if 0 < y[ix].sum() < len(ix):
            boot.append(auroc(y[ix], s[ix]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [auroc(y, s), float(lo), float(hi)]


def fit_probes(X: np.ndarray, y: np.ndarray, groups, pc: dict, seed: int) -> dict:
    """Both probe kinds at every layer of X (L, N, d). Per kind: w (L, d), b (L,),
    direction = unit(w), and auroc (L, 3) = cross-validated [AUROC, lo, hi] with
    folds and bootstrap by group. w and b are fitted on all the data."""
    out = {}
    for kind, fit in (("logreg", partial(fit_logreg, C=pc["C"])), ("mean_diff", fit_mean_diff)):
        wb = [fit(Xl, y) for Xl in X]
        w = np.stack([w for w, _ in wb])
        au = [auroc_ci(y, cv_scores(Xl, y, groups, fit, pc["folds"], seed), groups, pc["n_boot"], seed) for Xl in X]
        out[kind] = {"w": torch.tensor(w, dtype=torch.float32), "b": torch.tensor([b for _, b in wb]),
                     "direction": torch.tensor(unit(w), dtype=torch.float32), "auroc": torch.tensor(au)}
    return out


def sig_layers(sig_dir: Path) -> tuple[list[int], int]:
    """(layers, width) of the saved token signals."""
    files = sorted(Path(sig_dir).glob("*.npz"))
    assert files, f"no token signals in {sig_dir}: run the token_signals stage first"
    with np.load(files[0]) as z:
        return z["layers"].tolist(), z["acts"].shape[-1]


def doc_group(event: dict) -> str:
    """Split key: the first source document. Events whose document could not be
    retrieved are their own group."""
    docs = event["source_docs"]
    return f"doc:{docs[0]['doc_ix']}" if docs else f"event:{event['event_id']}"


def event_groups(events: list[dict]) -> list[str]:
    """Split key per event for I3. Events are linked when they share any retrieved
    source document or the same prompt, and each connected set is one group. The
    prompt matters because overlapping spans of one generation are separate events
    (often with different first documents) and negatives come from sibling samples
    of the prompt: split by `doc_group` alone, the same tokens land on both sides."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x
    for e in events:
        root = find(f"event:{e['event_id']}")
        keys = [f"doc:{d['doc_ix']}" for d in e["source_docs"]]
        if e.get("prompt_id"):
            keys.append(f"prompt:{e['prompt_id']}")
        for k in keys:
            parent[find(k)] = root
    return [find(f"event:{e['event_id']}") for e in events]


def event_pairs(p1: Path, sig_dir: Path, arm: str) -> list[tuple[dict, dict, dict]]:
    """(event, span tokens, matched-negative tokens) for every event of `arm` whose
    span and negative both have token signals (see signals.window)."""
    negs = {r["event_id"]: r for r in read_jsonl(p1 / "negatives.jsonl")}
    out = []
    for e in read_jsonl(p1 / "events.jsonl"):
        if e["arm"] != arm or e["event_id"] not in negs:
            continue
        pos, neg = window(sig_dir, e), window(sig_dir, negs[e["event_id"]])
        if pos is not None and neg is not None and len(pos["ids"]) and len(neg["ids"]):
            out.append((e, pos, neg))
    return out


def build_mem_probe(pairs: list, layers: list[int], pc: dict, seed: int) -> dict:
    """I3. Positives are span tokens, negatives the tokens of the matched windows;
    a negative shares its event's group, and groups (`event_groups`) join events
    with a common source document or prompt, so no document or generation is on
    both sides of a split. `n_docs` is the number of such groups.

    Besides the probes: the AUROC of plain log-probability and of negative entropy
    on the same tokens, and `m_t`, which is "probe" only if the logistic probe at
    its best layer beats log-probability. The best layer is chosen on the same
    cross-validated numbers, so that comparison favours the probe slightly."""
    X = np.concatenate([w["acts"] for _, p, n in pairs for w in (p, n)], axis=1)
    y = np.concatenate([np.full(len(w["ids"]), lab) for _, p, n in pairs for w, lab in ((p, 1), (n, 0))])
    by_event = event_groups([e for e, _, _ in pairs])
    groups = np.concatenate([[g] * (len(p["ids"]) + len(n["ids"])) for g, (_, p, n) in zip(by_event, pairs)])
    out = fit_probes(X, y, groups, pc, seed)
    for key, name, sign in (("auroc_logprob", "logprob", 1), ("auroc_neg_entropy", "entropy", -1)):
        s = sign * np.concatenate([w[name] for _, p, n in pairs for w in (p, n)])
        out[key] = auroc_ci(y, s, groups, pc["n_boot"], seed)
    best = int(out["logreg"]["auroc"][:, 0].argmax())
    out.update(layers=layers, best_layer=layers[best], n_events=len(pairs), n_docs=len(set(groups)),
               n_tokens=[int(y.sum()), int((1 - y).sum())],
               m_t="probe" if out["logreg"]["auroc"][best, 0] > out["auroc_logprob"][0] else "logprob")
    return out


def register_tokens(gens: list[dict], spans: dict[str, list], sig_dir: Path, rc: dict, seed: int):
    """Up to tokens_per_gen random tokens outside every detected span from each
    expository (y = 1) or conversational (y = 0) generation -> X (L, N, d), y, prompt ids.
    A generation that has not been matched is skipped unless allow_unmatched."""
    rng, X, y, groups = np.random.default_rng(seed), [], [], []
    for g in gens:
        label = 1 if g["type"] in rc["expository"] else 0 if g["type"] in rc["conversational"] else None
        sig = load_signals(sig_dir, g["gen_id"])
        if label is None or sig is None or (g["gen_id"] not in spans and not rc["allow_unmatched"]):
            continue
        free = np.ones(len(sig["ids"]), dtype=bool)
        for s in spans.get(g["gen_id"], []):
            free &= ~span_mask(sig["offsets"], s["char_start"], s["char_end"])
        ix = np.sort(rng.permutation(np.flatnonzero(free))[:rc["tokens_per_gen"]])
        X.append(sig["acts"][:, ix].astype(np.float32))
        y += [label] * len(ix)
        groups += [g["prompt_id"]] * len(ix)
    return (np.concatenate(X, axis=1) if X else None), np.array(y), np.array(groups)


def build_controls(gens: list[dict], spans: dict[str, list], sig_dir: Path, cfg: dict) -> dict:
    """I4. `random`: (L, n, d) unit directions (rescale to the norm of whatever they
    are compared with). `register`: probes whose direction points to expository
    text, cross-validated by prompt; None until both registers have enough prompts."""
    layers, d = sig_layers(sig_dir)
    rnd = np.random.default_rng(cfg["seed"]).standard_normal((len(layers), cfg["random_directions"], d))
    out = {"layers": layers, "random": torch.tensor(unit(rnd), dtype=torch.float32), "register": None}
    X, y, groups = register_tokens(gens, spans, sig_dir, cfg["register"], cfg["seed"])
    n_prompts = [len(set(groups[y == c])) for c in (1, 0)] if len(y) else [0, 0]
    if min(n_prompts) >= cfg["probe"]["folds"]:
        out["register"] = fit_probes(X, y, groups, cfg["probe"], cfg["seed"])
    out["register_prompts"] = n_prompts
    return out


def build_source_vectors(pairs: list, labels: dict[str, dict], layers: list[int], min_events: int,
                         axis: dict | None) -> dict:
    """I2. source_type[type] = mean over that type's events of (mean span activation
    - mean matched-negative activation), every event weighted equally, for types
    with >= min_events events; `all` is the same over every event. From the I1 run:
    human_writer and authors[name] = that role's vector - the default vector."""
    diff = {e["event_id"]: p["acts"].mean(1) - n["acts"].mean(1) for e, p, n in pairs}      # (L, d) each
    by_type: dict[str, list] = {}
    for eid in diff:
        if eid in labels:
            by_type.setdefault(labels[eid]["source_type"], []).append(diff[eid])
    vec = lambda rows: torch.tensor(np.mean(rows, axis=0), dtype=torch.float32)
    out = {"layers": layers,
           "all": vec(list(diff.values())) if diff else None,
           "source_type": {t: vec(v) for t, v in by_type.items() if len(v) >= min_events},
           "n_events": {t: len(v) for t, v in by_type.items()},
           "n_by_author": dict(Counter(labels[eid].get("author") for eid in diff if eid in labels)),
           "human_writer": None, "authors": {}}
    if axis is not None:
        assert axis["layers"] == layers, "axis.pt and token signals use different layers"
        for role, v in axis["role_vectors"].items():
            if role == "human_writer":
                out["human_writer"] = v - axis["default_mean"]
            elif role.startswith("author:"):
                out["authors"][role[len("author:"):]] = v - axis["default_mean"]
    return out
