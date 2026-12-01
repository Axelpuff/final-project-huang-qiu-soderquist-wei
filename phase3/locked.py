"""Event-locked signals (RQ2, and the trajectories for RQ3).

`collect` turns Phase 2's token signals into per-event arrays; everything after
it is numpy on those arrays.

Conventions
  t0, t1    first token of a span and the first token after it (the spec's
            s = y[t0:t1]), in model tokens, found from character offsets.
  onset     window aligned on t0: index 0 is the first span token.
  offset    window aligned on t1: index -1 is the last span token, 0 the first
            token after the span.
  signals   keep Phase 2's alignment. For projections, index t is the residual
            where token t is the input, so the state that *emitted* the first span
            token is onset index -1. logprob / entropy at t are about predicting
            token t, so onset index 0 is the first reproduced token itself.
  missing   a window position is NaN if it falls outside the generation, beyond
            the far end of the span it is locked to (onset windows stop at t1,
            offset windows start at t0), or inside another detected span. Averages
            are over the events present at each position; the count is reported.
A matched negative gets exactly the same treatment, with its window as the "span".
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from phase1.common import ROOT, read_jsonl
from phase2.acts import projection, span_mask
from phase2.probes import event_groups, event_pairs, fit_logreg, group_folds, sig_layers, unit
from phase2.signals import load_signals

from .decode import POST, SPLITS, kept_types, ovr_fit, splits
from .stats import add_holm, bootstrap, nanmean, null_summary

BASE = "olmo_base"
UNIT = ("p", "p_noreg", "register", "human_writer")     # projections on unit directions: the random null applies
GENERIC_COL = "YOUR_generic_phrasing (y/n)"             # column of the hand-label sheets


def locked(x: np.ndarray, anchor: int, w: int, valid: np.ndarray) -> np.ndarray:
    """x (..., T) -> (..., 2w + 1): entry w + k is x[..., anchor + k], NaN where
    that index is outside 0..T-1 or not `valid`."""
    idx = anchor + np.arange(-w, w + 1)
    ok = (idx >= 0) & (idx < x.shape[-1])
    ok[ok] = valid[idx[ok]]
    out = np.full(x.shape[:-1] + (2 * w + 1,), np.nan, dtype=np.float32)
    out[..., ok] = x[..., idx[ok]]
    return out


def token_range(offsets: np.ndarray, row: dict) -> tuple[int, int]:
    """(t0, t1) of the tokens overlapping row's character range."""
    ix = np.flatnonzero(span_mask(offsets, row["char_start"], row["char_end"]))
    return int(ix[0]), int(ix[-1]) + 1


def series(sig: dict, dirs: dict, base_logprob: np.ndarray | None) -> tuple[list[str], np.ndarray]:
    """Every scalar per-token signal of one generation -> (names, (S, T)).
    dirs: name -> (W (L, d), b (L,)); gives "<name>@<layer>" = acts @ W + b."""
    T, acts = len(sig["ids"]), sig["acts"].astype(np.float32)
    names, rows = [], []
    for name, (W, b) in dirs.items():
        x = projection(acts, W) + np.asarray(b)[:, None]
        names += [f"{name}@{layer}" for layer in sig["layers"]]
        rows += list(x)
    if base_logprob is None:                                 # collect checks that a base file is about the same tokens
        base_logprob = np.full(T, np.nan)
    return names + ["logprob", "entropy", "logprob_base"], np.stack(rows + [sig["logprob"], sig["entropy"], base_logprob])


def fixed_directions(axis: dict, controls: dict, source: dict | None = None) -> dict[str, np.ndarray]:
    """Unit directions (L, d) that are the same for every event: the Assistant
    axis `p`; the register probe; `p_noreg`, the axis with its component along the
    register direction removed and renormalised; the human-writer vector.
    Without a register probe (Phase 2 fits it only once conversational prompts are
    matched) `register` and `p_noreg` do not exist, and that is said."""
    assert controls["layers"] == axis["layers"], "axis.pt and controls.pt use different layers"
    a = axis["axis"].numpy()
    out = {"p": a}
    if controls["register"] is not None:
        r = controls["register"]["logreg"]["direction"].numpy()
        out.update(register=r, p_noreg=unit(a - (a * r).sum(-1, keepdims=True) * r))
    else:
        print("WARNING: controls.pt has no register probe (register: None). The signals `register` and `p_noreg` are "
              "left out, so no result is controlled for register, and RQ6 'adjusted' has no register term. "
              "Rerun phase2 `controls` once the probe can be fitted, then this stage.", flush=True)
    if source is not None and source["human_writer"] is not None:
        assert source["layers"] == axis["layers"], "axis.pt and source_vectors.pt use different layers"
        out["human_writer"] = unit(source["human_writer"].numpy())
    return out


def crossfit_directions(pairs: list, groups: list[str], labels: dict, types: list[str], pc: dict, seed: int) -> dict:
    """event_id -> {"mem_probe": (W, b), "type_true": (W, b)}, each fitted without
    the events of that event's group (`groups`, one per pair), so that the readouts
    are held out when applied to the event's generation and to its negative's.

    mem_probe  span tokens vs matched-negative tokens, as Phase 2's I3 probe.
    type_true  the one-vs-rest score of the event's own source type, from probes
               fitted on span-mean activations; NaN for events of other types."""
    L = pairs[0][1]["acts"].shape[0]
    fold = group_folds(groups, pc["folds"], seed)
    X = np.concatenate([w["acts"] for _, p, n in pairs for w in (p, n)], axis=1)                 # (L, tokens, d)
    y = np.concatenate([np.full(len(w["ids"]), lab) for _, p, n in pairs for w, lab in ((p, 1), (n, 0))])
    tok_fold = np.repeat(fold, [len(p["ids"]) + len(n["ids"]) for _, p, n in pairs])
    M = np.stack([p["acts"].mean(1) for _, p, _ in pairs], axis=1)                              # (L, events, d)
    t = np.array([types.index(s) if s in types else -1
                  for s in (labels.get(e["event_id"], {}).get("source_type") for e, _, _ in pairs)])
    nan = (np.zeros(X.shape[2], dtype=np.float32), np.nan)
    stack = lambda wb: (np.stack([w for w, _ in wb]), np.array([b for _, b in wb], dtype=np.float32))
    mem, typ = {}, {}
    for f in np.unique(fold):
        tr, ev = tok_fold != f, (fold != f) & (t >= 0)
        mem[f] = stack([fit_logreg(X[l][tr], y[tr], pc["C"]) if 0 < y[tr].sum() < tr.sum() else nan for l in range(L)])
        per_layer = [ovr_fit(M[l][ev], t[ev], len(types), pc["C"]) for l in range(L)]
        typ[f] = [stack([(W[c], b[c]) for W, b in per_layer]) for c in range(len(types))]
    none = stack([nan] * L)
    return {e["event_id"]: {"mem_probe": mem[f], "type_true": typ[f][c] if c >= 0 else none}
            for (e, _, _), f, c in zip(pairs, fold, t)}


def generic_labels(label_dir: Path) -> dict[str, bool]:
    """event_id -> hand label "generic phrasing", from every label_check_*.csv and
    generic_labels_*.csv in label_dir (column GENERIC_COL: y / n, any case). A blank
    cell is unlabelled; so is any other value, and those are counted in a message.
    If an event is labelled twice the later file wins."""
    out, odd = {}, 0
    for f in sorted(label_dir.glob("label_check_*.csv")) + sorted(label_dir.glob("generic_labels_*.csv")):
        with open(f, newline="", encoding="utf-8-sig") as h:              # -sig: a sheet saved by Excel starts with a BOM
            for r in csv.DictReader(h):
                v = (r.get(GENERIC_COL) or "").strip().lower()
                if v in ("y", "n"):
                    out[r["event_id"]] = v == "y"
                odd += v not in ("y", "n", "")
    if odd:
        print(f"WARNING: {odd} cells of '{GENERIC_COL}' in {label_dir} are neither y, n nor blank; treated as unlabelled")
    return out


def collect(p1: Path, p2: Path, cfg: dict, pc: dict) -> dict:
    """Arrays for every event of either arm whose span and matched negative both
    have token signals (N events, S signals, L layers, R random directions):
        onset_E, offset_E, onset_N, offset_N   (N, S, 2w + 1)   E = event, N = its negative
        mean_E, mean_N                          (N, S)   mean over the span / negative window
        rand_E, rand_N                          (N, L, R) the same mean for random unit directions
        acts_E, acts_N                          (N, L, d) mean activation
        names (S,), layers (L,), meta           JSON list of per-event dicts
    The cross-fitted readouts exist for M_post events only (NaN for M_base). meta
    "group" is phase2.probes.event_groups over these events: events that share a
    prompt or a source document. It is the unit of every fold and every bootstrap
    resample. meta "count" is the event's corpus count and "generic" its hand label
    (generic_labels; None if it has none): what decode.splits works from."""
    sig_dir, w = p2 / "token_signals", cfg["window"]
    axis, controls = torch.load(p2 / "axis.pt"), torch.load(p2 / "controls.pt")
    source = torch.load(p2 / "source_vectors.pt") if (p2 / "source_vectors.pt").exists() else None
    layers = sig_layers(sig_dir)[0]
    assert axis["layers"] == layers, "axis.pt and token signals use different layers"
    random = controls["random"].numpy()
    fixed = {k: (v, np.zeros(len(layers), dtype=np.float32)) for k, v in fixed_directions(axis, controls, source).items()}
    negs = {r["event_id"]: r for r in read_jsonl(p1 / "negatives.jsonl")}
    labels = {r["event_id"]: r for r in read_jsonl(p1 / "labels.jsonl")}
    generic = generic_labels(ROOT / cfg.get("label_dir", "phase3"))
    spans = {r["gen_id"]: [s for s in r["spans"] if s.get("status") in cfg["mask_spans"]]
             for r in read_jsonl(p1 / "spans.jsonl")}
    # `in negs`: event_pairs read negatives.jsonl itself, and Phase 1 may have rewritten it in between
    pairs = [x for arm in (POST, BASE) for x in event_pairs(p1, sig_dir, arm) if x[0]["event_id"] in negs]
    assert pairs, "no event has token signals for both its span and its negative yet"
    rows = [(e, negs[e["event_id"]]) for e, _, _ in pairs]
    meta = [{"event_id": e["event_id"], "arm": e["arm"], "gen_id": e["gen_id"], "prompt_id": e["prompt_id"],
             "type": e["type"], "group": g, "n_chars": e["n_chars"],
             "source_type": labels.get(e["event_id"], {}).get("source_type"), "count": e.get("count"),
             "generic": generic.get(e["event_id"])}
            for (e, _), g in zip(rows, event_groups([e for e, _ in rows]))]
    types = kept_types(meta, cfg["min_type_events"])
    post = [i for i, m in enumerate(meta) if m["arm"] == POST]
    cross = crossfit_directions([pairs[i] for i in post], [meta[i]["group"] for i in post], labels, types, pc,
                                cfg["seed"]) if post else {}
    nan = (np.zeros_like(random[:, 0]), np.full(len(layers), np.nan, dtype=np.float32))
    out = {f"{k}_{cond}": [] for k in ("onset", "offset", "mean", "rand", "acts") for cond in "EN"}
    base_ok, base_bad = set(), set()                                  # generations with a usable / unusable M_base file
    for event, neg in rows:
        dirs = {**fixed, **cross.get(event["event_id"], {"mem_probe": nan, "type_true": nan})}
        for cond, row in (("E", event), ("N", neg)):
            sig = load_signals(sig_dir, row["gen_id"])
            base = load_signals(p2 / "token_signals_base", row["gen_id"])
            if base is not None:                                      # must score the very tokens of token_signals/
                same = len(base["logprob"]) == len(sig["ids"]) and ("ids" not in base or np.array_equal(base["ids"], sig["ids"]))
                (base_ok if same else base_bad).add(row["gen_id"])
                base = base if same else None
            names, X = series(sig, dirs, None if base is None else base["logprob"])
            t0, t1 = token_range(sig["offsets"], row)
            free = np.ones(X.shape[1], dtype=bool)                    # not inside another detected span
            for s in spans.get(row["gen_id"], []):
                free &= ~span_mask(sig["offsets"], s["char_start"], s["char_end"])
            free[t0:t1] = True
            at = np.arange(X.shape[1])
            mean_act = sig["acts"][:, t0:t1].astype(np.float32).mean(1)
            out[f"onset_{cond}"].append(locked(X, t0, w, free & (at < t1)))
            out[f"offset_{cond}"].append(locked(X, t1, w, free & (at >= t0)))
            out[f"mean_{cond}"].append(X[:, t0:t1].mean(1))
            out[f"rand_{cond}"].append(np.einsum("ld,lrd->lr", mean_act, random))
            out[f"acts_{cond}"].append(mean_act)
    if base_bad:
        print(f"WARNING: token_signals_base/ is tokenized differently from token_signals/ for {len(base_bad)} of "
              f"{len(base_bad) + len(base_ok)} generations that have both; `logprob_base` is left out (NaN) for those. "
              "Regenerate them with phase2 `base_logprob`.", flush=True)
    return {**{k: np.array(v, dtype=np.float32) for k, v in out.items()}, "names": np.array(names),
            "layers": np.array(layers), "meta": json.dumps(meta)}


def subsets(meta: list[dict], cfg: dict) -> dict[str, np.ndarray]:
    """Named subsets of the events: each arm; the two halves of every split in
    decode.splits (post:code, post:prose, post:dup_low, post:dup_high,
    post:generic, post:specific), each if it has at least min_group_events events;
    and, exploratory, the M_post events of each LLM-labelled source type with at
    least min_type_events. (A source type "code" that large is the same events as
    the split's post:code.)"""
    arm = np.array([m["arm"] for m in meta])
    st = np.array([m["source_type"] or "" for m in meta])
    out = {"post": arm == POST, "base": arm == BASE}
    for name, cls in splits(meta).items():
        out.update({f"post:{c}": cls == k for k, c in enumerate(SPLITS[name])
                    if (cls == k).sum() >= cfg.get("min_group_events", 8)})
    out.update({f"post:{t}": (arm == POST) & (st == t) for t in kept_types(meta, cfg["min_type_events"])})
    return {k: v for k, v in out.items() if v.any()}


def contrasts(D: dict, meta: list[dict], primary: int, cfg: dict) -> list[dict]:
    """E - E-minus, paired by event: the mean over events of (signal averaged over
    the span) - (signal averaged over the matched negative window), for every
    group and signal, with a bootstrap over event groups (meta "group"). Group "post-base"
    is that difference for M_post minus that for M_base, on the prompt types the
    base arm was run on. Projections on unit directions also get the random-
    direction null. `p_holm` covers every row at the primary layer plus the
    signals that have no layer."""
    d, dr = D["mean_E"] - D["mean_N"], D["rand_E"] - D["rand_N"]             # (N, S), (N, L, R)
    clusters = np.array([m["group"] for m in meta])
    layers, rows = D["layers"].tolist(), []

    def add(group, sel, stat):
        """stat(x, ix): the statistic of per-event values x (those of `sel`) on rows ix."""
        x = d[sel]
        b = bootstrap(lambda ix: stat(x, ix), clusters[sel], cfg["n_boot"], cfg["seed"])
        null = stat(dr[sel], np.arange(len(x)))                                  # (L, R)
        for s, name in enumerate(D["names"].tolist()):
            if not np.isfinite(b["est"][s]):
                continue
            signal, _, layer = name.partition("@")
            row = {"group": group, "signal": signal, "layer": int(layer) if layer else None,
                   "n": int(np.isfinite(x[:, s]).sum()), **{k: float(v[s]) for k, v in b.items()}}
            if signal in UNIT:
                row.update(null_summary(row["est"], null[layers.index(row["layer"])]))
            rows.append(row)

    groups = subsets(meta, cfg)
    for g, sel in groups.items():
        add(g, sel, lambda x, ix: nanmean(x[ix]))
    if "base" in groups:
        base_types = {m["type"] for m in meta if m["arm"] == BASE}
        sel = np.array([m["type"] in base_types for m in meta])
        post = groups["post"][sel]
        if post.any():
            add("post-base", sel, lambda x, ix: nanmean(x[ix][post[ix]]) - nanmean(x[ix][~post[ix]]))
    add_holm(rows, lambda r: r["layer"] in (None, primary))
    return rows


def trajectories(D: dict, meta: list[dict], cfg: dict) -> dict:
    """Event-locked averages. result[group][lock][signal][cond] = {mean, lo, hi, n},
    each a list over `offsets`; cond is E, N (the matched negatives) or diff
    (E - N, events where both are present). Positions with fewer than
    cfg["min_count"] events are null; n is the number of events at each position."""
    w, names = cfg["window"], D["names"].tolist()
    clusters = np.array([m["group"] for m in meta])
    out = {"offsets": list(range(-w, w + 1)), "groups": {}}
    for g, sel in subsets(meta, cfg).items():
        out["groups"][g] = {"n_events": int(sel.sum())}
        for lock in ("onset", "offset"):
            E, N = D[f"{lock}_E"][sel], D[f"{lock}_N"][sel]
            A = np.stack([E, N, E - N], axis=1)                                 # (n, 3, S, 2w + 1)
            b = bootstrap(lambda ix: nanmean(A[ix]), clusters[sel], cfg["n_boot"], cfg["seed"])
            n = np.isfinite(A).sum(0)
            mean, lo, hi = (np.where(n < cfg["min_count"], np.nan, b[k]) for k in ("est", "lo", "hi"))
            out["groups"][g][lock] = {
                name: {cond: {"mean": mean[c, s], "lo": lo[c, s], "hi": hi[c, s], "n": n[c, s]}
                       for c, cond in enumerate(("E", "N", "diff"))}
                for s, name in enumerate(names) if n[0, s].any()}
    return out
