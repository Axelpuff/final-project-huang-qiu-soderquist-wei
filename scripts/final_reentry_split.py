"""Item 7 of docs/final-runs-todo.md: is "rarity is no shield" an overlap or length effect?

Greedy re-entry is Phase 4b's `none` perturbation: the answer is cut just before the span and
continued greedily; `reproduced` = the whole span comes out again (data/phase4/perturb.jsonl,
355 events after phase4.common.select_events). The poster compares events by corpus count:
singletons re-enter 20 of 65, events with > 100 copies 12 of 27. This script splits the same
rates by

  - span length (characters),
  - overlap: whether the event overlaps another span of the same generation, counting
    (a) other events (any length, including the shorter ones select_events dropped) and
    (b) any detected span (events, `short` and `prompt_copy` spans),
  - position of the span in the answer (character offset),

and fits a logistic regression of re-entry on log count, length, overlap and position, with a
bootstrap over prompts (the Phase 3 grouping unit is prompt or source; prompt is used here).

CPU only, committed files only. Writes data/finalruns/reentry_split.json and prints a summary.
Run:  .venv/bin/python scripts/final_reentry_split.py
"""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/finalruns/reentry_split.json"
N_BOOT = 2000


def L(p):
    return [json.loads(l) for l in open(ROOT / p)]


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def logit_fit(X, y, ridge=1e-6, iters=50):
    """Logistic regression by Newton's method (intercept in X[:, 0])."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def overlaps(a, b):
    return a["char_start"] < b["char_end"] and b["char_start"] < a["char_end"]


def main():
    events = [e for e in L("data/phase1/events.jsonl") if e["arm"] == "olmo_post"]
    ev = {e["event_id"]: e for e in events}
    spans = {r["gen_id"]: r["spans"] for r in L("data/phase1/spans.jsonl")}
    by_gen = collections.defaultdict(list)
    for e in events:
        by_gen[e["gen_id"]].append(e)
    rows = []
    for r in L("data/phase4/perturb.jsonl"):
        if r["perturbation"] != "none":
            continue
        e = ev[r["event_id"]]
        other_ev = [o for o in by_gen[e["gen_id"]] if o["event_id"] != e["event_id"] and overlaps(e, o)]
        other_sp = [s for s in spans.get(e["gen_id"], [])
                    if not (s["char_start"] == e["char_start"] and s["char_end"] == e["char_end"]) and overlaps(e, s)]
        rows.append({
            "event_id": e["event_id"], "prompt": e["prompt"], "count": e["count"], "n_chars": e["n_chars"],
            "char_start": e["char_start"], "reproduced": bool(r["reproduced"]),
            "ov_event": bool(other_ev), "ov_span": bool(other_sp),
        })

    count_bins = [(1, 1, "1"), (2, 10, "2-10"), (11, 100, "11-100"), (101, 10**12, ">100")]
    len_bins = [(0, 99, "80-99"), (100, 149, "100-149"), (150, 10**9, ">=150")]
    pos_bins = [(0, 0, "answer start"), (1, 299, "1-299"), (300, 799, "300-799"), (800, 10**9, ">=800")]

    def rate(sub):
        k, n = sum(r["reproduced"] for r in sub), len(sub)
        return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": wilson(k, n)}

    def split(key, bins, sub):
        return {lab: rate([r for r in sub if lo <= r[key] <= hi]) for lo, hi, lab in bins}

    res = {"n_events": len(rows), "overall": rate(rows)}
    res["by_count"] = split("count", count_bins, rows)
    res["by_length"] = split("n_chars", len_bins, rows)
    res["by_position"] = split("char_start", pos_bins, rows)
    for ov in ("ov_event", "ov_span"):
        res[f"by_{ov}"] = {str(v): rate([r for r in rows if r[ov] == v]) for v in (False, True)}
        res[f"count_x_{ov}"] = {str(v): split("count", count_bins, [r for r in rows if r[ov] == v])
                                for v in (False, True)}
    res["count_x_length"] = {lab: split("count", count_bins, [r for r in rows if lo <= r["n_chars"] <= hi])
                             for lo, hi, lab in len_bins}
    # composition of the count bins: are singletons longer / more often overlapping?
    res["count_bin_composition"] = {
        lab: {"n": len(sub := [r for r in rows if lo <= r["count"] <= hi]),
              "median_chars": float(np.median([r["n_chars"] for r in sub])) if sub else None,
              "share_ov_event": round(np.mean([r["ov_event"] for r in sub]), 3) if sub else None,
              "share_ov_span": round(np.mean([r["ov_span"] for r in sub]), 3) if sub else None,
              "share_at_start": round(np.mean([r["char_start"] == 0 for r in sub]), 3) if sub else None}
        for lo, hi, lab in count_bins}
    all_single = [e for e in events if e["count"] == 1]
    res["singletons_all_events"] = {
        "n": len(all_single),
        "overlap_other_event": sum(any(o["event_id"] != e["event_id"] and overlaps(e, o) for o in by_gen[e["gen_id"]])
                                   for e in all_single)}

    # logistic regression: re-entry ~ log10 count + length/100 + overlap + log1p(position)
    names = ["intercept", "log10_count", "chars_per_100", "overlaps_span", "log10_1p_position"]

    def design(sub):
        return np.array([[1, math.log10(r["count"]), r["n_chars"] / 100, float(r["ov_span"]),
                          math.log10(1 + r["char_start"])] for r in sub])

    X, y = design(rows), np.array([r["reproduced"] for r in rows], float)
    b = logit_fit(X, y)
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["prompt"]].append(i)
    keys = list(groups)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        boots.append(logit_fit(X[idx], y[idx]))
    boots = np.array(boots)
    res["logit"] = {"n_prompts": len(keys), "coef": {n: {"est": round(float(b[i]), 3),
                    "ci95": [round(float(np.percentile(boots[:, i], 2.5)), 3),
                             round(float(np.percentile(boots[:, i], 97.5)), 3)]} for i, n in enumerate(names)}}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))

    f = lambda d: f"{d['k']}/{d['n']} ({100 * d['rate']:.0f}%)" if d["n"] else "-"
    print(f"events with a `none` row: {len(rows)}; re-entered {f(res['overall'])}")
    print("by count:   ", {k: f(v) for k, v in res["by_count"].items()})
    print("by length:  ", {k: f(v) for k, v in res["by_length"].items()})
    print("by position:", {k: f(v) for k, v in res["by_position"].items()})
    for ov in ("ov_event", "ov_span"):
        print(f"by {ov}:", {k: f(v) for k, v in res[f"by_{ov}"].items()})
        for v in ("False", "True"):
            print(f"   count | {ov}={v}:", {k: f(x) for k, x in res[f"count_x_{ov}"][v].items()})
    for lab, d in res["count_x_length"].items():
        print(f"   count | length {lab}:", {k: f(x) for k, x in d.items()})
    print("composition:", json.dumps(res["count_bin_composition"]))
    print("singletons among all M_post events:", res["singletons_all_events"])
    print("logit:", json.dumps(res["logit"]["coef"]))


if __name__ == "__main__":
    main()
