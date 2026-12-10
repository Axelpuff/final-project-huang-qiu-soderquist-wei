"""Summary of the final runs (docs/final-runs-todo.md, items 1, 2, 3 and 6). CPU only.

  1  base_vs_post   M_base against M_post on the same prompt types (encyclopedia, tutorial), on every
                    base generation matched so far (data/finalruns/base_match/spans.jsonl): overlap rate,
                    events per generation, median event length, with and without repetition loops, and
                    a bootstrap over prompts for the base - post difference in overlap rate.
  2  steer_mem      Phase 4c's memorization-direction arms, now matched (data/phase4/steer/spans.jsonl).
  3  steer_rand     random-direction and register-direction arms (data/finalruns/steer_rand/).
                    For 2 and 3: overlap rate, events per generation, entropy and log-probability per arm,
                    and the difference from steer_none with a bootstrap over prompts, paired across arms
                    (both directories use the same 24 prompts x 2 samples). Once the second unsteered
                    draw (steer_none_r2, data/finalruns/steer_none2/) is matched: every arm also
                    against both unsteered draws pooled (diff_vs_pooled_none).
  6  resample       per event, the share of 10 samples at T = 0.7 that re-enter the span
                    (data/finalruns/resample.jsonl), by corpus count, length, overlap and position, beside
                    Phase 4b's greedy 0/1 re-entry.

Sections whose inputs are missing are skipped. Writes data/finalruns/summary.json.
Run:  .venv/bin/python scripts/final_summary.py
"""
from __future__ import annotations

import collections
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase1.common import load_config, read_jsonl  # noqa: E402
from phase1.match import classify  # noqa: E402

FR = ROOT / "data/finalruns"
P1, P4S = ROOT / "data/phase1", ROOT / "data/phase4/steer"
L_CHARS, F_MAX = 50, 1000
N_BOOT, SEED = 2000, 0


def covered(row: dict) -> int:
    """Characters inside matches, as phase1.report.overlap_stats counts them."""
    c = set()
    for s in row["spans"]:
        if s["n_chars"] >= L_CHARS and s["n_chars"] - s["prompt_lcs"] >= L_CHARS:
            c.update(range(s["char_start"], s["char_end"]))
    return len(c)


def events_of(row: dict) -> list[dict]:
    return [s for s in row["spans"] if classify(s, l_chars=L_CHARS, f_max=F_MAX) == "event"]


def looped(text: str, k: int = 40, reps: int = 3) -> bool:
    """A repetition loop: some k-character substring occurs at least `reps` times."""
    seen = collections.Counter(text[i:i + k] for i in range(0, max(0, len(text) - k), 5))
    return any(v >= reps and len(set(s)) > 5 for s, v in seen.items())


def boot_ci(groups: dict, stat, n=N_BOOT, seed=SEED):
    keys = list(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        v = stat(pick)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def rate(rows):
    ch = sum(r["n_chars"] for r in rows)
    return sum(covered(r) for r in rows) / ch if ch else None


def arm_stats(gens: list[dict], spans: dict, sigs: dict) -> dict:
    m = [spans[g["gen_id"]] for g in gens if g["gen_id"] in spans]
    ev = [s for r in m for s in events_of(r)]
    sg = [sigs[g["gen_id"]] for g in gens if g["gen_id"] in sigs]
    return {"n": len(gens), "matched": len(m),
            "overlap_rate": round(rate(m), 4) if m else None,
            "events_per_gen": round(len(ev) / len(m), 3) if m else None,
            "median_event_chars": float(np.median([s["n_chars"] for s in ev])) if ev else None,
            "entropy": round(float(np.mean([s["entropy"] for s in sg])), 3) if sg else None,
            "logprob": round(float(np.mean([s["logprob"] for s in sg])), 3) if sg else None}


# ---------------------------------------------------------------- 1
def base_vs_post() -> dict | None:
    path = FR / "base_match/spans.jsonl"
    if not path.exists():
        return None
    base = {g["gen_id"]: g for g in read_jsonl(P1 / "gens_olmo_base.jsonl")}
    post = {g["gen_id"]: g for g in read_jsonl(P1 / "gens_olmo_post.jsonl")}
    bspans = {r["gen_id"]: r for r in read_jsonl(path)}
    pspans = {r["gen_id"]: r for r in read_jsonl(P1 / "spans.jsonl") if r["gen_id"] in post}
    out = {"n_base_matched": len(bspans), "n_base_total": len(base)}
    for t in ("encyclopedia", "tutorial", "both"):
        types = ("encyclopedia", "tutorial") if t == "both" else (t,)
        b = [bspans[i] for i, g in base.items() if i in bspans and g["type"] in types]
        p = [pspans[i] for i, g in post.items() if i in pspans and g["type"] in types]
        loops = [r["gen_id"] for r in b if looped(base[r["gen_id"]]["completion"])]
        b_noloop = [r for r in b if r["gen_id"] not in loops]

        def summ(rows):
            ev = [s for r in rows for s in events_of(r)]
            return {"gens": len(rows), "overlap_rate": round(rate(rows), 4) if rows else None,
                    "events_per_gen": round(len(ev) / len(rows), 3) if rows else None,
                    "median_event_chars": float(np.median([s["n_chars"] for s in ev])) if ev else None,
                    "gens_with_event": sum(bool(events_of(r)) for r in rows)}
        res = {"base": summ(b), "base_no_loops": summ(b_noloop), "post": summ(p), "base_loop_gen_ids": loops}
        # bootstrap over prompts (base and post prompts resampled separately: the base prompts are a subset)
        if b and p:
            gb, gp = collections.defaultdict(list), collections.defaultdict(list)
            for r in b:
                gb[base[r["gen_id"]]["prompt"]].append(r)
            for r in p:
                gp[post[r["gen_id"]]["prompt"]].append(r)
            rng = np.random.default_rng(SEED)
            kb, kp = list(gb), list(gp)
            d = []
            for _ in range(N_BOOT):
                rb = [x for i in rng.integers(0, len(kb), len(kb)) for x in gb[kb[i]]]
                rp = [x for i in rng.integers(0, len(kp), len(kp)) for x in gp[kp[i]]]
                d.append(rate(rb) - rate(rp))
            res["diff_overlap_rate"] = round(rate(b) - rate(p), 4)
            res["diff_ci95"] = [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
            res["n_prompts"] = {"base": len(kb), "post": len(kp)}
            # same prompts only: post generations of the prompts the base model got
            ps = [r for r in p if post[r["gen_id"]]["prompt"] in gb]
            res["post_same_prompts"] = summ(ps)
        out[t] = res
    return out


# ---------------------------------------------------------------- 2, 3
def steering(dirs: list[Path]) -> dict | None:
    gens, spans, sigs = {}, {}, {}
    for d in dirs:
        if not (d / "spans.jsonl").exists():
            continue
        spans.update({r["gen_id"]: r for r in read_jsonl(d / "spans.jsonl")})
        sigs.update({r["gen_id"]: r for r in read_jsonl(d / "signals.jsonl")})
        conds = json.loads((d / "conditions.json").read_text())
        for arm in conds:
            gens[arm] = read_jsonl(d / f"gens_{arm}.jsonl")
    if "steer_none" not in gens:
        return None
    res = {arm: arm_stats(g, spans, sigs) for arm, g in gens.items()}
    none = {(g["prompt_id"], g["sample_idx"]): g for g in gens["steer_none"]}
    for arm, g in gens.items():
        if arm == "steer_none" or not all(x["gen_id"] in spans for x in g):
            continue
        by_prompt = collections.defaultdict(lambda: ([], []))
        for x in g:
            n = none[(x["prompt_id"], x["sample_idx"])]
            by_prompt[x["prompt_id"]][0].append(spans[x["gen_id"]])
            by_prompt[x["prompt_id"]][1].append(spans[n["gen_id"]])

        def diff(keys):
            a = [r for k in keys for r in by_prompt[k][0]]
            b = [r for k in keys for r in by_prompt[k][1]]
            return rate(a) - rate(b)
        res[arm]["diff_vs_none"] = round(diff(list(by_prompt)), 4)
        res[arm]["diff_vs_none_ci95"] = boot_ci(by_prompt, diff)
    # second unsteered draw (data/finalruns/steer_none2): every arm against both draws pooled
    if "steer_none_r2" in gens and all(x["gen_id"] in spans for x in gens["steer_none_r2"]):
        base = collections.defaultdict(list)
        for x in gens["steer_none"] + gens["steer_none_r2"]:
            base[x["prompt_id"]].append(spans[x["gen_id"]])
        res["steer_none_pooled"] = {"overlap_rate": round(rate([r for v in base.values() for r in v]), 4),
                                    "n_gens": sum(map(len, base.values()))}
        for arm, g in gens.items():
            if arm in ("steer_none", "steer_none_r2") or not all(x["gen_id"] in spans for x in g):
                continue
            by_prompt = collections.defaultdict(lambda: ([], []))
            for x in g:
                by_prompt[x["prompt_id"]][0].append(spans[x["gen_id"]])
            for k in by_prompt:
                by_prompt[k][1].extend(base[k])

            def diff(keys):
                return rate([r for k in keys for r in by_prompt[k][0]]) - rate([r for k in keys for r in by_prompt[k][1]])
            res[arm]["diff_vs_pooled_none"] = round(diff(list(by_prompt)), 4)
            res[arm]["diff_vs_pooled_none_ci95"] = boot_ci(by_prompt, diff)
    return res


# ---------------------------------------------------------------- 6
def resample() -> dict | None:
    path = FR / "resample.jsonl"
    if not path.exists():
        return None
    rows = read_jsonl(path)
    per = collections.defaultdict(list)
    for r in rows:
        per[r["event_id"]].append(r["reproduced"])
    ev = {e["event_id"]: e for e in read_jsonl(P1 / "events.jsonl")}
    greedy = {r["event_id"]: r["reproduced"] for r in read_jsonl(ROOT / "data/phase4/perturb.jsonl")
              if r["perturbation"] == "none"}
    by_gen = collections.defaultdict(list)
    for e in ev.values():
        if e["arm"] == "olmo_post":
            by_gen[e["gen_id"]].append(e)

    def ov(e):
        return any(o["event_id"] != e["event_id"] and o["char_start"] < e["char_end"] and e["char_start"] < o["char_end"]
                   for o in by_gen[e["gen_id"]])
    items = [{"event_id": k, "rate": float(np.mean(v)), "n": len(v), "count": ev[k]["count"], "n_chars": ev[k]["n_chars"],
              "char_start": ev[k]["char_start"], "overlap": ov(ev[k]), "greedy": greedy.get(k), "prompt": ev[k]["prompt"]}
             for k, v in per.items()]
    groups = collections.defaultdict(list)
    for it in items:
        groups[it["prompt"]].append(it)

    def mean_ci(sub):
        g = collections.defaultdict(list)
        for it in sub:
            g[it["prompt"]].append(it["rate"])
        return {"n_events": len(sub), "mean_rate": round(float(np.mean([it["rate"] for it in sub])), 4) if sub else None,
                "share_any": round(float(np.mean([it["rate"] > 0 for it in sub])), 4) if sub else None,
                "ci95": boot_ci(g, lambda ks: float(np.mean([x for k in ks for x in g[k]]))) if len(g) > 1 else None}
    bins = {"count": [(1, 1, "1"), (2, 10, "2-10"), (11, 100, "11-100"), (101, 10**12, ">100")],
            "n_chars": [(0, 99, "80-99"), (100, 149, "100-149"), (150, 10**9, ">=150")],
            "char_start": [(0, 299, "0-299"), (300, 799, "300-799"), (800, 10**9, ">=800")]}
    out = {"n_events": len(items), "samples_per_event": int(np.median([it["n"] for it in items])),
           "overall": mean_ci(items)}
    for key, bs in bins.items():
        out[f"by_{key}"] = {lab: mean_ci([it for it in items if lo <= it[key] <= hi]) for lo, hi, lab in bs}
        out[f"by_{key}_no_overlap"] = {lab: mean_ci([it for it in items if lo <= it[key] <= hi and not it["overlap"]])
                                       for lo, hi, lab in bs}
    out["by_overlap"] = {str(v): mean_ci([it for it in items if it["overlap"] == v]) for v in (False, True)}
    gk = [it for it in items if it["greedy"] is not None]
    out["vs_greedy"] = {"greedy_reproduced": mean_ci([it for it in gk if it["greedy"]]),
                        "greedy_not_reproduced": mean_ci([it for it in gk if not it["greedy"]])}
    # rank correlation of per-event rate with log count
    x = np.array([math.log10(it["count"]) for it in items])
    y = np.array([it["rate"] for it in items])
    rk = lambda a: np.argsort(np.argsort(a))
    out["spearman_rate_logcount"] = round(float(np.corrcoef(rk(x), rk(y))[0, 1]), 4)
    out["spearman_rate_logcount_ci95"] = boot_ci(
        groups, lambda ks: float(np.corrcoef(rk(np.array([math.log10(it["count"]) for k in ks for it in groups[k]])),
                                             rk(np.array([it["rate"] for k in ks for it in groups[k]])))[0, 1]))
    return out


def main():
    res = {"base_vs_post": base_vs_post(),
           "steering": steering([P4S, FR / "steer_rand", FR / "steer_none2"]),
           "resample": resample()}
    (FR / "summary.json").write_text(json.dumps(res, indent=1))
    b = res["base_vs_post"]
    if b:
        print(f"[1] base matched {b['n_base_matched']}/{b['n_base_total']}")
        for t in ("encyclopedia", "tutorial", "both"):
            r = b[t]
            f = lambda s: f"{s['gens']} gens, overlap {s['overlap_rate']}, ev/gen {s['events_per_gen']}, median {s['median_event_chars']}"
            print(f"  {t}: base {f(r['base'])} | no loops {f(r['base_no_loops'])} | post {f(r['post'])} | "
                  f"diff {r.get('diff_overlap_rate')} {r.get('diff_ci95')} | loops {len(r['base_loop_gen_ids'])}")
    s = res["steering"]
    if s:
        print("[2,3] steering")
        for arm, r in s.items():
            if arm == "steer_none_pooled":
                print(f"  pooled unsteered: overlap {r['overlap_rate']} over {r['n_gens']} gens")
                continue
            print(f"  {arm:20s} matched {r['matched']:>2}/{r['n']}  overlap {r['overlap_rate']}  ev/gen {r['events_per_gen']}  "
                  f"H {r['entropy']}  lp {r['logprob']}  diff {r.get('diff_vs_none')} {r.get('diff_vs_none_ci95')}"
                  + (f"  vs pooled {r['diff_vs_pooled_none']} {r['diff_vs_pooled_none_ci95']}" if "diff_vs_pooled_none" in r else ""))
    r = res["resample"]
    if r:
        print(f"[6] resample: {r['n_events']} events x {r['samples_per_event']}: {r['overall']}")
        for k in ("by_count", "by_count_no_overlap", "by_n_chars", "by_char_start", "by_overlap", "vs_greedy"):
            print(f"  {k}: " + ", ".join(f"{lab} {v['mean_rate']} (n={v['n_events']})" for lab, v in r[k].items()))
        print(f"  spearman(rate, log count) {r['spearman_rate_logcount']} {r['spearman_rate_logcount_ci95']}")


if __name__ == "__main__":
    main()
