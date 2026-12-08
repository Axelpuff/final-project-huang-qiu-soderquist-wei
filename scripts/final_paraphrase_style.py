"""Item 8 of docs/final-runs-todo.md: does the paraphraser's style move the Assistant projection?

For each interpolation family (event, paraphraser, order) the full rewrite (k = K) is compared with
the verbatim span (k = 0): change in the span-region mean of the Assistant projection (layer 38),
of the memorization probe (layer 45) and of log-probability. Paraphrasers: the two Phase 4 LLMs
and the 25 human rewrites (data/phase4/interp.jsonl) and OLMo 2 32B Instruct paraphrasing its own
spans (data/finalruns/para/interp.jsonl). If an LLM's style pulled p up by itself, the drop of p
under LLM paraphrase would be smaller than under OLMo's own rewording.

Per source: mean change per event (orders averaged), 95% bootstrap over prompts; and the paired
difference OLMo - other source on the events both paraphrased.
CPU only. Writes data/finalruns/paraphrase_style.json.
Run:  .venv/bin/python scripts/final_paraphrase_style.py
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "data/phase4/interp.jsonl", ROOT / "data/finalruns/para/interp.jsonl"]
OLMO = "allenai/OLMo-2-0325-32B-Instruct"
LAYERS = [19, 26, 32, 38, 45]
MEASURES = {"axis_l38": ("axis", 38), "probe_l45": ("mem_logreg", 45), "logprob": ("logprob", None)}
N_BOOT = 2000


def value(region, key, layer):
    return region[key] if layer is None else region["proj"][key][LAYERS.index(layer)]


def main():
    ev = {json.loads(l)["event_id"]: json.loads(l)["prompt"] for l in open(ROOT / "data/phase1/events.jsonl")}
    fam = collections.defaultdict(dict)                       # (event, source, order) -> {k: row}
    for f in FILES:
        for line in open(f):
            r = json.loads(line)
            if r["arm"] == "olmo_post" and r["span"].get("n"):
                fam[(r["event_id"], r["source"], r["order"])][r["k"]] = r
    delta = collections.defaultdict(lambda: collections.defaultdict(list))   # measure -> (source, event) -> [d]
    for (eid, src, _), m in fam.items():
        K = max(m)
        if 0 not in m or K == 0:
            continue
        for name, (key, layer) in MEASURES.items():
            delta[name][(src, eid)].append(value(m[K]["span"], key, layer) - value(m[0]["span"], key, layer))
    rng = np.random.default_rng(0)
    res = {}
    for name in MEASURES:
        per = {k: float(np.mean(v)) for k, v in delta[name].items()}
        sources = sorted({s for s, _ in per})
        res[name] = {}
        for s in sources:
            items = {e: d for (src, e), d in per.items() if src == s}
            groups = collections.defaultdict(list)
            for e, d in items.items():
                groups[ev[e]].append(d)
            keys = list(groups)
            boots = [np.mean([x for i in rng.integers(0, len(keys), len(keys)) for x in groups[keys[i]]]) for _ in range(N_BOOT)]
            r = {"n_events": len(items), "mean_change": round(float(np.mean(list(items.values()))), 4),
                 "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}
            if s != OLMO:
                common = [e for e in items if (OLMO, e) in per]
                g2 = collections.defaultdict(list)
                for e in common:
                    g2[ev[e]].append(per[(OLMO, e)] - items[e])
                k2 = list(g2)
                if k2:
                    b2 = [np.mean([x for i in rng.integers(0, len(k2), len(k2)) for x in g2[k2[i]]]) for _ in range(N_BOOT)]
                    r["olmo_minus_this"] = {"n_events": len(common),
                                            "est": round(float(np.mean([x for v in g2.values() for x in v])), 4),
                                            "ci95": [round(float(np.percentile(b2, 2.5)), 4),
                                                     round(float(np.percentile(b2, 97.5)), 4)]}
            res[name][s] = r
    (ROOT / "data/finalruns/paraphrase_style.json").write_text(json.dumps(res, indent=1))
    for name, d in res.items():
        print(f"{name}  (change from verbatim to full paraphrase)")
        for s, r in d.items():
            extra = f"   OLMo - this {r['olmo_minus_this']['est']:+.3f} {r['olmo_minus_this']['ci95']} (n={r['olmo_minus_this']['n_events']})" \
                if "olmo_minus_this" in r else ""
            print(f"  {s:36s} n={r['n_events']:<4d} {r['mean_change']:+.3f} {r['ci95']}{extra}")


if __name__ == "__main__":
    main()
