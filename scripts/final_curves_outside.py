"""Phase 4a curves with the outside paraphrasers of the revised report: gpt-6.2-sol,
gemini-3.8-flash and our own paraphrases ("human"). Same fits and figure as
`python -m phase4.run curves`, on data/finalruns/para/interp.jsonl restricted to those sources
(OLMo's own paraphrases are left out, as the report treats them separately).

Writes data/finalruns/para/curves_outside_post.json and figures/curves_outside_post.png.
Run:  .venv/bin/python scripts/final_curves_outside.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase1.common import load_config, read_jsonl  # noqa: E402
from phase4 import curves  # noqa: E402

SOURCES = {"openai/gpt-6.2-sol", "google/gemini-3.8-flash", "human"}
OUT = ROOT / "data/finalruns/para"


def main():
    cfg = load_config(OUT / "config.yaml")
    p2 = ROOT / cfg["phase2_dir"]
    axis, cc = torch.load(p2 / "axis.pt"), cfg["curves"]
    li = axis["layers"].index(axis["primary_layer"] if cc["layer"] is None else cc["layer"])
    mem = torch.load(p2 / "mem_probe.pt")
    lm = axis["layers"].index(mem["best_layer"])
    rows = [r for r in read_jsonl(OUT / "interp.jsonl") if r["arm"] == cfg["arm"] and r["source"] in SOURCES]
    res = {"sources": sorted(SOURCES)}
    for m in cc["measures"] + ["kept.mem_logreg"]:
        idx = lm if "mem" in m else li
        fams = curves.families(rows, m, idx, cc["min_levels"])
        if not any(np.isfinite(curves.value(r, m, idx)) for r in rows):
            continue
        res[m] = curves.discontinuity(fams, cc, cfg["seed"])
        if res[m] is None:
            continue
        pe, mc = res[m]["per_event"], res[m]["mean_curve"]
        print(f"{m}: {res[m]['n_events']} events, {res[m]['n_families']} families; dBIC - null "
              f"{[round(x, 2) for x in pe['dbic_minus_null']]}; delta at 0.8 / 1.0: {mc['delta'][8]:.3f} / "
              f"{mc['delta'][-1]:.3f}")
    signals = [("Change in log-probability", "kept.logprob", li), ("Change in Assistant projection", "kept.axis", li),
               ("Change in probe projection", "kept.mem_logreg", lm)]
    panels = [(label, curves.families(rows, measure, index, cc["min_levels"])) for label, measure, index in signals]
    curves.plot_trajectories(panels, ROOT / "figures/curves_outside_post.png")
    (OUT / "curves_outside_post.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "curves_outside_post.json")


if __name__ == "__main__":
    main()
