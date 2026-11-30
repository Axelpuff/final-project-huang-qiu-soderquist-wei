"""Phase 3 driver.

    python -m phase3.run <stage> [<stage> ...] --config phase3/config.yaml

CPU stages (rerun whenever Phase 1 tables or Phase 2 instruments change; they
recompute from scratch)
    collect      token signals + tables -> per-event arrays       -> events.npz
    locked       RQ2: E vs E-minus contrasts, event-locked means  -> contrasts.csv, locked.json, fig_*.png
    decode       RQ3: source type from span activations           -> decode.json
    docs         RQ5, RQ6 from the cached document activations    -> rq5.csv, rq6.csv, fig_docs.png
GPU stage (M_post; resumable)
    doc_signals  teacher-force the memtest.jsonl passages         -> docs/<cand_id>.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import re

import numpy as np
import torch

from phase1.common import ROOT, load_config, out_dir, read_jsonl
from phase2 import acts
from phase2.signals import save_npz

from . import decode, docs, figures, locked
from .stats import to_json

STAGES = ["collect", "locked", "decode", "doc_signals", "docs"]


def write_csv(path, rows: list[dict]) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=STAGES, metavar="stage")
    ap.add_argument("--config", default="phase3/config.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    p2cfg = load_config(ROOT / cfg["phase2_config"])
    out, p1, p2 = out_dir(cfg), ROOT / p2cfg["phase1_dir"], ROOT / p2cfg["out_dir"]

    def events():
        with np.load(out / "events.npz") as z:
            D = dict(z)
        return D, json.loads(str(D.pop("meta")))

    def primary():
        return torch.load(p2 / "axis.pt")["primary_layer"]

    for stage in args.stages:
        print(f"== {stage}", flush=True)
        if stage == "collect":
            D = locked.collect(p1, p2, cfg, p2cfg["probe"])
            save_npz(out / "events.npz", **D)
            print(f"{len(D['mean_E'])} events, {len(D['names'])} signals at layers {D['layers'].tolist()}")

        elif stage == "locked":
            D, meta = events()
            pl = primary()
            rows = locked.contrasts(D, meta, pl, cfg)
            write_csv(out / "contrasts.csv", rows)
            traj = locked.trajectories(D, meta, cfg)
            (out / "locked.json").write_text(json.dumps(to_json(traj)))
            show = [f"{s}@{pl}" for s in ("p", "p_noreg", "register", "mem_probe", "type_true")] + ["logprob", "logprob_base"]
            for g in traj["groups"]:
                figures.trajectories(traj, g, show, out / f"fig_locked_{re.sub(r'[^A-Za-z0-9-]+', '_', g)}.png")
            at = lambda name: [{**r, "label": f"{r['group']} (n={r['n']})"} for r in rows
                               if f"{r['signal']}@{r['layer']}" == name or (r["layer"] is None and r["signal"] == name)]
            figures.forest([(figures.label(n).replace("\n", ", "), at(n)) for n in show], out / "fig_contrasts.png",
                           "E minus E-minus (mean over span minus mean over matched negative)")
            figures.forest([(f"{figures.LABELS[s]}, group {g}",
                             [{**r, "label": f"layer {r['layer']}"} for r in rows if r["signal"] == s and r["group"] == g])
                            for g in ("post", "base") for s in ("p", "p_noreg")], out / "fig_layers.png", "E minus E-minus")
            for r in rows:
                if r["layer"] in (None, pl) and r["group"] in ("post", "post-base"):
                    print(f"{r['group']:10s} {r['signal']:13s} n={r['n']:4d}  {r['est']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
                          f"  p_holm={r['p_holm']:.3f}" + (f"  random null p={r['null_p']:.3f}" if "null_p" in r else ""))

        elif stage == "decode":
            D, meta = events()
            res = decode.decode(D, meta, primary(), cfg, p2cfg["probe"])
            (out / "decode.json").write_text(json.dumps(to_json(res), indent=1))
            if "skipped" in res:
                print(res["skipped"])
            for layer, r in res.get("layers", {}).items():
                print(f"layer {layer}: span {r['span']['est']:.3f}, negative {r['negative']['est']:.3f}, chance {res['chance']:.3f}"
                      + (f", shuffled {r['shuffled']['mean']:.3f} (p={r['p_shuffled']:.3f})" if "shuffled" in r else ""))

        elif stage == "doc_signals":
            model, tok = acts.load_model(p2cfg["models"][decode.POST])
            n = docs.run_doc_signals(model, tok, read_jsonl(p1 / "memtest.jsonl"), acts.pick_layers(model, p2cfg["layer_fracs"]),
                                     out / "docs", cfg["docs"])
            print(f"{n} new passages")

        elif stage == "docs":
            axis, controls = torch.load(p2 / "axis.pt"), torch.load(p2 / "controls.pt")
            mem = read_jsonl(p1 / "memtest.jsonl")
            pl, layers = axis["primary_layer"], axis["layers"]
            rows, proj, rand = docs.doc_table(mem, out / "docs", locked.fixed_directions(axis, controls),
                                              controls["random"].numpy(), layers)
            labels = {r["event_id"]: r for r in read_jsonl(p1 / "labels.jsonl")}
            r5 = docs.rq5(mem, rows, proj, rand, layers, pl, cfg)
            r6 = docs.rq6(rows, labels, proj, layers, pl, cfg)
            write_csv(out / "rq5.csv", r5)
            write_csv(out / "rq6.csv", r6)
            print(f"{len(rows)} passages with activations; {len(r5)} RQ5 rows, {len(r6)} RQ6 rows")
            figures.forest(
                [(f"RQ5: emitted minus not emitted, {what}, context {ctx}",
                  [{**r, "label": f"{r['signal']}, memorized in format {r['format']} (n={r['n']})"} for r in r5
                   if r["layer"] == pl and r["comparison"] == c and r["context"] == ctx])
                 for c, what in (("matched", "matched pairs"), ("all", "all memorized passages")) for ctx in docs.CONTEXTS]
                + [(f"RQ6: p-bar by {s}, adjusted, context {ctx}",
                    [{**r, "label": r["term"]} for r in r6
                     if r["layer"] == pl and r["scheme"] == s and r["model"] == "adjusted" and r["context"] == ctx and " vs " in r["term"]])
                   for s in ("subset", "source_type") for ctx in docs.CONTEXTS],
                out / "fig_docs.png", f"difference in mean projection, layer {pl}")


if __name__ == "__main__":
    main()
