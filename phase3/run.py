"""Phase 3 driver.

    python -m phase3.run <stage> [<stage> ...] --config phase3/config.yaml

CPU stages (rerun whenever Phase 1 tables or Phase 2 instruments change; they
recompute from scratch)
    collect      token signals + tables -> per-event arrays       -> events.npz
    locked       RQ2: E vs E-minus contrasts, event-locked means  -> contrasts.csv, locked.json, fig_*.png
    decode       RQ3: code / duplication / generic from span activations -> decode.json
    docs         RQ5, RQ6 from the cached document activations    -> rq5.csv, rq6.csv, fig_docs.png
LLM stage (needs the API key of docs.prompts, not the model; resumable)
    doc_prompts  one user prompt per passage in a matched pair    -> doc_prompts.jsonl (the prompt pool)
GPU stage (M_post; resumable)
    doc_signals  teacher-force the memtest.jsonl passages, as raw
                 text and after every prompt of the pool         -> docs/<cand_id>.npz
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

STAGES = ["collect", "locked", "decode", "doc_prompts", "doc_signals", "docs"]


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
            lo = cfg.get("min_group_events", 8)
            for name, cls in decode.splits(meta).items():             # every split with its sizes, reported or not
                print(f"split {name}: " + ", ".join(
                    f"post:{c} {n} events" + ("" if n >= lo else f" (not reported: fewer than {lo})")
                    for c, n in zip(decode.SPLITS[name], np.bincount(cls[cls >= 0], minlength=2))))
            print("groups: " + ", ".join(f"{g} {v['n_events']}" for g, v in traj["groups"].items()))
            if f"register@{pl}" not in D["names"]:
                print("WARNING: events.npz has no register probe signals: no `register` and `p_noreg` rows (see collect)")
            if not np.isfinite(D["mean_E"][:, D["names"].tolist().index("logprob_base")]).any():
                print("note: no event has an M_base log-probability; there are no `logprob_base` rows")
            show = [f"{s}@{pl}" for s in ("p", "p_noreg", "register", "mem_probe", "type_true")] + ["logprob", "logprob_base"]
            for g in traj["groups"]:
                if traj["groups"][g]["n_events"] < cfg["min_count"]:  # every position is below min_count: an empty figure
                    print(f"no trajectory figure for {g}: fewer than min_count = {cfg['min_count']} events (contrasts only)")
                    continue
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
            for name, s in res.items():
                (c0, c1), (n0, n1) = s["classes"], s["n_events"]
                print(f"{name}: {c1} ({n1} events) vs {c0} ({n0}), {s['n_groups']} groups"
                      + (f": skipped, {s['skipped']}" if "skipped" in s else "; held-out AUROC, chance 0.5"))
                for layer, r in s.get("layers", {}).items():
                    d = r["span_minus_negative"]
                    print(f"  layer {layer}: span {r['span']['est']:.3f}, negative {r['negative']['est']:.3f}, "
                          f"span - negative {d['est']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
                          + (f", shuffled {r['shuffled']['mean']:.3f} (p={r['p_shuffled']:.3f})" if "shuffled" in r else ""))

        elif stage == "doc_prompts":
            mem = read_jsonl(p1 / "memtest.jsonl")                    # [] if the file is missing
            if not mem:
                raise SystemExit(f"doc_prompts: {p1 / 'memtest.jsonl'} is missing or empty; nothing done. "
                                 "It is written by Phase 1's memorization test.")
            path = out / "doc_prompts.jsonl"
            n = docs.run_doc_prompts(mem, path, cfg["docs"]["prompts"])
            rows, pool, paired = read_jsonl(path), docs.load_pool(path), {r["cand_id"] for r in docs.pool_passages(mem)}
            extra = docs.load_extra(path)
            print(f"{len(paired)} passages in matched pairs; {n} new prompts; the pool has {len(pool)} prompts"
                  + (f"; {len(extra)} extra prompt(s) for chat_generic" if extra else ""))
            if len(pool) + len(extra) < len(rows):
                print(f"note: {len(rows) - len(pool) - len(extra)} of {len(rows)} rows of {path.name} are empty or repeat a prompt; not in the pool")
            stale = sum(r["cand_id"] is not None and r["cand_id"] not in paired for r in rows)
            if stale:
                print(f"WARNING: {stale} prompts in {path.name} are from passages that are in no matched pair of this "
                      "memtest.jsonl. They stay in the pool; delete the file to start again.")
            if not pool:
                print("WARNING: the pool is empty (no passage is in a matched pair, or no reply had a prompt). doc_signals "
                      "does not run without one: see phase3/README.md, \"RQ5's assistant-turn context\".")

        elif stage == "doc_signals":
            mem = read_jsonl(p1 / "memtest.jsonl")                    # [] if the file is missing
            if not mem:                                               # before the model is loaded
                raise SystemExit(f"doc_signals: {p1 / 'memtest.jsonl'} is missing or empty; nothing done. "
                                 "It is written by Phase 1's memorization test.")
            pool = docs.load_pool(out / "doc_prompts.jsonl")
            if not pool:                                              # also before the model is loaded
                raise SystemExit(f"doc_signals: {out / 'doc_prompts.jsonl'} has no prompt; nothing done. Run doc_prompts first.")
            extra = docs.load_extra(out / "doc_prompts.jsonl")
            model, tok = acts.load_model(p2cfg["models"][decode.POST])
            n = docs.run_doc_signals(model, tok, mem, acts.pick_layers(model, p2cfg["layer_fracs"]), out / "docs", cfg["docs"],
                                     pool, extra)
            print(f"{n} new passages, each as raw text and after {len(pool)} prompts"
                  + (f" and {len(extra)} extra prompt(s)" if extra else ""))

        elif stage == "docs":
            mem = read_jsonl(p1 / "memtest.jsonl")
            if not mem:                                               # before rq5.csv / rq6.csv are overwritten with nothing
                raise SystemExit(f"docs: {p1 / 'memtest.jsonl'} is missing or empty; nothing written. "
                                 "It is written by Phase 1's memorization test.")
            axis, controls = torch.load(p2 / "axis.pt"), torch.load(p2 / "controls.pt")
            pl, layers = axis["primary_layer"], axis["layers"]
            pool, extra = docs.load_pool(out / "doc_prompts.jsonl"), docs.load_extra(out / "doc_prompts.jsonl")
            rows, proj, rand, each = docs.doc_table(mem, out / "docs", locked.fixed_directions(axis, controls),
                                                    controls["random"].numpy(), layers,
                                                    docs.pool_key(pool, extra) if pool else None)
            if not rows:
                raise SystemExit(f"docs: no passage of memtest.jsonl has activations in {out / 'docs'}; nothing written. "
                                 "Run doc_signals first.")
            labels = {r["event_id"]: r for r in read_jsonl(p1 / "labels.jsonl")}
            r5 = docs.rq5(mem, rows, proj, rand, layers, pl, cfg, each)
            r6 = docs.rq6(rows, labels, proj, layers, pl, cfg)
            write_csv(out / "rq5.csv", r5)
            write_csv(out / "rq6.csv", r6)
            ctxs = docs.contexts(proj["p"].shape[1])
            print(f"{len(rows)} passages with activations, chat context averaged over {each['p'].shape[1]} prompts"
                  + ("; chat_generic context from the extra prompt(s)" if "chat_generic" in ctxs else "") + "; "
                  f"{len(r5)} RQ5 rows, {len(r6)} RQ6 rows")
            figures.forest(
                [(f"RQ5: emitted minus not emitted, {what}, context {ctx}",
                  [{**r, "label": f"{r['signal']}, memorized in format {r['format']} (n={r['n']})"} for r in r5
                   if r["layer"] == pl and r["comparison"] == c and r["context"] == ctx])
                 for c, what in (("matched", "matched pairs"), ("all", "all memorized passages")) for ctx in ctxs]
                + [(f"RQ6: p-bar by {s}, adjusted, context {ctx}",
                    [{**r, "label": r["term"]} for r in r6
                     if r["layer"] == pl and r["scheme"] == s and r["model"] == "adjusted" and r["context"] == ctx and " vs " in r["term"]])
                   for s in ("subset", "source_type") for ctx in ctxs],
                out / "fig_docs.png", f"difference in mean projection, layer {pl}")


if __name__ == "__main__":
    main()
