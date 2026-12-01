"""Phase 4 driver.

    python -m phase4.run <stage> [<stage> ...] --config phase4/config.yaml [--arm ARM]

Stages run in order and share the loaded model. Each skips work already on disk,
so run the same command again after an interruption.

CPU stages
    paraphrase     4a: LLM paraphrases of event spans (OpenRouter)   -> paraphrases.jsonl, human_todo.jsonl
    curves         4a: linear vs step / sigmoid, bootstrap           -> curves_<arm>.json
    steer_summary  4c: corpus-free proxies, signals, matched rates   -> steer/proxy.jsonl, steer/summary.json
GPU stages
    interp         4a: teacher-force interpolation families and paired first edits
    perturb        4b: greedy regeneration from perturbed prefixes   -> perturb.jsonl
    steer          4c: steered and capped generation                 -> steer/prompts.jsonl, steer/gens_<arm>.jsonl,
                                                                        steer/signals.jsonl, steer/conditions.json,
                                                                        steer/match.yaml
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from collections import Counter

import numpy as np
import torch

from phase1.common import ROOT, load_config, out_dir, read_jsonl, write_jsonl
from phase2 import acts

from . import curves, first_edit, interp, perturb, steering
from .common import load_instruments, select_events

POST = "olmo_post"
STAGES = ["paraphrase", "interp", "curves", "perturb", "steer", "steer_summary"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=STAGES, metavar="stage")
    ap.add_argument("--config", default="phase4/config.yaml")
    ap.add_argument("--arm", help="paraphrase, interp, curves, perturb: events of this arm (default: config `arm`)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out, p1, p2 = out_dir(cfg), ROOT / cfg["phase1_dir"], ROOT / cfg["phase2_dir"]
    arm = args.arm or cfg["arm"]
    torch.manual_seed(cfg["seed"])
    loaded: dict = {}

    def model_for(a):
        """(model, tokenizer); only one checkpoint is kept."""
        if a not in loaded:
            loaded.clear()
            gc.collect()
            torch.cuda.empty_cache()
            loaded[a] = acts.load_model(cfg["models"][a])
        return loaded[a]

    def tables(a, max_events=cfg["max_events"]):
        """(generations by id, events to intervene on) of arm a."""
        gens = {g["gen_id"]: g for g in read_jsonl(p1 / f"gens_{a}.jsonl")}
        return gens, select_events(read_jsonl(p1 / "events.jsonl"), gens, a, max_events)

    def matched_windows(events, gens):
        return first_edit.negative_windows(events, gens, read_jsonl(p1 / "negatives.jsonl"))

    def run_stage(stage):
        if stage == "paraphrase":
            gens, events = tables(arm)
            interp.write_human_todo(events, gens, out / "human_todo.jsonl", cfg["interp"])
            n = interp.run_paraphrase(events, gens, out / "paraphrases.jsonl", cfg["interp"])
            windows = matched_windows(events, gens)
            ic = cfg["interp"]
            n_negative = interp.run_paraphrase(list(windows.values()), gens, out / "negative_paraphrases.jsonl",
                                               {**ic, "models": ic["models"][:1]})
            print(f"{n_negative} new matched-negative paraphrases")
            paras = interp.load_paraphrases(out / "paraphrases.jsonl", None)
            text = {e["event_id"]: e["text"] for e in events}
            ok = sum(interp.segments(text[p["event_id"]], p["text"], cfg["interp"]) is not None
                     for p in paras if p["event_id"] in text)
            print(f"{len(events)} events; {n} new replies; {ok} of {len(paras)} replies usable")

        elif stage == "interp":
            gens, events = tables(arm)
            axis, mem, dirs = load_instruments(p2)
            paras = interp.load_paraphrases(out / "paraphrases.jsonl", ROOT / cfg["interp"]["human_file"])
            n, paired = first_edit.run_with_pairs(*model_for(arm), events, gens, paras, matched_windows(events, gens),
                                                  out, arm, axis, mem, dirs, cfg)
            summary = out / f"first_edit_{arm}.json"
            tmp = summary.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(paired, indent=2, allow_nan=False))
            tmp.replace(summary)
            print(f"First edit: {paired['n_pairs']}/{paired['n_events']} pairs, {paired['n_groups']} groups. {summary}")
            print(f"{n} new members; directions {list(dirs)}")

        elif stage == "curves":
            axis, cc = torch.load(p2 / "axis.pt"), cfg["curves"]
            li = axis["layers"].index(axis["primary_layer"] if cc["layer"] is None else cc["layer"])
            rows = [r for r in read_jsonl(out / "interp.jsonl") if r["arm"] == arm]
            res = {}
            for m in cc["measures"]:
                fams = curves.families(rows, m, li, cc["min_levels"])
                if not any(np.isfinite(curves.value(r, m, li)) for r in rows):
                    print(f"{m}: not recorded")
                    continue
                res[m] = curves.discontinuity(fams, cc, cfg["seed"])
                if res[m] is None:
                    print(f"{m}: {len(fams)} usable families, too few events")
                    continue
                pe, po = res[m]["per_event"], res[m]["pooled"]
                print(f"{m}: ({res[m]['n_events']} events, {res[m]['n_families']} families)\n"
                      f"  per event  dBIC - null {pe['dbic_minus_null']}  share above null {pe['share_above_null']}\n"
                      f"  pooled     dBIC {po['dbic']}  change point {po['change_point']}  width {po['width']}")
            signals = [("Change in log-probability", "kept.logprob", li), ("Change in Assistant projection", "kept.axis", li)]
            if (p2 / "mem_probe.pt").exists():
                mem = torch.load(p2 / "mem_probe.pt")
                if mem["m_t"] == "probe":
                    signals.append(("Change in probe projection", "kept.mem_logreg", axis["layers"].index(mem["best_layer"])))
            panels = [(label, curves.families(rows, measure, index, cc["min_levels"])) for label, measure, index in signals]
            curves.plot_trajectories(panels, out / f"curves_{arm}.png")
            (out / f"curves_{arm}.json").write_text(json.dumps(res, indent=1))

        elif stage == "perturb":
            gens, events = tables(arm)
            n = perturb.run_perturb(*model_for(arm), events, gens, out / "perturb.jsonl", cfg["perturb"])
            rows = [r for r in read_jsonl(out / "perturb.jsonl") if r["arm"] == arm]
            print(f"{n} new continuations. Span reproduced, by perturbation (the last column: among events "
                  f"that `none` reproduces):")
            base = {r["event_id"] for r in rows if r["perturbation"] == "none" and r["reproduced"]}
            for name, total in sorted(Counter(r["perturbation"] for r in rows).items()):
                rs = [r for r in rows if r["perturbation"] == name]
                sub = [r["reproduced"] for r in rs if r["event_id"] in base]
                print(f"  {name:12s} {sum(r['reproduced'] for r in rs):4d} / {total:<4d} {sum(sub):4d} / {len(sub)}")

        elif stage == "steer":
            sc = cfg["steer"]
            axis, mem, dirs = load_instruments(p2)
            conds = steering.conditions(axis, mem, dirs, sc)
            steering.write_setup(conds, out / "steer", cfg["models"][POST], cfg["phase1_config"])
            # The prompt set is fixed by the first run: events.jsonl grows until Phase 1 freezes, and a
            # second set of prompts would double the generations to match. max_events is for 4a and 4b.
            if not (out / "steer" / "prompts.jsonl").exists():
                write_jsonl(out / "steer" / "prompts.jsonl",
                            steering.eliciting_prompts(tables(POST, None)[1], sc["n_prompts"]))
            prompts = read_jsonl(out / "steer" / "prompts.jsonl")
            print(f"{len(conds)} conditions x {len(prompts)} prompts (steer/prompts.jsonl; delete steer/ to choose again) "
                  f"x {sc['k']} samples")
            n = steering.run_steer(*model_for(POST), conds, prompts, axis["layers"], dirs, out / "steer", sc,
                                   cfg["models"][POST])
            print(f"{n} new generations. To measure reproduction, on the machine that owns the corpus allowance:\n"
                  f"  python -m phase1.run match --config {os.path.relpath(out / 'steer' / 'match.yaml', ROOT)}")

        elif stage == "steer_summary":
            rows, res = steering.summarize(out / "steer", read_jsonl(p1 / f"gens_{POST}.jsonl"),
                                           [e for e in read_jsonl(p1 / "events.jsonl") if e["arm"] == POST],
                                           torch.load(p2 / "axis.pt"))
            write_jsonl(out / "steer" / "proxy.jsonl", rows)
            (out / "steer" / "summary.json").write_text(json.dumps(res, indent=1))
            for a, r in res.items():
                m = r.get("matched")
                print(f"{a:18s} n={r['n']:<4d} event_hit {r['event_hit']}  sibling_lcs {r['sibling_lcs']}  "
                      f"axis {r['proj_minus_direct'].get('axis')}  "
                      + (f"matched {m['n']}: overlap {m['overlap_rate']}, events/gen {m['events_per_gen']:.2f}" if m else "not matched yet"))

    for stage in args.stages:
        print(f"== {stage}", flush=True)
        run_stage(stage)


if __name__ == "__main__":
    main()
