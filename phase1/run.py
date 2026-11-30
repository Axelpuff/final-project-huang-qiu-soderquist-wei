"""Phase 1 driver.

    python -m phase1.run <stage> --config phase1/config.yaml [--arm NAME]

Stages (each is resumable and reads the previous stage's files in out_dir):
    prompts   build prompts.jsonl                      (P1, P2, P3)
    generate  sample completions per arm               -> gens_<arm>.jsonl
    match     detect spans against D                   -> spans.jsonl
    events    filter, fetch sources, draw negatives    -> events.jsonl, negatives.jsonl
    label     source type / author via LLM             -> labels.jsonl
    memtest   prefix-completion test for RQ5           -> memtest.jsonl
    report    rates, counts, exit criterion            -> report.json
    all       everything in order
    cycle     repeat (match a batch -> events -> label -> report) until nothing is
              left to match, so partial tables exist while matching is still running.
              One process, so the corpus rate limit is shared by all of it.
"""
from __future__ import annotations

import argparse
import json
import random

from .common import load_config, out_dir, read_jsonl, write_jsonl
from .infgram import make_corpus
from .match import load_tokenizer


def load_gens(cfg, out):
    gens = {}
    for arm in cfg["models"]:
        for g in read_jsonl(out / f"gens_{arm}.jsonl"):
            gens[g["gen_id"]] = g
    return gens


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prompts", "generate", "match", "events", "label", "memtest", "report", "all", "cycle"])
    ap.add_argument("--config", default="phase1/config.yaml")
    ap.add_argument("--arm", help="generate: only this arm")
    ap.add_argument("--limit", type=int, help="match: at most this many generations in this call")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = out_dir(cfg)
    stages = ["prompts", "generate", "match", "events", "label", "memtest", "report"] if args.stage == "all" else [args.stage]
    corpus = tok = None

    def need_corpus():
        nonlocal corpus, tok
        if corpus is None:
            corpus = make_corpus(cfg, out / "cache")
            tok = load_tokenizer(cfg["match"]["tokenizer"])
        return corpus, tok

    def run_stage(stage, limit=None):
        print(f"== {stage}")
        if stage == "prompts":
            from .prompts import build_prompts
            rows = build_prompts(cfg)
            write_jsonl(out / "prompts.jsonl", rows)
            n = sum(r["k"] for r in rows)
            print(f"{len(rows)} prompts, {n} generations per chat arm")

        elif stage == "generate":
            from .generate import run_generation
            prompts = read_jsonl(out / "prompts.jsonl")
            for arm in ([args.arm] if args.arm else cfg["models"]):
                print(run_generation(cfg, arm, prompts, out / f"gens_{arm}.jsonl"))

        elif stage == "match":
            from .events import run_matching
            c, t = need_corpus()
            n = run_matching(cfg, list(load_gens(cfg, out).values()), c, t, out / "spans.jsonl", limit)
            print(f"matched {n} generations; corpus {c.stats()}")
            return n

        elif stage == "events":
            from .events import build_events, build_negatives
            c, t = need_corpus()
            gens, span_rows = load_gens(cfg, out), read_jsonl(out / "spans.jsonl")
            events = build_events(cfg, gens, span_rows, c, t)
            write_jsonl(out / "spans.jsonl", span_rows)          # now carries span status
            negs = build_negatives(events, gens, {r["gen_id"]: r for r in span_rows}, t)
            write_jsonl(out / "events.jsonl", events)
            write_jsonl(out / "negatives.jsonl", negs)
            print(f"{len(events)} events, {len(negs)} matched negatives")

        elif stage == "label":
            from .events import label_events
            _, t = need_corpus()
            print(label_events(cfg, read_jsonl(out / "events.jsonl"), load_gens(cfg, out), t, out / "labels.jsonl"))

        elif stage == "memtest":
            from .generate import make_backend
            from .memtest import emitted_candidates, run_memtest, sampled_candidates
            c, t = need_corpus()
            mc = cfg["memtest"]
            gens, events = load_gens(cfg, out), read_jsonl(out / "events.jsonl")
            arm_events = [e for e in events if e["arm"] == mc["arm"]]
            emit = emitted_candidates(arm_events, t, mc)
            span_rows = {r["gen_id"]: r for r in read_jsonl(out / "spans.jsonl")}
            arm_gens = [g for g in gens.values() if g["arm"] == mc["arm"]]
            samp = sampled_candidates(arm_gens, span_rows, c, t, mc, {x["doc_ix"] for x in emit},
                                      random.Random(cfg["seed"]))
            print(f"candidates: {len(emit)} emitted, {len(samp)} sampled from D")
            rows = run_memtest(cfg, emit + samp, make_backend(cfg["models"][mc["arm"]]), c, t)
            write_jsonl(out / "memtest.jsonl", rows)

        elif stage == "report":
            from .report import build_report
            rep = build_report(cfg, load_gens(cfg, out), read_jsonl(out / "spans.jsonl"),
                               read_jsonl(out / "events.jsonl"), read_jsonl(out / "negatives.jsonl"),
                               read_jsonl(out / "labels.jsonl"), read_jsonl(out / "memtest.jsonl"),
                               corpus.stats() if corpus else {})
            (out / "report.json").write_text(json.dumps(rep, indent=2))
            print(json.dumps(rep if quiet is False else rep["exit_criterion"], indent=2))


    if args.stage == "cycle":
        quiet, size = True, args.limit or cfg["match"].get("cycle_size", 25)
        while True:
            n = run_stage("match", size)
            for st in ("events", "label", "report"):     # also after the last batch, and after a restart
                run_stage(st)
            if not n:
                return
    quiet = False
    for stage in stages:
        run_stage(stage, args.limit)

def cli():
    """Every stage can be stopped (Ctrl-C or SIGTERM) and started again: finished rows
    are on disk, corpus answers are in the SQLite cache, and tables are replaced atomically."""
    import os
    import signal
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to continue", flush=True)
        os._exit(130)                             # do not wait for in-flight requests


if __name__ == "__main__":
    cli()
