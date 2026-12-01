"""Phase 2 driver.

    python -m phase2.run <stage> [<stage> ...] --config phase2/config.yaml

Several stages can be given; they run in order and share the loaded model.
Every stage skips work that is already on disk, so run the same command again
after an interruption.

GPU stages
    axis_generate   I1: default and role-prompted responses    -> axis/responses.jsonl
    axis_acts       I1: mean response activations              -> axis/acts/
    axis_steer      I1: steering validation (after `axis`)     -> axis/steer*.jsonl, axis.pt["steering"]
    token_signals   one pass per Phase 1 generation            -> token_signals/<gen_id>.npz
                    (--arm olmo_post|olmo_base, default both)
    base_logprob    M_post's generations scored by M_base      -> token_signals_base/<gen_id>.npz
CPU stages
    axis_judge      I1: role-play scores (OpenRouter)          -> axis/scores.jsonl
    axis            I1: axis, held-out AUROC, primary layer    -> axis.pt
    check           decode the tokens selected for five events against events.text
    controls        I4: random directions, register probe      -> controls.pt
    mem_probe       I3: reproduced vs matched-negative probe   -> mem_probe.pt
    source_vectors  I2: source-type / author / human-writer    -> source_vectors.pt
"""
from __future__ import annotations

import argparse
import gc

import torch

from phase1.common import ROOT, load_config, out_dir, read_jsonl

from . import acts, axis, probes, signals

POST, BASE = "olmo_post", "olmo_base"
STAGES = ["axis_generate", "axis_judge", "axis_acts", "axis", "axis_steer", "token_signals",
          "base_logprob", "check", "controls", "mem_probe", "source_vectors"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=STAGES, metavar="stage")
    ap.add_argument("--config", default="phase2/config.yaml")
    ap.add_argument("--arm", choices=[POST, BASE], help="token_signals: only this arm")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out, p1 = out_dir(cfg), ROOT / cfg["phase1_dir"]
    ax_dir, sig_dir = out / "axis", out / "token_signals"
    ax_dir.mkdir(exist_ok=True)
    ac = cfg["axis"]
    torch.manual_seed(cfg["seed"])
    loaded: dict = {}

    def model_for(arm):
        """(model, tokenizer, layers). Only one checkpoint is kept: callers must not
        hold the previous one, which is why each stage runs inside run_stage()."""
        if arm not in loaded:
            loaded.clear()
            gc.collect()
            torch.cuda.empty_cache()
            model, tok = acts.load_model(cfg["models"][arm])
            loaded[arm] = (model, tok, acts.pick_layers(model, cfg["layer_fracs"]))
        return loaded[arm]

    def gens(arm):
        return read_jsonl(p1 / f"gens_{arm}.jsonl")

    def matched(rows):
        if not cfg["token_signals"]["only_matched"]:
            return rows
        done = {r["gen_id"] for r in read_jsonl(p1 / "spans.jsonl")}
        also = set(cfg["token_signals"].get("also_types") or [])       # e.g. the register probe's conversational prompts
        return [g for g in rows if g["gen_id"] in done or g["type"] in also]

    def responses(roles):
        """Generated responses of the default Assistant and of the current roles."""
        return [r for r in read_jsonl(ax_dir / "responses.jsonl") if r["role"] == "default" or r["role"] in roles]

    def role_scores(roles):
        rows = [r for r in responses(roles) if r["role"] != "default"]
        return axis.run_judge(rows, lambda r: roles[r["role"]]["eval_prompt"], ax_dir / "scores.jsonl", cfg["judge"])

    def token_signals(arm, rows, dest, template=None):
        model, tok, layers = model_for(arm)
        return signals.run_token_signals(model, tok, rows, layers, dest, template)

    def run_stage(stage):
        if stage == "axis_generate":
            model, tok, _ = model_for(POST)
            default, roles, questions = axis.load_data(ac)
            n = axis.run_generate(model, tok, axis.jobs(default, roles, questions), ax_dir / "responses.jsonl", ac)
            print(f"{n} new responses")

        elif stage == "axis_judge":
            scores = role_scores(axis.load_data(ac)[1])
            print(f"{sum(s == 3 for s in scores.values())} of {len(scores)} role responses fully role-playing")

        elif stage == "axis_acts":
            model, tok, layers = model_for(POST)
            axis.run_acts(model, tok, responses(axis.load_data(ac)[1]), layers, ax_dir / "acts")

        elif stage == "axis":
            roles = axis.load_data(ac)[1]
            res = axis.compute_axis(responses(roles), role_scores(roles), ax_dir / "acts", roles, ac)
            res["model"] = cfg["models"][POST]
            torch.save(res, out / "axis.pt")
            print(f"axis from {len(res['axis_roles'])} roles; layers {res['layers']}\n"
                  f"held-out AUROC (score-3 roles) {res['auroc'].tolist()}\n"
                  f"held-out AUROC (all roles)     {res['auroc_all'].tolist()}\n"
                  f"primary layer {res['primary_layer']}; residual norms {res['resid_norm'].tolist()}")

        elif stage == "axis_steer":
            model, tok, _ = model_for(POST)
            res = torch.load(out / "axis.pt")
            questions = axis.load_data(ac)[2]
            qs = (questions["heldout"] + questions["train"])[:ac["steer_prompts"]]
            res["steering"] = axis.run_steer(model, tok, res, qs, ax_dir, ac, cfg["judge"])
            torch.save(res, out / "axis.pt")
            for beta, s in res["steering"]["by_beta"].items():
                print(f"beta {beta:+.2f}: non-assistant {s['non_assistant']}, incoherent {s['incoherent']:.2f} (n={s['n']})")

        elif stage == "token_signals":
            for arm in ([args.arm] if args.arm else [POST, BASE]):
                print(f"{arm}: {token_signals(arm, matched(gens(arm)), sig_dir)} new")

        elif stage == "base_logprob":
            template = load_config(ROOT / cfg["phase1_config"])["models"][BASE]["base_template"]
            print(f"{token_signals(BASE, matched(gens(POST)), out / 'token_signals_base', template)} new")

        elif stage == "check":
            all_gens = {g["gen_id"]: g for arm in (POST, BASE) for g in gens(arm)}
            for arm in (POST, BASE):
                events = [e for e in read_jsonl(p1 / "events.jsonl") if e["arm"] == arm]
                signals.check_alignment(sig_dir, events, all_gens, acts.load_tokenizer(cfg["models"][arm]))

        elif stage == "controls":
            spans = {r["gen_id"]: r["spans"] for r in read_jsonl(p1 / "spans.jsonl")}
            res = probes.build_controls(gens(POST), spans, sig_dir, cfg)
            torch.save(res, out / "controls.pt")
            reg = res["register"]
            print(f"{res['random'].shape[1]} random directions per layer; register prompts "
                  f"(expository, conversational) {res['register_prompts']}; "
                  + (f"AUROC logreg {reg['logreg']['auroc'][:, 0].tolist()}" if reg else "register probe not fitted yet"))

        elif stage in ("mem_probe", "source_vectors"):
            pairs = probes.event_pairs(p1, sig_dir, POST)
            print(f"{len(pairs)} events with signals for span and negative")
            if not pairs:
                return
            layers = probes.sig_layers(sig_dir)[0]
            if stage == "mem_probe":
                res = probes.build_mem_probe(pairs, layers, cfg["probe"], cfg["seed"])
                torch.save(res, out / "mem_probe.pt")
                print(f"{res['n_docs']} groups (events sharing a document or prompt), tokens (pos, neg) {res['n_tokens']}\n"
                      f"AUROC [est, lo, hi] by layer {layers}:\n"
                      f"  logreg    {res['logreg']['auroc'].tolist()}\n"
                      f"  mean_diff {res['mean_diff']['auroc'].tolist()}\n"
                      f"  logprob   {res['auroc_logprob']}\n  -entropy  {res['auroc_neg_entropy']}\n"
                      f"m_t: {res['m_t']} (best probe layer {res['best_layer']})")
            else:
                labels = {r["event_id"]: r for r in read_jsonl(p1 / "labels.jsonl")}
                ax = torch.load(out / "axis.pt") if (out / "axis.pt").exists() else None
                res = probes.build_source_vectors(pairs, labels, layers, cfg["source_vectors"]["min_events"], ax)
                torch.save(res, out / "source_vectors.pt")
                print(f"events per source type {res['n_events']}\nevents per author {res['n_by_author']}\n"
                      f"vectors for {list(res['source_type'])}; human_writer {res['human_writer'] is not None}; "
                      f"authors {list(res['authors'])}")

    for stage in args.stages:
        print(f"== {stage}", flush=True)
        run_stage(stage)


if __name__ == "__main__":
    main()
