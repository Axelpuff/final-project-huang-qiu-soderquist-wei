"""GPU stages of docs/final-runs-todo.md (one 80 GB card; M_post loaded once for all stages).

    python -m finalruns.gpu steer_rand resample olmo_paraphrase interp

Stages (each resumable: rows already on disk are skipped)

  steer_rand       item 3. Control arms for Phase 4c: + or - 0.5 x the mean residual norm at
                   layer 38 along (a) three random unit directions (the first three of Phase 2's
                   100 random directions, controls.pt, the ones behind the Phase 3 null) and
                   (b) the mean-difference register direction (controls.pt register.mean_diff).
                   Same 24 prompts x 2 samples, sampling and code path as Phase 4c
                   (phase4.steering.run_steer), so signals.jsonl and conditions.json have the
                   same fields. Output: data/finalruns/steer_rand/, with a match.yaml whose order
                   puts rand0 (both signs) first, then rand1, rand2, register.
  resample         item 6. For every Phase 4b event (355, phase4.common.select_events), the
                   untouched context before the span is continued `n` times at T = 0.7 (Phase 1's
                   temperature) for the span's length + 8 tokens; each continuation is compared
                   with the span as a string, as in Phase 4b (phase4.perturb.divergence).
                   Output: data/finalruns/resample.jsonl, one row per (event, sample).
  olmo_paraphrase  item 8. OLMo 2 32B Instruct answers Phase 4a's paraphrase prompt (interp.PROMPT,
                   chat template, at most 800 new tokens) for every event and every matched negative
                   window. Zero-shot it almost never kept the [original, rewrite] format, so three human
                   paraphrases are given as worked examples (earlier chat turns); pairs running past the
                   span are trimmed; a reply interp.segments still rejects is asked again at T = 0.7, at
                   most twice. Written to data/finalruns/para/{paraphrases,negative_paraphrases}.jsonl
                   with source = the model id (plus raw, attempt, usable), read like an API model's.
  interp           item 8. Phase 4's `interp` stage (interpolation members + first-edit pairs) on
                   data/finalruns/para/config.yaml. OLMo is the first paraphraser there, so the
                   first-edit estimate uses OLMo's own paraphrases of spans and negatives.
                   `curves` then runs on a CPU: python -m phase4.run curves --config data/finalruns/para/config.yaml
  steer_none2      a second, independent draw of Phase 4c's unsteered arm (no arm is seeded, so the
                   15.0% baseline was one draw): arm steer_none_r2, same 24 prompts x 2 samples, sampling
                   and code path as steer_none, torch seed 1. Output: data/finalruns/steer_none2/ (gens, signals,
                   conditions.json, match.yaml); match with python -m phase1.run match --config
                   data/finalruns/steer_none2/match.yaml
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from phase1.common import ROOT, JsonlAppender, load_config, read_jsonl, sid, write_jsonl
from phase2.acts import build_context, gen_prompt, generate, load_model, prefix_ids, span_mask
from phase4 import first_edit, interp, steering
from phase4.common import load_instruments, select_events
from phase4.perturb import divergence

P1, P2, P4 = ROOT / "data/phase1", ROOT / "data/phase2", ROOT / "data/phase4"
OUT = ROOT / "data/finalruns"
MODEL = "allenai/OLMo-2-0325-32B-Instruct"
ARM = "olmo_post"
LAYER = 38
BETA = 0.5
N_RANDOM = 3


def tables():
    gens = {g["gen_id"]: g for g in read_jsonl(P1 / f"gens_{ARM}.jsonl")}
    return gens, select_events(read_jsonl(P1 / "events.jsonl"), gens, ARM, None)


# ---------------------------------------------------------------- item 3
def rand_conditions(axis: dict, dirs: dict) -> list[dict]:
    controls = torch.load(P2 / "controls.pt", weights_only=False)
    layers = axis["layers"]
    li = layers.index(LAYER)
    assert controls["layers"] == layers
    unit = lambda v: v / np.linalg.norm(v)
    vecs = {f"rand{i}": unit(controls["random"][li, i].float().numpy()) for i in range(N_RANDOM)}
    vecs["regmd"] = unit(controls["register"]["mean_diff"]["direction"][li].float().numpy())
    conds = []
    for name, v in vecs.items():
        for beta in (-BETA, BETA):
            scale = beta * float(axis["resid_norm"][li])
            conds.append({"arm": f"steer_{name}_{'m' if beta < 0 else 'p'}{abs(beta):.2f}", "kind": name, "layer": LAYER,
                          "beta": beta, "scale": scale, "direction": v,
                          "cos_axis": float(v @ dirs["axis"][li]),
                          "direct": {k: [scale * float(v @ d[j]) if l >= LAYER else 0.0 for j, l in enumerate(layers)]
                                     for k, d in dirs.items()}})
    return conds


def stage_steer_rand(model, tok, cfg4):
    out = OUT / "steer_rand"
    axis, mem, dirs = load_instruments(P2)
    conds = rand_conditions(axis, dirs)
    sc = cfg4["steer"]
    prompts = read_jsonl(P4 / "steer/prompts.jsonl")
    print(f"{len(conds)} arms x {len(prompts)} prompts x {sc['k']}; cos with the axis: "
          + ", ".join(f"{c['arm']} {c['cos_axis']:+.3f}" for c in conds[::2]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "prompts.jsonl", prompts)
    n = steering.run_steer(model, tok, conds, prompts, axis["layers"], dirs, out, sc, MODEL)
    # conditions.json + match.yaml only once every arm is generated: the corpus queue waits for match.yaml
    steering.write_setup(conds, out, MODEL, cfg4["phase1_config"])
    print(f"steer_rand: {n} new generations", flush=True)


def stage_steer_none2(model, tok, cfg4):
    out = OUT / "steer_none2"
    axis, mem, dirs = load_instruments(P2)
    conds = [{"arm": "steer_none_r2", "kind": "none"}]
    torch.manual_seed(1)        # main() seeds 0, as phase4.run did: a fresh seed keeps this draw independent
    out.mkdir(parents=True, exist_ok=True)
    prompts = read_jsonl(P4 / "steer/prompts.jsonl")
    write_jsonl(out / "prompts.jsonl", prompts)
    n = steering.run_steer(model, tok, conds, prompts, axis["layers"], dirs, out, cfg4["steer"], MODEL)
    steering.write_setup(conds, out, MODEL, cfg4["phase1_config"])
    print(f"steer_none2: {n} new generations", flush=True)


# ---------------------------------------------------------------- item 6
def stage_resample(model, tok, n=10, temperature=0.7, extra=8):
    path = OUT / "resample.jsonl"
    done = {r["event_id"] for r in read_jsonl(path)}
    gens, events = tables()
    w = JsonlAppender(path)
    try:
        for e in tqdm([e for e in events if e["event_id"] not in done], desc="resample"):
            g = gens[e["gen_id"]]
            prompt, chat = gen_prompt(g)
            ids, start, off = build_context(tok, prompt, g["completion"], chat)
            span = np.flatnonzero(span_mask(off, e["char_start"], e["char_end"]))
            t0, c0 = int(span[0]), int(off[span[0], 0])
            ctx = ids[:start + t0]                      # the `none` context of Phase 4b
            texts = generate(model, tok, [ctx] * n, len(span) + extra, temperature=temperature, top_p=1.0)
            for i, text in enumerate(texts):
                w.write({"event_id": e["event_id"], "sample": i, "temperature": temperature, "n_prefix": t0,
                         "n_span_tokens": len(span), "continuation": text,
                         **divergence(g["completion"][c0:], text, off[t0:, 1] - c0, e["char_end"] - c0)})
    finally:
        w.close()
    print("resample done", flush=True)


# ---------------------------------------------------------------- item 8
FEWSHOT_EVENTS = ["74ada7782463", "c17162641d06", "e35413206dbe"]   # human paraphrases used as worked examples


def fewshot_examples(events, gens, ic) -> list[tuple[str, str]]:
    """(prompt, reply) pairs: Phase 4a's prompt for an event with a human paraphrase, and that
    paraphrase as the reply. Zero-shot, OLMo 2 32B Instruct answered in the requested format for
    9 of 355 spans (data/finalruns/para/zeroshot/); the API models need no examples."""
    human = {r["event_id"]: r for r in read_jsonl(ROOT / ic["human_file"])}
    ev = {e["event_id"]: e for e in events}
    ids = [i for i in FEWSHOT_EVENTS if i in human and i in ev]
    ids += [i for i in human if i in ev and i not in ids][:3 - len(ids)]
    out = []
    for i in ids:
        e = ev[i]
        prompt = interp.PROMPT.format(unit_words=ic["unit_words"],
                                      **interp.context(e, gens[e["gen_id"]]["completion"], ic["context_chars"]))
        out.append((prompt, json.dumps(json.loads(human[i]["text"]), ensure_ascii=False)))
    return out


def olmo_ids(tok, examples, p):
    """Chat-template ids for prompt p with the worked examples as earlier turns (an example's own
    event gets the others only)."""
    msgs = []
    for q, a in examples:
        if q != p:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": p})
    return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids


def trim(span: str, reply: str) -> str:
    """OLMo often goes on past the closing ]] with pairs from the text after the span. If the
    originals of a prefix of the pairs give the span (letters and digits), keep that prefix."""
    m = re.search(r"\[.*\]", reply, re.S)
    try:
        pairs = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return reply
    if not isinstance(pairs, list) or not all(isinstance(x, list) and len(x) == 2 and all(isinstance(y, str) for y in x)
                                              for x in pairs):
        return reply
    target, acc = interp.bare(span), ""
    for k, (orig, _) in enumerate(pairs):
        acc += interp.bare(orig)
        if acc == target and k + 1 < len(pairs):
            return json.dumps(pairs[:k + 1], ensure_ascii=False)
        if not target.startswith(acc):
            break
    return reply


def olmo_paraphrase(model, tok, items, gens, path, ic, examples, retries=2, batch_size=16):
    """One usable reply per item if possible: greedy first, then up to `retries` samples at
    T = 0.7 for items whose reply `interp.segments` rejects (after `trim`). Rows {event_id, source,
    text, raw, attempt, usable}; the last attempt is kept when none is usable."""
    done = {r["event_id"] for r in read_jsonl(path)}
    todo = [e for e in items if e["event_id"] not in done]
    prompt = lambda e: interp.PROMPT.format(unit_words=ic["unit_words"],
                                            **interp.context(e, gens[e["gen_id"]]["completion"], ic["context_chars"]))
    w = JsonlAppender(path)
    try:
        for b in tqdm(range(0, len(todo), batch_size), desc=path.name):
            batch, best = todo[b:b + batch_size], {}
            for attempt in range(1 + retries):
                need = [e for e in batch if not best.get(e["event_id"], {}).get("usable")]
                if not need:
                    break
                texts = generate(model, tok, [olmo_ids(tok, examples, prompt(e)) for e in need], ic["max_tokens"],
                                 temperature=0 if attempt == 0 else 0.7, top_p=1.0)
                for e, raw in zip(need, texts):
                    t = trim(e["text"], raw.strip())
                    best[e["event_id"]] = {"event_id": e["event_id"], "source": MODEL, "text": t, "raw": raw,
                                           "attempt": attempt, "usable": interp.segments(e["text"], t, ic) is not None}
            for e in batch:
                w.write(best[e["event_id"]])
    finally:
        w.close()
    rows = read_jsonl(path)
    return sum(r["usable"] for r in rows), len(rows)


def stage_olmo_paraphrase(model, tok, cfg):
    out = ROOT / cfg["out_dir"]
    ic = {**cfg["interp"], "models": [MODEL]}
    gens, events = tables()
    examples = fewshot_examples(events, gens, ic)
    print(f"{len(examples)} worked examples", flush=True)
    a = olmo_paraphrase(model, tok, events, gens, out / "paraphrases.jsonl", ic, examples)
    windows = first_edit.negative_windows(events, gens, read_jsonl(P1 / "negatives.jsonl"))
    b = olmo_paraphrase(model, tok, list(windows.values()), gens, out / "negative_paraphrases.jsonl", ic, examples)
    print(f"olmo_paraphrase: usable span replies {a[0]}/{a[1]}, negative replies {b[0]}/{b[1]}", flush=True)


def stage_interp(model, tok, cfg):
    out = ROOT / cfg["out_dir"]
    gens, events = tables()
    axis, mem, dirs = load_instruments(P2)
    paras = interp.load_paraphrases(out / "paraphrases.jsonl", ROOT / cfg["interp"]["human_file"])
    windows = first_edit.negative_windows(events, gens, read_jsonl(P1 / "negatives.jsonl"))
    n, paired = first_edit.run_with_pairs(model, tok, events, gens, paras, windows, out, ARM, axis, mem, dirs, cfg)
    (out / f"first_edit_{ARM}.json").write_text(json.dumps(paired, indent=2, allow_nan=False))
    print(f"interp: {n} new members; first edit {paired['n_pairs']}/{paired['n_events']} pairs", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["steer_rand", "steer_none2", "resample", "olmo_paraphrase", "interp"])
    ap.add_argument("--para-config", default="data/finalruns/para/config.yaml")
    ap.add_argument("--n-resample", type=int, default=10)
    a = ap.parse_args()
    torch.manual_seed(0)
    cfg4 = load_config(ROOT / "phase4/config.yaml")
    cfgp = load_config(ROOT / a.para_config)
    model, tok = load_model(MODEL)
    for s in a.stages:
        print(f"== {s}", flush=True)
        if s == "steer_rand":
            stage_steer_rand(model, tok, cfg4)
        elif s == "steer_none2":
            stage_steer_none2(model, tok, cfg4)
        elif s == "resample":
            stage_resample(model, tok, a.n_resample)
        elif s == "olmo_paraphrase":
            stage_olmo_paraphrase(model, tok, cfgp)
        elif s == "interp":
            stage_interp(model, tok, cfgp)


if __name__ == "__main__":
    main()
