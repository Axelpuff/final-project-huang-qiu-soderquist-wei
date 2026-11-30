"""4c. Generation under steering.

Conditions, each one "arm" in Phase 1's sense:
  steer_none          no edit: the in-process baseline
  steer_axis_<b>      + b * (typical residual norm) * Assistant axis, at the axis' primary layer
  steer_cap_q<q>      Lu et al.'s activation capping: the projection on the axis is
                      floored at the q-th quantile of the default responses' projections
  steer_mem_<b>       the converse: + b * norm * the I3 probe direction, at the probe's best layer
(<b> is written m0.50 for -0.5 and p0.50 for +0.5.)

Every edit acts at all positions, prompt included (phase2.acts.steer / cap).

`steer` stage, under <out>/steer/:
  prompts.jsonl       the eliciting prompts, chosen by the first run and kept
  gens_<arm>.jsonl    the generations, in Phase 1's gens schema, so that the Phase 1
                      matcher can measure reproduction: match.yaml is a Phase 1
                      config that points at this directory
  signals.jsonl       per generation, means over its tokens of log-probability,
                      entropy and every Phase 2 projection, teacher-forced with the
                      same edit still applied
  conditions.json     what each arm did, and `direct`: the part of each projection
                      that is the added vector itself (b * norm * <v, direction>, at
                      the steered layer and after it). Subtract it before reading a
                      shift in p_t as an effect of the model.
`steer_summary` stage (CPU): a proxy for reproduction that needs no corpus, and the
true rates once the Phase 1 matcher has written spans.jsonl.
"""
from __future__ import annotations

import contextlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from phase1.common import ROOT, JsonlAppender, chunks, load_config, read_jsonl, sid
from phase1.match import classify, longest_common_substring
from phase1.report import overlap_stats
from phase2.acts import cap, generate, prefix_ids, project, steer

from .common import region_means


def conditions(axis: dict, mem: dict | None, dirs: dict, sc: dict) -> list[dict]:
    """The arms of the run, in the order they should be matched."""
    layers = axis["layers"]

    def steered(kind, beta, layer, direction):
        i = layers.index(layer)
        scale = beta * float(axis["resid_norm"][i])
        return {"arm": f"steer_{kind}_{'m' if beta < 0 else 'p'}{abs(beta):.2f}", "kind": kind, "layer": layer,
                "beta": beta, "scale": scale, "direction": direction[i],
                "direct": {k: [scale * float(direction[i] @ d[j]) if l >= layer else 0.0 for j, l in enumerate(layers)]
                           for k, d in dirs.items()}}
    conds = [{"arm": "steer_none", "kind": "none"}]
    conds += [steered("axis", b, axis["primary_layer"], dirs["axis"]) for b in sc["axis_betas"]]
    if sc["cap_quantile"] is not None:
        i = layers.index(axis["primary_layer"])
        conds.append({"arm": f"steer_cap_q{round(100 * sc['cap_quantile']):02d}", "kind": "cap",
                      "layer": axis["primary_layer"], "direction": dirs["axis"][i],
                      "tau": float(np.quantile(np.asarray(axis["proj_default"])[:, i], sc["cap_quantile"]))})
    if mem is not None:
        conds += [steered("mem", b, mem["best_layer"], dirs[f"mem_{sc['mem_direction']}"]) for b in sc["mem_betas"]]
    return conds


def edit(model, c: dict):
    """Context manager applying condition c to the model."""
    if c["kind"] == "none":
        return contextlib.nullcontext()
    if c["kind"] == "cap":
        return cap(model, c["layer"], c["direction"], lo=c["tau"])
    return steer(model, c["layer"], c["scale"] * c["direction"])


def eliciting_prompts(events: list[dict], n: int) -> list[dict]:
    """The n prompts with the most events (ties: table order), with the fields a
    gens row needs."""
    first = {}
    for e in events:
        first.setdefault(e["prompt_id"], e)
    top = Counter(e["prompt_id"] for e in events).most_common(n)
    return [{k: first[pid][k] for k in ("prompt_id", "source", "text_type", "type", "prompt")} for pid, _ in top]


def write_setup(conds: list[dict], out: Path, model_name: str, phase1_config: str) -> None:
    """conditions.json and match.yaml (a Phase 1 config whose arms are the conditions)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "conditions.json").write_text(json.dumps(
        {c["arm"]: {k: v for k, v in c.items() if k not in ("arm", "direction")} for c in conds}, indent=1))
    p1 = load_config(ROOT / phase1_config)
    (out / "match.yaml").write_text(yaml.safe_dump({
        "inherit": os.path.relpath(ROOT / phase1_config, out), "out_dir": os.path.relpath(out, ROOT),
        "models": {**{arm: None for arm in p1["models"]},
                   **{c["arm"]: {"model": model_name, "role": "post", "mode": "chat"} for c in conds}},
        "match": {"order": [c["arm"] for c in conds]}}, sort_keys=False))


def run_steer(model, tok, conds: list[dict], prompts: list[dict], layers: list[int], dirs: dict, out: Path,
              sc: dict, model_name: str) -> int:
    """sc["k"] samples per prompt and condition. Resumable by gen_id; the signals
    row is written before the gens row, so a generation on disk has its signals."""
    n = 0
    sig_w = JsonlAppender(out / "signals.jsonl")
    try:
        for c in conds:
            path = out / f"gens_{c['arm']}.jsonl"
            done = {r["gen_id"] for r in read_jsonl(path)}
            todo = [{"gen_id": sid(c["arm"], p["prompt_id"], i), "arm": c["arm"], "model": model_name, "role": "post",
                     "prompt_id": p["prompt_id"], "sample_idx": i, "source": p["source"], "text_type": p["text_type"],
                     "type": p["type"], "prompt": p["prompt"], "rendered": None}
                    for p in prompts for i in range(sc["k"])]
            todo = [r for r in todo if r["gen_id"] not in done]
            w = JsonlAppender(path)
            try:
                with edit(model, c):
                    for batch in tqdm(list(chunks(todo, sc["batch_size"])), desc=c["arm"]):
                        pre = [prefix_ids(tok, r["prompt"]) for r in batch]
                        texts = generate(model, tok, pre, sc["max_new_tokens"], sc["temperature"], sc["top_p"])
                        for r, ids, text in zip(batch, pre, texts):
                            sig = project(model, tok, r["prompt"], text, layers, directions=dirs)
                            m = region_means(sig, np.ones(len(sig["ids"]), dtype=bool)) or {}
                            sig_w.write({"gen_id": r["gen_id"], "arm": c["arm"], **m})
                            # the token count is of the re-tokenized text; "length" is inferred from it
                            w.write({**r, "completion": text,
                                     "finish_reason": "length" if len(sig["ids"]) >= sc["max_new_tokens"] else "stop",
                                     "in_tokens": len(ids), "out_tokens": len(sig["ids"])})
                            n += 1
            finally:
                w.close()
    finally:
        sig_w.close()
    return n


def proxy(completion: str, event_texts: list[str], siblings: list[str]) -> dict:
    """Reproduction proxies for one steered generation, against what the unsteered
    model produced for the same prompt in Phase 1:
        event_hit     an event span of that prompt appears verbatim
        event_frac    largest share of an event span that appears contiguously
        sibling_lcs   longest substring shared with an unsteered sample (chars)"""
    return {"event_hit": any(t in completion for t in event_texts),
            "event_frac": max((longest_common_substring(t, completion) / len(t) for t in event_texts), default=0.0),
            "sibling_lcs": max((longest_common_substring(completion, s) for s in siblings), default=0)}


def summarize(out: Path, p1_gens: list[dict], events: list[dict], axis: dict) -> tuple[list[dict], dict]:
    """(per-generation proxies, per-arm summary). The summary has the proxies, the
    signals at the axis' primary layer (raw and with the direct term removed), and,
    for generations the Phase 1 matcher has processed in this directory, the
    measured reproduction."""
    conds = json.loads((out / "conditions.json").read_text())
    li = axis["layers"].index(axis["primary_layer"])
    sigs = {r["gen_id"]: r for r in read_jsonl(out / "signals.jsonl")}      # a re-run's row replaces the old one
    spans = {r["gen_id"]: r for r in read_jsonl(out / "spans.jsonl")}
    mc = load_config(out / "match.yaml")["match"]
    texts, sibs = {}, {}
    for e in events:
        texts.setdefault(e["prompt_id"], []).append(e["text"])
    for g in p1_gens:
        sibs.setdefault(g["prompt_id"], []).append(g["completion"])
    mean = lambda xs: float(np.mean(xs)) if len(xs) else None
    rows, res = [], {}
    for arm, c in conds.items():
        gens = read_jsonl(out / f"gens_{arm}.jsonl")
        px = [{"gen_id": g["gen_id"], "arm": arm,
               **proxy(g["completion"], texts.get(g["prompt_id"], []), sibs.get(g["prompt_id"], []))} for g in gens]
        rows += px
        sg = [sigs[g["gen_id"]] for g in gens if "proj" in sigs.get(g["gen_id"], {})]
        r = {"n": len(gens), "event_hit": mean([p["event_hit"] for p in px]),
             "event_frac": mean([p["event_frac"] for p in px]),
             "sibling_lcs": mean([p["sibling_lcs"] for p in px]),
             "sibling_lcs_ge_L": mean([p["sibling_lcs"] >= mc["L_chars"] for p in px]),
             "logprob": mean([s["logprob"] for s in sg]), "entropy": mean([s["entropy"] for s in sg]),
             "proj": {k: mean([s["proj"][k][li] for s in sg]) for k in (sg[0]["proj"] if sg else {})}}
        r["proj_minus_direct"] = {k: v - c["direct"][k][li] if "direct" in c else v for k, v in r["proj"].items()}
        matched = [spans[g["gen_id"]] for g in gens if g["gen_id"] in spans]
        if matched:
            ev = [s for m in matched for s in m["spans"]
                  if classify(s, l_chars=mc["L_chars"], f_max=mc["f_max"]) == "event"]
            rate = overlap_stats({g["gen_id"]: g for g in gens}, matched, mc["L_chars"])[arm]["overlap_rate"]
            r["matched"] = {"n": len(matched), "events_per_gen": len(ev) / len(matched),
                            "mean_event_chars": mean([s["n_chars"] for s in ev]), "overlap_rate": rate}
        res[arm] = r
    return rows, res
