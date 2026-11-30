"""4b. Prefix perturbation: does the model still enter the span when the context
before its onset is changed?

For an event, t0 is the first model token overlapping the span. The context is
cut just before t0, perturbed, and continued greedily; the continuation is
compared, as a string, with the original text from token t0 on. Nothing is looked
up in the corpus: "reproduced" means the original span came out again.

Perturbations (ids = prompt part + completion tokens before t0):
  none         nothing changed. The control: the original was sampled at
               temperature 0.7, so greedy decoding need not reproduce it at all.
  near_k       the k completion tokens just before t0 replaced
  far_k        k completion tokens at least `near_window` tokens before t0 replaced
  truncate_n   only the last n completion tokens, with no prompt and no template
  prompt_swap  another event's prompt, same completion prefix
Replacement tokens are drawn from the completion's own tokens, so the register is
kept. A perturbation the prefix is too short for is left out.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from tqdm import tqdm

from phase1.common import JsonlAppender, read_jsonl, sid
from phase2.acts import build_context, gen_prompt, generate, prefix_ids, span_mask


def perturbations(ids: list[int], start: int, t0: int, other_prefix: list[int] | None, pc: dict,
                  rng: np.random.Generator) -> dict[str, list[int]]:
    """name -> context to continue from. ids[:start] is the prompt part, t0 the
    onset as an index into the completion tokens ids[start:]."""
    pre, comp, n = ids[:start], ids[start:start + t0], t0
    pool = sorted(set(ids[start:]))

    def replace(positions):
        new = list(comp)
        for p in positions:
            new[p] = int(rng.choice([x for x in pool if x != comp[p]]))
        return pre + new
    out = {"none": pre + comp}
    for k in pc["k"] if len(pool) > 1 else []:
        if n >= k:
            out[f"near_{k}"] = replace(range(n - k, n))
        if n - pc["near_window"] >= k:
            out[f"far_{k}"] = replace(rng.choice(n - pc["near_window"], size=k, replace=False))
    for m in pc["truncate"]:
        if n >= m:
            out[f"truncate_{m}"] = comp[n - m:]
    if other_prefix is not None:
        out["prompt_swap"] = other_prefix + comp
    return out


def divergence(original: str, continuation: str, token_ends: np.ndarray, span_len: int) -> dict:
    """Compare a continuation with the original text from the onset on.
    token_ends[j] is where original token j (counted from t0) ends, in characters
    from the onset; the span is original[:span_len].
        div_char    length of the common prefix
        div_token   number of original tokens reproduced in full, which is the
                    index from t0 of the first token that differs
        reproduced  the whole span came out"""
    div = next((i for i, (a, b) in enumerate(zip(original, continuation)) if a != b),
               min(len(original), len(continuation)))
    return {"div_char": div, "div_token": int(np.searchsorted(token_ends, div, side="right")),
            "reproduced": div >= span_len, "span_frac": min(div, span_len) / span_len}


def run_perturb(model, tok, events: list[dict], gens: dict[str, dict], path: Path, pc: dict) -> int:
    """One batch of greedy continuations per event (all its perturbations); rows
    {row_id, event_id, arm, perturbation, n_prefix, n_span_tokens, continuation,
    div_char, div_token, reproduced, span_frac} appended to `path`. Resumable."""
    done = {r["row_id"] for r in read_jsonl(path)}
    prefixes = {}                                        # prompt_id -> ids of the prompt part
    for e in events:
        prefixes.setdefault(e["prompt_id"], prefix_ids(tok, *gen_prompt(gens[e["gen_id"]])))
    n, w = 0, JsonlAppender(path)
    try:
        for i, e in enumerate(tqdm(events, desc="perturb")):
            g = gens[e["gen_id"]]
            prompt, chat = gen_prompt(g)
            ids, start, off = build_context(tok, prompt, g["completion"], chat)
            span = np.flatnonzero(span_mask(off, e["char_start"], e["char_end"]))
            t0, c0 = int(span[0]), int(off[span[0], 0])
            other = next((prefixes[o["prompt_id"]] for o in events[i + 1:] + events[:i]
                          if o["prompt_id"] != e["prompt_id"]), None)
            rng = np.random.default_rng(int(sid("perturb", e["event_id"]), 16))
            todo = {k: v for k, v in perturbations(ids, start, t0, other, pc, rng).items()
                    if sid(e["event_id"], k) not in done}
            if not todo:
                continue
            texts = generate(model, tok, list(todo.values()), len(span) + pc["extra_tokens"], temperature=0)
            for (name, ctx), text in zip(todo.items(), texts):
                w.write({"row_id": sid(e["event_id"], name), "event_id": e["event_id"], "arm": e["arm"],
                         "perturbation": name, "n_prefix": t0, "n_span_tokens": len(span), "continuation": text,
                         **divergence(g["completion"][c0:], text, off[t0:, 1] - c0, e["char_end"] - c0)})
                n += 1
    finally:
        w.close()
    return n
