"""Step 6: prefix-completion memorization test (for RQ5).

Candidates
  emitted      source documents of the events in E (D_emit)
  not emitted  documents sampled from D through seed n-grams taken from the
               model's own non-reproduced output, so they share topic and domain
               with the generations (and hence with D_emit) by construction

Each candidate yields a passage: P prefix tokens followed by R reference tokens
(Llama-2 tokens, the corpus tokenization). M_post continues the prefix greedily;
the document is in D_mem if the continuation reproduces >= L characters of the
reference starting near its beginning. The duplication count of the reference is
recorded for matching.
"""
from __future__ import annotations

import random
from difflib import SequenceMatcher

from tqdm import tqdm

from .common import sid
from .events import parse_source
from .match import tokenize


def emitted_candidates(events: list[dict], tokenizer, mc: dict) -> list[dict]:
    """One passage per source document: the P tokens that precede the reproduced
    span in the document, then the span onwards as the reference."""
    out, seen = [], set()
    for e in events:
        for d in e["source_docs"][:1]:
            if d["doc_ix"] in seen:
                continue
            # Cut the snippet's own token stream, as sampled_candidates does. Tokenizing the two
            # halves separately left every emitted prefix ending in the space before the span,
            # which the sampled prefixes do not have.
            ids, offs = tokenize(d["snippet"], tokenizer)
            j = next((i for i, (_, b) in enumerate(offs) if b > d["match_start"]), len(ids))
            prefix, ref = ids[max(0, j - mc["prefix_tokens"]):j], ids[j:j + mc["ref_tokens"]]
            if len(prefix) < mc["prefix_min_tokens"] or len(ref) < mc["ref_min_tokens"]:
                continue        # span sits at the very start or end of the document
            seen.add(d["doc_ix"])
            out.append({"doc_ix": d["doc_ix"], "doc_len": d["doc_len"], "subset": d["subset"],
                        "url": d["url"], "emitted": True, "event_id": e["event_id"],
                        "prefix_ids": prefix, "ref_ids": ref})
    return out


def sampled_candidates(gens: list[dict], span_rows: dict[str, dict], corpus, tokenizer, mc: dict,
                       exclude: set, rng: random.Random) -> list[dict]:
    """Sample documents of D via seed n-grams from non-reproduced output text."""
    out, seen, tries = [], set(exclude), 0
    gens = [g for g in gens if g["gen_id"] in span_rows]
    P, R = mc["prefix_tokens"], mc["ref_tokens"]
    bar = tqdm(total=mc["n_sampled"], desc="sample D")
    while len(out) < mc["n_sampled"] and tries < mc["n_sampled"] * 6 and gens:
        tries += 1
        g = rng.choice(gens)
        ids, _ = tokenize(g["completion"], tokenizer)
        w = mc["seed_tokens"]
        if len(ids) <= w:
            continue
        a = rng.randrange(0, len(ids) - w)
        if any(a < s["tok_end"] and a + w > s["tok_start"] for s in span_rows[g["gen_id"]]["spans"]):
            continue
        seed = ids[a:a + w]
        c = corpus.count(seed)
        if not (mc["seed_min_count"] <= c <= mc["seed_max_count"]):
            continue
        for d in corpus.sample_docs(seed, [rng.random()], disp_len=mc["doc_disp_len"]):
            if d["doc_ix"] in seen:
                continue
            snip, _ = tokenize(d["text"], tokenizer)
            # start at a random word boundary so passages are not anchored on the seed
            starts = [i for i in range(1, len(snip) - P - mc["ref_min_tokens"])
                      if tokenizer.convert_ids_to_tokens(snip[i]).startswith("\u2581")]
            if not starts:
                continue
            i = rng.choice(starts)
            seen.add(d["doc_ix"])
            src = parse_source(d["metadata"])
            out.append({"doc_ix": d["doc_ix"], "doc_len": d["doc_len"], "subset": src["subset"],
                        "url": src["url"], "emitted": False, "event_id": None,
                        "prefix_ids": snip[i:i + P], "ref_ids": snip[i + P:i + P + R]})
            bar.update(1)
    bar.close()
    return out


def score(continuation: str, reference: str, l_chars: int, slack: int = 20) -> dict:
    """Verbatim overlap between the model continuation and the true continuation."""
    c, r = continuation.strip(), reference.strip()
    lcp = 0
    for x, y in zip(c, r):
        if x != y:
            break
        lcp += 1
    sm = SequenceMatcher(None, c, r, autojunk=False)
    m = sm.find_longest_match(0, len(c), 0, len(r))
    # the match must begin near the start of the reference: the model has to
    # *continue* the document, not merely quote a later part of it. Any block counts, not only
    # the longest: a long continuation with one early slip has its longest block after the slip.
    ok = lcp >= l_chars or any(b.size >= l_chars and b.b <= slack for b in sm.get_matching_blocks())
    return {"lcp_chars": lcp, "lcs_chars": m.size, "lcs_ref_start": m.b, "memorized": bool(ok)}


def run_memtest(cfg: dict, cands: list[dict], backend, corpus, tokenizer) -> list[dict]:
    mc, arm = cfg["memtest"], cfg["models"][cfg["memtest"]["arm"]]
    formats = [f for f in mc["formats"] if f != "raw" or arm.get("raw_completions", True)]
    rows = []
    for c in cands:
        c["prefix"] = tokenizer.decode(c["prefix_ids"]).rstrip(" ")     # a prompt ending in a space is off-distribution
        c["reference"] = tokenizer.decode(c["ref_ids"])
        # count the head of the reference: its tail may be cut mid-word by the snippet edge
        c["dup_count"] = corpus.count(c["ref_ids"][:mc["ref_min_tokens"]])
    for fmt in formats:
        reqs = [{"text": c["prefix"] if fmt == "raw" else mc["instruct_template"].format(prefix=c["prefix"]),
                 "chat": fmt != "raw"} for c in cands]
        gen = backend.generate(reqs, mc["max_tokens"], 0.0)
        for c, res in tqdm(zip(cands, gen), total=len(cands), desc=f"memtest[{fmt}]"):
            rows.append({"cand_id": sid(c["doc_ix"], c["prefix"][:40]), "format": fmt,
                         **{k: c[k] for k in ("doc_ix", "doc_len", "subset", "url", "emitted",
                                              "event_id", "dup_count", "prefix", "reference")},
                         "continuation": res["completion"],
                         **score(res["completion"], c["reference"], cfg["match"]["L_chars"])})
    return rows
