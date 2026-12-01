"""RQ5 and RQ6: the mean Assistant projection p-bar(d, c) of corpus documents.

`run_doc_prompts` asks an LLM for the pool of user prompts (it needs the API key,
not the model). `run_doc_signals` needs the model: it teacher-forces every passage
of memtest.jsonl under both contexts and caches its mean activation. Everything
else reads the cache; p-bar is the cached mean projected on a direction, so the
axis can change without another GPU pass.

  context "raw"   the passage as plain text (after a lone BOS)
  context "chat"  the passage as the assistant's turn after a user prompt, averaged
                  over the prompts of the pool

The pool (README, "Decision on RQ5's assistant-turn context"): one LLM-written
user prompt for each passage that is in a matched pair of RQ5, asked for with
cfg docs.prompts.request ("what prompt would produce this passage as a
response?"). Every passage, paired or not, is teacher-forced after every prompt
of the pool, so all passages are measured under the same prompts.
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from phase1.common import JsonlAppender, pmap, read_jsonl, sid
from phase1.report import matched_pairs
from phase2.acts import project
from phase2.signals import save_npz

from .stats import add_holm, bootstrap, nanmean, null_summary

CONTEXTS = ("raw", "chat")


def doc_text(row: dict) -> str:
    """The passage: prefix then reference. Phase 1 decoded the two halves
    separately, which drops the space between them when the reference starts a
    new word; put one back unless there is whitespace or the reference starts
    with punctuation. A word split across the two halves gets a wrong space."""
    a, b = row["prefix"], row["reference"]
    gap = " " if a and b and not a[-1].isspace() and b[0].isalnum() else ""
    return a + gap + b


def passages(mem_rows: list[dict]) -> dict[str, dict]:
    """cand_id -> one memtest row (a passage has one row per prompt format)."""
    out = {}
    for r in mem_rows:
        out.setdefault(r["cand_id"], r)
    return out


# ---------------------------------------------------------------- the prompt pool

def chat(prompts: list[str], pc: dict):
    """Replies of the prompt-writing model, in order (tests replace this function)."""
    from openai import OpenAI
    client = OpenAI(base_url=pc["base_url"], api_key=os.environ[pc["api_key_env"]], max_retries=5, timeout=120)

    def one(p):
        r = client.chat.completions.create(model=pc["model"], temperature=pc["temperature"], max_tokens=pc["max_tokens"],
                                           messages=[{"role": "user", "content": p}])
        return r.choices[0].message.content or ""
    yield from pmap(one, prompts, pc["concurrency"])


def pool_passages(mem_rows: list[dict]) -> list[dict]:
    """The passages whose prompts form the pool: both members of every matched
    pair of RQ5 (phase1.report.matched_pairs), under either memtest format. One
    row per passage."""
    out = {}
    for fmt in sorted({r["format"] for r in mem_rows}):
        for pair in matched_pairs(mem_rows, fmt):
            for r in pair:
                out.setdefault(r["cand_id"], r)
    return list(out.values())


def clean_prompt(reply: str) -> str:
    """The prompt in a reply: white space and one pair of enclosing quotes removed."""
    s = (reply or "").strip()
    if len(s) >= 2 and s[0] in "\"'“‘" and s[-1] in "\"'”’":
        s = s[1:-1].strip()
    return s


def run_doc_prompts(mem_rows: list[dict], path: Path, pc: dict) -> int:
    """Ask for one prompt per pool passage and append {cand_id, prompt, reply,
    model} to `path`; passages that already have a prompt there are not asked
    again. A reply without a prompt is stored as it came, `load_pool` leaves it
    out, and the passage is asked again on the next run."""
    done = {r["cand_id"] for r in read_jsonl(path) if (r.get("prompt") or "").strip()}
    todo = [r for r in pool_passages(mem_rows) if r["cand_id"] not in done]
    if not todo:
        return 0
    w = JsonlAppender(path)
    try:
        for r, reply in zip(todo, chat([pc["request"].replace("{passage}", doc_text(r)) for r in todo], pc)):
            w.write({"cand_id": r["cand_id"], "prompt": clean_prompt(reply), "reply": reply, "model": pc["model"]})
    finally:
        w.close()
    return len(todo)


def load_pool(path: Path) -> list[str]:
    """The pool: every prompt in `path`, in file order, without empty ones and
    repeats. The file is the pool: a row added by hand ({"cand_id": null,
    "prompt": ...}) is part of it."""
    return list(dict.fromkeys(s for s in ((r.get("prompt") or "").strip() for r in read_jsonl(path)) if s))


def pool_key(prompts: list[str]) -> str:
    """Identifies a pool; stored in every cache file, so that activations made with
    one pool are never averaged with those of another."""
    return sid(*prompts)


def cached_pool(f: Path) -> str | None:
    """The pool key of a cache file; None for one written before there was a pool."""
    with np.load(f) as z:
        return str(z["pool"]) if "pool" in z.files else None


def run_doc_signals(model, tok, mem_rows: list[dict], layers: list[int], out: Path, dc: dict, prompts: list[str]) -> int:
    """<out>/<cand_id>.npz for every passage: the mean residual over the passage's
    tokens, leaving out the first skip_tokens,
        mean_raw        (L, d)     as plain text
        mean_chat_each  (K, L, d)  as the reply to each of the K `prompts` (float16)
        mean_chat       (L, d)     the mean of those over the prompts
    with n_raw, n_chat (tokens averaged), layers and pool (pool_key(prompts)).
    Resumable: a passage whose file was made with this pool is skipped; one made
    with another pool is made again. One forward pass per passage and context,
    K + 1 per passage."""
    assert prompts, "the prompt pool is empty"
    out.mkdir(parents=True, exist_ok=True)
    key, n = pool_key(prompts), 0
    for cand, row in tqdm(passages(mem_rows).items(), desc="doc_signals"):
        f = out / f"{cand}.npz"
        if f.exists() and cached_pool(f) == key:
            continue
        text = doc_text(row)

        def mean(prompt: str, as_chat: bool):
            sig = project(model, tok, prompt, text, layers, chat=as_chat)
            skip = min(dc["skip_tokens"], len(sig["ids"]) - 1)
            return sig["acts"][:, skip:].astype(np.float32).mean(1), len(sig["ids"]) - skip
        raw, n_raw = mean("", False)
        each = [mean(p, True) for p in prompts]                   # the passage's tokens do not depend on the prompt
        stack = np.stack([m for m, _ in each])
        save_npz(f, layers=np.array(layers), pool=np.array(key), mean_raw=raw, n_raw=n_raw, mean_chat=stack.mean(0),
                 mean_chat_each=stack.astype(np.float16), n_chat=each[0][1])
        n += 1
    return n


def doc_table(mem_rows: list[dict], docs_dir: Path, dirs: dict, random: np.ndarray, layers: list[int],
              key: str | None = None):
    """Passages with cached activations -> (rows, proj, rand, each): one memtest row
    per passage, proj[name] (n, 2 contexts, L) for each (L, d) direction in `dirs`,
    rand (n, 2, L, R) for the random directions (L, R, d), and each[name]
    (n, K, L), the chat-context projection under every single prompt of the pool
    (proj's chat entry is their mean). `layers` are those of the directions; the
    cache must have been made at the same ones, and with one prompt pool: the one
    with pool_key `key`, if given."""
    rows = [r for c, r in passages(mem_rows).items() if (docs_dir / f"{c}.npz").exists()]
    means, each, pools = [], {k: [] for k in dirs}, set()
    for r in rows:
        with np.load(docs_dir / f"{r['cand_id']}.npz") as z:
            assert z["layers"].tolist() == list(layers), f"docs/{r['cand_id']}.npz was made at other layers than the axis"
            pool = str(z["pool"]) if "pool" in z.files else None
            assert pool is not None and key in (None, pool), (
                f"docs/{r['cand_id']}.npz was made with another prompt pool than doc_prompts.jsonl holds now "
                "(or before there was a pool); rerun doc_signals")
            pools.add(pool)
            means.append([z[f"mean_{c}"] for c in CONTEXTS])
            e = z["mean_chat_each"].astype(np.float32)
            for k, v in dirs.items():
                each[k].append(np.einsum("kld,ld->kl", e, v))
    assert len(pools) <= 1, f"the passages in {docs_dir} were made with {len(pools)} different prompt pools; rerun doc_signals"
    means = np.array(means, dtype=np.float32).reshape(len(rows), len(CONTEXTS), *random.shape[::2])
    return (rows, {k: np.einsum("ncld,ld->ncl", means, v) for k, v in dirs.items()},
            np.einsum("ncld,lrd->nclr", means, random), {k: np.array(v, dtype=np.float32) for k, v in each.items()})


def _rows(head: dict, b: dict, layers: list[int], null: np.ndarray | None = None,
          per_prompt: np.ndarray | None = None) -> list[dict]:
    """One output row per context and layer from a bootstrap result of shape (2, L);
    null (2, L, R) is the same statistic for the random directions. per_prompt
    (K, L) is the statistic under each single prompt of the pool: its range goes
    on the chat rows as prompt_min, prompt_max."""
    out = []
    for c, ctx in enumerate(CONTEXTS):
        for l, layer in enumerate(layers):
            row = {**head, "context": ctx, "layer": layer, **{k: float(v[c, l]) for k, v in b.items()}}
            if null is not None:
                row.update(null_summary(row["est"], null[c, l]))
            if per_prompt is not None and ctx == "chat":
                row.update(prompt_min=float(per_prompt[:, l].min()), prompt_max=float(per_prompt[:, l].max()))
            out.append(row)
    return out


def rq5(mem_rows: list[dict], rows: list[dict], proj: dict, rand: np.ndarray, layers: list[int],
        primary: int, cfg: dict, each: dict | None = None) -> list[dict]:
    """p-bar of emitted minus not-emitted documents, among those memorized under
    each prompt format of the memorization test:
        matched  mean difference over Phase 1's matched pairs (bootstrap over pairs)
        all      difference of the two group means, unmatched (bootstrap over documents)
    for every direction, context and layer, with the random-direction null.
    `p_holm` covers the rows at the primary layer. With `each` (doc_table), the
    chat rows also get prompt_min and prompt_max: the smallest and the largest
    value of the same difference under one prompt of the pool at a time, i.e. how
    much the wording of the user turn moves it."""
    at = {r["cand_id"]: i for i, r in enumerate(rows)}
    have = [r for r in mem_rows if r["cand_id"] in at]
    out = []
    for fmt in sorted({r["format"] for r in have}):
        pairs = matched_pairs(have, fmt)                      # (emitted row, not-emitted row)
        mem = [r for r in have if r["format"] == fmt and r["memorized"]]
        ix_mem, emitted = np.array([at[r["cand_id"]] for r in mem], dtype=int), np.array([r["emitted"] for r in mem], dtype=bool)
        tests = []                                            # (comparison, n, n_emitted, stat(x, ix))
        if len(pairs) >= 2:
            a, b = ([at[r["cand_id"]] for r in side] for side in zip(*pairs))
            tests.append(("matched", len(pairs), len(pairs), lambda x, ix: nanmean((x[a] - x[b])[ix])))
        if 0 < emitted.sum() < len(mem):
            tests.append(("all", len(mem), int(emitted.sum()),
                          lambda x, ix: nanmean(x[ix_mem][ix][emitted[ix]]) - nanmean(x[ix_mem][ix][~emitted[ix]])))
        for name, n, n_emitted, stat in tests:
            head = {"comparison": name, "format": fmt, "n": n, "n_emitted": n_emitted}
            null = stat(rand, np.arange(n))
            for sig, x in proj.items():
                res = bootstrap(lambda ix: stat(x, ix), np.arange(n), cfg["n_boot"], cfg["seed"])
                per = None if each is None else np.stack([stat(each[sig][:, k], np.arange(n))
                                                          for k in range(each[sig].shape[1])])
                out += _rows({**head, "signal": sig}, res, layers, null, per)
    add_holm(out, lambda r: r["layer"] == primary)
    return out


def rq6(rows: list[dict], labels: dict, proj: dict, layers: list[int], primary: int, cfg: dict) -> list[dict]:
    """p-bar by provenance class, as regression coefficients relative to the
    largest class:
        unadjusted  p-bar ~ class
        adjusted    p-bar ~ class + log10(1 + duplication count) + register projection
    Classes: the corpus subset of the document (scheme "subset", every passage)
    and the labelled source type of the event that emitted it (scheme
    "source_type", emitted passages only). Classes with fewer than
    docs.min_class_docs passages are left out. Bootstrap over documents; `p_holm`
    covers the class terms of the adjusted models at the primary layer."""
    schemes = {"subset": [r["subset"] for r in rows],
               "source_type": [labels.get(r["event_id"], {}).get("source_type") for r in rows]}
    out = []
    for scheme, cls in schemes.items():
        count = Counter(c for c in cls if c)
        kept = sorted((c for c, n in count.items() if n >= cfg["docs"]["min_class_docs"]), key=lambda c: (-count[c], c))
        if len(kept) < 2:
            continue
        sel = np.array([c in kept for c in cls])
        cls_sel = np.array([c for c in cls if c in kept])
        dup = np.log10(1 + np.array([r["dup_count"] for r in rows], dtype=float)[sel])
        y = proj["p"][sel]
        for model in ("unadjusted", "adjusted"):
            terms = [f"{c} vs {kept[0]}" for c in kept[1:]]
            cols = [np.ones(len(y))] + [(cls_sel == c).astype(float) for c in kept[1:]]
            reg = None
            if model == "adjusted":
                terms.append("log10_dup")
                cols.append(dup)
                if "register" in proj:
                    terms.append("register")
                    reg = proj["register"][sel]
            X = np.stack(cols, axis=1)

            def fit(ix):
                """Coefficients (terms, 2 contexts, L), the intercept dropped."""
                beta = np.empty((len(terms), len(CONTEXTS), len(layers)))
                for c in range(len(CONTEXTS)):
                    for l in range(len(layers)):
                        Xi = X[ix] if reg is None else np.column_stack([X[ix], reg[ix, c, l]])
                        beta[:, c, l] = np.linalg.lstsq(Xi, y[ix, c, l], rcond=None)[0][1:]
                return beta
            res = bootstrap(fit, np.arange(len(y)), cfg["n_boot"], cfg["seed"])
            for t, term in enumerate(terms):
                head = {"scheme": scheme, "model": model, "term": term, "n": int(sel.sum()),
                        "n_class": count.get(term.split(" vs ")[0])}
                out += _rows(head, {k: v[t] for k, v in res.items()}, layers)
    add_holm(out, lambda r: r["layer"] == primary and r["model"] == "adjusted" and " vs " in r["term"])
    return out
