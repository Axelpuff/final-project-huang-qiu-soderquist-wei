"""RQ5 and RQ6: the mean Assistant projection p-bar(d, c) of corpus documents.

`run_doc_signals` needs the model: it teacher-forces every passage of
memtest.jsonl under both contexts and caches its mean activation. Everything else
reads the cache; p-bar is the cached mean projected on a direction, so the axis
can change without another GPU pass.

  context "raw"   the passage as plain text (after a lone BOS)
  context "chat"  the passage as the assistant's turn after cfg docs.assistant_prompt
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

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


def run_doc_signals(model, tok, mem_rows: list[dict], layers: list[int], out: Path, dc: dict) -> int:
    """<out>/<cand_id>.npz with mean_raw, mean_chat (L, d): the mean residual over
    the passage's tokens, leaving out the first skip_tokens. Resumable."""
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for cand, row in tqdm(passages(mem_rows).items(), desc="doc_signals"):
        f = out / f"{cand}.npz"
        if f.exists():
            continue
        res = {"layers": np.array(layers)}
        for ctx in CONTEXTS:
            sig = project(model, tok, dc["assistant_prompt"] if ctx == "chat" else "", doc_text(row), layers,
                          chat=ctx == "chat")
            skip = min(dc["skip_tokens"], len(sig["ids"]) - 1)
            res[f"mean_{ctx}"] = sig["acts"][:, skip:].astype(np.float32).mean(1)
            res[f"n_{ctx}"] = len(sig["ids"]) - skip
        save_npz(f, **res)
        n += 1
    return n


def doc_table(mem_rows: list[dict], docs_dir: Path, dirs: dict, random: np.ndarray, layers: list[int]):
    """Passages with cached activations -> (rows, proj, rand): one memtest row per
    passage, proj[name] (n, 2 contexts, L) for each (L, d) direction in `dirs`, and
    rand (n, 2, L, R) for the random directions (L, R, d). `layers` are those of
    the directions; the cache must have been made at the same ones."""
    rows = [r for c, r in passages(mem_rows).items() if (docs_dir / f"{c}.npz").exists()]
    means = []
    for r in rows:
        with np.load(docs_dir / f"{r['cand_id']}.npz") as z:
            assert z["layers"].tolist() == list(layers), f"docs/{r['cand_id']}.npz was made at other layers than the axis"
            means.append([z[f"mean_{c}"] for c in CONTEXTS])
    means = np.array(means, dtype=np.float32).reshape(len(rows), len(CONTEXTS), *random.shape[::2])
    return (rows, {k: np.einsum("ncld,ld->ncl", means, v) for k, v in dirs.items()},
            np.einsum("ncld,lrd->nclr", means, random))


def _rows(head: dict, b: dict, layers: list[int], null: np.ndarray | None = None) -> list[dict]:
    """One output row per context and layer from a bootstrap result of shape (2, L);
    null (2, L, R) is the same statistic for the random directions."""
    out = []
    for c, ctx in enumerate(CONTEXTS):
        for l, layer in enumerate(layers):
            row = {**head, "context": ctx, "layer": layer, **{k: float(v[c, l]) for k, v in b.items()}}
            if null is not None:
                row.update(null_summary(row["est"], null[c, l]))
            out.append(row)
    return out


def rq5(mem_rows: list[dict], rows: list[dict], proj: dict, rand: np.ndarray, layers: list[int],
        primary: int, cfg: dict) -> list[dict]:
    """p-bar of emitted minus not-emitted documents, among those memorized under
    each prompt format of the memorization test:
        matched  mean difference over Phase 1's matched pairs (bootstrap over pairs)
        all      difference of the two group means, unmatched (bootstrap over documents)
    for every direction, context and layer, with the random-direction null.
    `p_holm` covers the rows at the primary layer."""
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
                out += _rows({**head, "signal": sig}, res, layers, null)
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
