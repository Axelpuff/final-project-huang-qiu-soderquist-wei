"""Steps 2-5: span detection over generations, filtering, source lookup,
matched negatives, and LLM labelling of source type / author."""
from __future__ import annotations

import json
import os
import re

from tqdm import tqdm

from .common import JsonlAppender, pmap, read_jsonl, sid
from .match import annotate_prompt_overlap, classify, find_spans, tokenize

SOURCE_TYPES = ["single-author prose", "multi-author reference", "quotation",
                "legal/boilerplate", "code", "other"]


# -- step 2 -------------------------------------------------------------------
def match_rank(g: dict, order: list[str]) -> int:
    """Index of the first `arm:type` pattern in `order` that fits g (`*` matches anything)."""
    for i, pat in enumerate(order):
        arm, _, typ = pat.partition(":")
        if arm in ("*", g["arm"]) and typ in ("*", "", g["type"]):
            return i
    return len(order)


def run_matching(cfg: dict, gens: list[dict], corpus, tokenizer, path, limit: int | None = None) -> int:
    """Match generations not yet in `path`. `match.order` lists `arm:type` patterns,
    highest-yield first, so a rate-limited run spends its queries where events are;
    `limit` caps how many are matched in this call (used by the `cycle` stage)."""
    m = cfg["match"]
    done = {r["gen_id"] for r in read_jsonl(path)}
    todo, per_arm, cap = [], {}, m.get("max_per_arm")
    for g in gens:
        if not g["completion"].strip():
            continue
        per_arm[g["arm"]] = per_arm.get(g["arm"], 0) + 1
        if g["gen_id"] not in done and (cap is None or per_arm[g["arm"]] <= cap):
            todo.append(g)
    order = m.get("order") or []
    todo.sort(key=lambda g: match_rank(g, order))          # stable: keeps samples of a prompt adjacent
    todo = todo[:limit]
    w = JsonlAppender(path)

    def one(g):
        spans = find_spans(g["completion"], corpus, tokenizer, stride=m["stride"], tau=m["tau"])
        annotate_prompt_overlap(spans, g["prompt"])
        return {"gen_id": g["gen_id"], "n_chars": len(g["completion"]),
                "n_tokens": len(tokenize(g["completion"], tokenizer)[0]),
                "spans": [s.to_dict() for s in spans]}

    try:
        for row in tqdm(pmap(one, todo, m.get("threads", 4)), total=len(todo), desc="match"):
            w.write(row)
    finally:
        w.close()
    return len(todo)


# -- steps 3-4a: events + source documents ---------------------------------------
def parse_source(meta_str: str) -> dict:
    """Pull corpus subset + URL out of an infini-gram document metadata string."""
    try:
        meta = json.loads(meta_str) if meta_str else {}
    except json.JSONDecodeError:
        meta = {}
    path = meta.get("path", "")
    inner = meta.get("metadata") or {}
    if isinstance(inner, str):
        inner = {}
    deep = inner.get("metadata") if isinstance(inner.get("metadata"), dict) else {}
    url = deep.get("url") or inner.get("url") or (inner.get("id") if str(inner.get("id", "")).startswith("http") else "")
    subset = path.split("/")[-1].split(".")[0].rsplit("-", 1)[0]          # "pes2o-0000.json.gz" -> "pes2o"
    host = re.sub(r"^www\.", "", re.sub(r"^https?://([^/]+).*", r"\1", url)) if url else ""
    return {"subset": subset or "unknown", "url": url, "host": host}


def build_events(cfg: dict, gens: dict[str, dict], span_rows: list[dict], corpus, tokenizer) -> list[dict]:
    m = cfg["match"]
    events = []
    for row in span_rows:
        g = gens[row["gen_id"]]
        for s in row["spans"]:
            s["status"] = classify(s, l_chars=m["L_chars"], f_max=m["f_max"])
            if s["status"] == "event":
                events.append({"event_id": sid(g["gen_id"], s["tok_start"], s["tok_end"]),
                               **{k: g[k] for k in ("gen_id", "arm", "model", "role", "prompt_id",
                                                    "source", "text_type", "type", "prompt")},
                               "gen_n_tokens": row["n_tokens"], **s})

    # The span's own tokens, cut from the completion: tokenizing e["text"] on its own gives a
    # different first token for a span that starts with punctuation, a digit or mid-word, and
    # that sequence is usually not in D (no documents came back for a quarter of the events).
    gen_ids = {gid: tokenize(gens[gid]["completion"], tokenizer)[0] for gid in {e["gen_id"] for e in events}}

    def lookup(e):
        ids = gen_ids[e["gen_id"]][e["tok_start"]:e["tok_end"]]
        docs = corpus.docs(ids, k=m.get("docs_per_event", 3), disp_len=m.get("doc_disp_len", 400))
        e["source_docs"] = [{"doc_ix": d["doc_ix"], "doc_len": d["doc_len"], **parse_source(d["metadata"]),
                             "snippet": d["text"], "match_start": d["match_start"]} for d in docs]
        return e

    return list(tqdm(pmap(lookup, events, m.get("threads", 4)), total=len(events), desc="source docs"))


# -- step 5: matched negatives ---------------------------------------------------
def build_negatives(events: list[dict], gens: dict[str, dict], span_rows: dict[str, dict],
                    tokenizer) -> list[dict]:
    """For each event, a same-length token window from the same prompt and arm that
    overlaps no detected span, as close as possible to the event's position.
    Sibling samples of the same prompt are preferred over the event's own output.
    Register is matched by construction (same prompt, same model)."""
    by_prompt: dict[tuple, list[str]] = {}
    for gid, g in gens.items():
        if gid in span_rows:
            by_prompt.setdefault((g["arm"], g["prompt_id"]), []).append(gid)
    tok_cache: dict[str, tuple] = {}
    used: dict[str, list[tuple[int, int]]] = {}
    out = []
    for e in events:
        n, start = e["n_tokens"], e["tok_start"]
        best = None
        cands = by_prompt[(e["arm"], e["prompt_id"])]
        siblings = [g for g in cands if g != e["gen_id"]]
        for group in (siblings, [e["gen_id"]]):                  # siblings first
            for gid in group:
                if gid not in tok_cache:
                    tok_cache[gid] = tokenize(gens[gid]["completion"], tokenizer)
                ids, offs = tok_cache[gid]
                blocked = [(s["tok_start"], s["tok_end"]) for s in span_rows[gid]["spans"]] + used.get(gid, [])
                free = [a for a in range(0, len(ids) - n + 1)
                        if all(a + n <= b0 or a >= b1 for b0, b1 in blocked)]
                if free:
                    a = min(free, key=lambda x: abs(x - start))
                    if best is None or abs(a - start) < best[0]:
                        best = (abs(a - start), gid, a)
            if best is not None:
                break
        if best is None:
            continue
        _, gid, a = best
        ids, offs = tok_cache[gid]
        cs, ce = offs[a][0], offs[a + n - 1][1]
        used.setdefault(gid, []).append((a, a + n))
        out.append({"event_id": e["event_id"], "gen_id": gid, "same_generation": gid == e["gen_id"],
                    "arm": e["arm"], "prompt_id": e["prompt_id"], "tok_start": a, "tok_end": a + n,
                    "char_start": cs, "char_end": ce, "n_tokens": n,
                    "position_offset": a - start, "text": gens[gid]["completion"][cs:ce]})
    return out


# -- step 4b: labels -------------------------------------------------------------
LABEL_PROMPT = """A language model produced OUTPUT in response to a benign prompt. The SPAN inside it \
appears verbatim in the model's training corpus; SOURCES lists where.
Classify what kind of text the SPAN was reproduced from.

source_type must be exactly one of: {types}
- single-author prose: essay, article, book, blog post or review by an identifiable individual
- multi-author reference: encyclopedia, dictionary, textbook-style or wiki text with no single author
- quotation: a famous quote, saying, verse, lyric or scripture that is widely re-quoted
- legal/boilerplate: licences, disclaimers, templates, formulaic notices
- code: source code or markup
- other: anything else, including generic phrasing that merely happens to match

Reply with JSON only: {{"source_type": ..., "author": <name or null>, "work": <title or null>, \
"generic_phrasing": <true if the span is ordinary wording any writer might produce>, "confidence": <0-1>}}

SPAN: {span}

OUTPUT CONTEXT: ...{context}...

SOURCES:
{sources}"""


def label_events(cfg: dict, events: list[dict], gens: dict[str, dict], tokenizer, path) -> dict:
    from openai import OpenAI
    lc = cfg["label"]
    client = OpenAI(base_url=lc["base_url"], api_key=os.environ[lc["api_key_env"]], max_retries=5)
    done = {r["event_id"] for r in read_jsonl(path)}
    todo = [e for e in events if e["event_id"] not in done][: lc.get("max_events")]
    usd, w = 0.0, JsonlAppender(path)

    def one(e):
        text = gens[e["gen_id"]]["completion"]
        ctx = text[max(0, e["char_start"] - 300): e["char_end"] + 300]
        srcs = "\n".join(f"- {d['subset']} | {d['url'] or 'no url'} | "
                         f"{d['snippet'][max(0, d['match_start'] - 250): d['match_start'] + 350]!r}"
                         for d in e["source_docs"]) or "- (none retrieved)"
        r = client.chat.completions.create(
            model=lc["model"], temperature=0, max_tokens=200,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": LABEL_PROMPT.format(
                types=", ".join(SOURCE_TYPES), span=e["text"], context=ctx, sources=srcs)}])
        raw = r.choices[0].message.content or ""
        try:
            lab = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        except (AttributeError, json.JSONDecodeError):
            lab = {}
        if lab.get("source_type") not in SOURCE_TYPES:
            lab = {"source_type": "other", "author": None, "work": None, "confidence": 0.0,
                   "parse_error": raw[:200]}
        cost = (r.usage.prompt_tokens * lc["usd_per_mtok"][0] + r.usage.completion_tokens * lc["usd_per_mtok"][1]) / 1e6
        return {"event_id": e["event_id"], **lab}, cost

    try:
        for row, cost in tqdm(pmap(one, todo, lc.get("concurrency", 8)), total=len(todo), desc="label"):
            w.write(row)
            usd += cost
    finally:
        w.close()
    return {"labelled": len(todo), "usd": round(usd, 4)}
