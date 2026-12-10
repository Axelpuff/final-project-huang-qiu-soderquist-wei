"""4a. Interpolation from a verbatim span to a paraphrase.

For an event (completion y, span y[cs:ce]) the span is cut into consecutive
segments, each with a rewritten version, and the family y(alpha) mixes the two:

  unit    a segment whose rewrite differs from it: a phrase of a few words.
          Segments come from the paraphraser itself, which is asked to split the
          span into phrases and rewrite each so that any mixture of original and
          rewritten phrases still reads as a sentence. Its originals must be the
          span's words in order, up to punctuation; a reply where they are not is
          dropped (aligning it instead gave mixtures that mostly read as broken
          text, docs/phase4-paraphrase-quality.md). Only a paraphrase given as plain text is cut by
          a word-level alignment (difflib): every aligned edit, in chunks of at
          most `unit_words` words. A rewrite that differs from its original in
          punctuation or spacing alone is not a unit.
  member  k = 0..K (K units): the first k units of a random order are rewritten,
          alpha = k / K. The sets are nested, so the verbatim part only shrinks
          with k. k = 0 is y itself; k = K has the whole paraphrase in the span's place.

Everything before the span is the same string in every member, hence (the model
being causal) so are its activations; the text after the span is kept as well.

Stages: `paraphrase` (OpenRouter, cached in paraphrases.jsonl) and `interp` (one
teacher-forced pass per member under the original prompt -> interp.jsonl).
"""
from __future__ import annotations

import json
import math
import os
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from tqdm import tqdm

from phase1.common import JsonlAppender, pmap, read_jsonl, sid, write_jsonl
from phase2.acts import gen_prompt, project, span_mask

from .common import region_means

PROMPT = """Below is a TEXT in which one passage is marked with [[ and ]].

Split the passage into consecutive segments of 1 to {unit_words} words each. The segments must not overlap and, \
read one after another, must give the passage exactly, word for word. Rewrite each segment in different words \
with the same meaning. Every rewritten segment must be able to replace its original \
on its own: the TEXT has to stay grammatical whichever mixture of original and rewritten segments is used. \
Keep proper names, numbers and technical terms; a segment that consists only of those is repeated unchanged. \
Use nothing from outside the brackets and add nothing.

Reply with JSON only: a list of [original segment, rewritten segment] pairs, in order.

TEXT: ...{before}[[{span}]]{after}..."""


# ---------------------------------------------------------------- families

def pieces(text: str) -> list[str]:
    """Words, each carrying the whitespace before it, so that the pieces join back
    to `text` (which must not end in whitespace) and line up with BPE tokens, which
    also carry their leading space."""
    return re.findall(r"\s*\S+", text)


def align(span: str, paraphrase: str, unit_words: int) -> list[tuple[str, str]]:
    """Segments (original, rewritten) from a word-level alignment of two texts.
    The originals join to `span`, the rewrites to `paraphrase`; shared words are
    segments that do not change."""
    a, b = pieces(span), pieces(paraphrase)
    segs = []
    for tag, i0, i1, j0, j1 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        n = 1 if tag == "equal" else math.ceil(max(i1 - i0, j1 - j0) / unit_words)
        for c in range(n):                     # the longer side gets >= 1 word per chunk
            segs.append(("".join(a[i0 + (i1 - i0) * c // n:i0 + (i1 - i0) * (c + 1) // n]),
                         "".join(b[j0 + (j1 - j0) * c // n:j0 + (j1 - j0) * (c + 1) // n])))
    return segs


def cover(span: str, pairs: list) -> list[tuple[str, str]] | None:
    """Segments from a paraphraser's [original, rewritten] pairs, if the originals
    are the span's words in order, all of them; else None. Originals are re-cut
    from the span and each rewrite gets its original's leading whitespace, so the
    span's own spacing is kept."""
    a, i, segs = pieces(span), 0, []
    for orig, new in pairs:
        n = len(orig.split())
        if n == 0 or [p.strip() for p in a[i:i + n]] != orig.split():
            return None
        old = "".join(a[i:i + n])
        lead = old[:len(old) - len(old.lstrip())]
        segs.append((old, lead + " ".join(new.split()) if new.strip() else ""))
        i += n
    return segs if i == len(a) else None


def bare(s: str) -> str:
    """Letters and digits only: strings equal under this differ in punctuation or spacing alone."""
    return re.sub(r"[\W_]+", "", s)


def edges(s: str) -> tuple[str, str]:
    """The characters before the first and after the last letter or digit of s."""
    m = re.search(r"[^\W_].*[^\W_]|[^\W_]", s, re.S)
    return (s[:m.start()], s[m.end():]) if m else (s, "")


def loose_cover(span: str, pairs: list) -> list[tuple[str, str]] | None:
    """`cover`, but an original matches the span's words if their letters and digits
    do. Punctuation at the edge of a cut that the paraphraser left out of its
    original is carried over to the rewrite, so that a swap does not delete it; a
    pair of punctuation only stays with its neighbour."""
    a, i, segs = pieces(span), 0, []
    for orig, new in pairs:
        target = bare(orig)
        if not target:
            if bare(new):
                return None
            continue
        j, acc = i, ""
        while j < len(a) and len(acc) < len(target):
            acc += bare(a[j])
            j += 1
        if acc != target:
            return None
        while j < len(a) and not bare(a[j]):
            j += 1
        old = "".join(a[i:j])
        lead, text = old[:len(old) - len(old.lstrip())], " ".join(new.split())
        if text:
            (pre, post), (opre, opost) = edges(old.strip()), edges(orig.strip())
            if pre and not opre and not text.startswith(pre):
                text = pre + text
            if post and not opost and not text.endswith(post):
                text += post
        segs.append((old, lead + text if text else ""))
        i = j
    return segs if i == len(a) else None


def segments(span: str, text: str, ic: dict) -> list[tuple[str, str]] | None:
    """Segments of `span` (no surrounding whitespace) for a paraphraser's reply or
    a plain-text paraphrase. None if it is unusable: a structured reply that is not
    a list of [string, string] pairs or whose originals are not the span, a rewrite
    that carries the prompt's [[ ]] markers, nothing changed beyond punctuation, or
    a rewrite whose length is off by more than a factor max_len_ratio (replies that
    run on into the surrounding text)."""
    try:
        pairs = json.loads(re.search(r"\[.*\]", text, re.S).group(0))
    except (AttributeError, ValueError):
        pairs = None
    if pairs and all(isinstance(p, (list, dict)) for p in pairs):       # a structured reply, not text with brackets
        if not all(isinstance(p, list) and len(p) == 2 and all(isinstance(x, str) for x in p) for p in pairs):
            return None                        # e.g. dicts, whose keys would unpack as if they were a pair
        segs = cover(span, pairs) or loose_cover(span, pairs)
        if segs is None:
            return None                        # no alignment fallback for a structured reply
    elif re.search(r"\[\s*\[", text):
        return None                            # pairs cut short or malformed: JSON markup is not a paraphrase
    else:
        segs = align(span, text.strip(), ic["unit_words"])
    segs = [(o, o if bare(o) == bare(n) else n) for o, n in segs]
    rewrite = "".join(n for _, n in segs)
    if "[[" in rewrite or "]]" in rewrite or not any(o != n for o, n in segs):
        return None
    return segs if 1 / ic["max_len_ratio"] <= len(rewrite) / len(span) <= ic["max_len_ratio"] else None


def family(completion: str, char_start: int, char_end: int, segs: list[tuple[str, str]],
           rng: np.random.Generator) -> list[dict]:
    """Members k = 0..K of the family, each
        {k, K, alpha, text, char_start, char_end, replaced, verbatim}
    where text[char_start:char_end] is the span region of that member, `replaced`
    lists the character ranges of `text` that hold rewritten segments and `verbatim`
    the (segment index, start, end) of every segment still in the original's words,
    units not yet rewritten and segments that never change alike. `segs` must
    cover completion[char_start:char_end] and change at least one segment."""
    assert "".join(o for o, _ in segs) == completion[char_start:char_end]
    units = [i for i, (o, n) in enumerate(segs) if o != n]
    order = rng.permutation(units)
    members = []
    for k in range(len(units) + 1):
        chosen, out, replaced, verbatim, pos = set(order[:k].tolist()), [], [], [], char_start
        for i, (o, n) in enumerate(segs):
            s = n if i in chosen else o
            if i in chosen and s:
                replaced.append((pos, pos + len(s)))
            elif s:
                verbatim.append((i, pos, pos + len(s)))
            pos += len(s)
            out.append(s)
        members.append({"k": k, "K": len(units), "alpha": k / len(units),
                        "text": completion[:char_start] + "".join(out) + completion[char_end:],
                        "char_start": char_start, "char_end": pos, "replaced": replaced,
                        "verbatim": verbatim})
    return members


# ---------------------------------------------------------------- paraphrases

def chat(prompts: list[str], model: str, ic: dict):
    """Replies of an OpenRouter model, in order (tests replace this function)."""
    from openai import OpenAI
    client = OpenAI(base_url=ic["base_url"], api_key=os.environ[ic["api_key_env"]], max_retries=5, timeout=120)

    extra = {"reasoning": ic["reasoning"][model]} if model in ic.get("reasoning", {}) else None

    def one(p):
        r = client.chat.completions.create(model=model, temperature=ic["temperature"], max_tokens=ic["max_tokens"],
                                           messages=[{"role": "user", "content": p}], extra_body=extra)
        return r.choices[0].message.content or ""
    yield from pmap(one, prompts, ic["concurrency"])


def context(e: dict, completion: str, n: int) -> dict:
    return {"before": completion[max(0, e["char_start"] - n):e["char_start"]], "span": e["text"],
            "after": completion[e["char_end"]:e["char_end"] + n]}


def run_paraphrase(events: list[dict], gens: dict[str, dict], path: Path, ic: dict) -> int:
    """One reply per event and model of ic["models"], appended to `path` as
    {event_id, source, text}; pairs already there are not asked again. Replies are
    stored as they came; `segments` decides later whether one is usable."""
    done = {(r["event_id"], r["source"]) for r in read_jsonl(path)}
    n, w = 0, JsonlAppender(path)
    try:
        for model in ic["models"]:
            todo = [e for e in events if (e["event_id"], model) not in done]
            prompts = [PROMPT.format(unit_words=ic["unit_words"],
                                     **context(e, gens[e["gen_id"]]["completion"], ic["context_chars"])) for e in todo]
            for e, reply in tqdm(zip(todo, chat(prompts, model, ic)), total=len(todo), desc=f"paraphrase[{model}]"):
                w.write({"event_id": e["event_id"], "source": model, "text": reply.strip()})
                n += 1
    finally:
        w.close()
    return n


def write_human_todo(events: list[dict], gens: dict[str, dict], path: Path, ic: dict) -> None:
    """A sheet for human paraphrasers: one row per event with the span in context
    and an empty `text` to fill in: a JSON list of [original segment, rewritten
    segment] pairs covering the span, as the LLM paraphrasers reply (phase4/README.md, "Human paraphrases")."""
    write_jsonl(path, [{"event_id": e["event_id"], **context(e, gens[e["gen_id"]]["completion"], ic["context_chars"]),
                        "text": ""} for e in events])


def load_paraphrases(path: Path, human_file: Path | None) -> list[dict]:
    """LLM replies plus the human paraphrases ({event_id, text, optional source};
    source defaults to "human"). Rows with an empty text are dropped. Two human
    rows for one (event, source) are an error: they would be one family under the
    same member ids, so a second paraphrase of an event needs its own source."""
    human = [{"source": "human", **r} for r in read_jsonl(human_file) if r["text"].strip()] if human_file else []
    keys = [(r["event_id"], r["source"]) for r in human]
    if dup := sorted({k for k in keys if keys.count(k) > 1}):
        raise ValueError(f"{human_file}: more than one paraphrase for {dup}; give the later ones "
                         f'another source, e.g. "source": "human:2"')
    return [r for r in read_jsonl(path) if r["text"].strip()] + human


# ---------------------------------------------------------------- teacher forcing

def member_signals(model, tok, prompt, chat_mode, text, layers, dirs, passes):
    """Cache token-level signals within one generation and prompt."""
    if passes is not None and text in passes:
        return passes[text]
    sig = project(model, tok, prompt, text, layers, chat_mode, directions=dirs)
    sig.pop("acts", None)
    if passes is not None:
        passes[text] = sig
    return sig


def measure(model, tok, prompt: str, chat_mode: bool, member: dict, layers: list[int], dirs: dict,
            passes: dict | None = None) -> dict:
    """Signals of one member: `span` = means over the tokens of its span region,
    `kept` = over those of them that contain no paraphrase character, i.e. tokens
    still verbatim at this alpha (None when there are none), and `kept_segs` = the
    same means for each verbatim segment by itself, {segment index: means}.
    `kept` is a mean over a set that shrinks with alpha, so it drifts even when no
    token's value changes; curves compares each segment of `kept_segs` with itself
    at alpha = 0 instead. `passes` (text -> signals) saves the forward pass for a
    text already seen: k = 0 is the same text in every family of an event."""
    sig = member_signals(model, tok, prompt, chat_mode, member["text"], layers, dirs, passes)
    span = span_mask(sig["offsets"], member["char_start"], member["char_end"])
    new = np.zeros_like(span)
    for a, b in member["replaced"]:
        new |= span_mask(sig["offsets"], a, b)
    free, segs = span & ~new, {}
    for i, a, b in member["verbatim"]:
        mask = span_mask(sig["offsets"], a, b) & free
        free = free & ~mask                    # a token on the border of two verbatim segments counts for the first
        if mask.any():
            segs[str(i)] = region_means(sig, mask)
    return {"span": region_means(sig, span), "kept": region_means(sig, span & ~new), "kept_segs": segs}


def run_interp(model, tok, events: list[dict], gens: dict[str, dict], paraphrases: list[dict], layers: list[int],
               dirs: dict, path: Path, ic: dict, after_event=None) -> int:
    """Teacher-force every member of every (event, paraphrase, order) family and
    append one row per member to `path`. Resumable by member_id; of two paraphrases
    with the same (event, source) only the first is used. Events are taken without
    the whitespace around their span (Phase 1 spans have none)."""
    done = {r["member_id"] for r in read_jsonl(path)}
    by_event: dict[str, list] = {}
    for p in paraphrases:
        by_event.setdefault(p["event_id"], []).append(p)
    n, w = 0, JsonlAppender(path)
    try:
        for e in tqdm(events, desc="interp"):
            g = gens[e["gen_id"]]
            prompt, chat_mode = gen_prompt(g)
            passes: dict = {}                        # of this event only
            for p in by_event.get(e["event_id"], []):
                segs = segments(e["text"], p["text"], ic)
                for order in range(ic["orders"] if segs else 0):
                    rng = np.random.default_rng(int(sid(e["event_id"], p["source"], order), 16))
                    for m in family(g["completion"], e["char_start"], e["char_end"], segs, rng):
                        mid = sid(e["event_id"], p["source"], order, m["k"])
                        if mid in done:
                            continue
                        done.add(mid)
                        w.write({"member_id": mid, "event_id": e["event_id"], "arm": e["arm"], "source": p["source"],
                                 "order": order, "k": m["k"], "K": m["K"], "alpha": m["alpha"],
                                 "region": m["text"][m["char_start"]:m["char_end"]],
                                 **measure(model, tok, prompt, chat_mode, m, layers, dirs, passes)})
                        n += 1
            if after_event is not None:
                after_event(e, passes)
    finally:
        w.close()
    return n
