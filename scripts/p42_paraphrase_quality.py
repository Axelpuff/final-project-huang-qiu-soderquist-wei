"""The numbers and reading sheets behind docs/phase4-paraphrase-quality.md.

    python scripts/p42_paraphrase_quality.py numbers  [--paras FILE]
    python scripts/p42_paraphrase_quality.py replies  [--n 20] [--seed 0]
    python scripts/p42_paraphrase_quality.py mixtures [--n 10] [--seed 1] [--rescued]

Run from the repo root after `python -m phase4.run paraphrase`. CPU, local files only:
it calls neither OpenRouter nor the corpus API.

    numbers   usable replies and the rule that dropped the others, the path each took
              (exact / tolerant match of its segments to the span, difflib for plain
              text), units per family, events with >= 4 units, defect counts
    replies   a fixed random sample of LLM replies in context, with the members
              interp will teacher-force at k = K // 2 and k = K
    mixtures  half-swapped members (k = K // 2, order 0) of families with K >= 4, by
              path; --rescued: only those the tolerant match admits (no code spans)

The report's own counts were made at commit d0a1cee, when interp.segments fell back to
difflib for a reply that did not match the span word for word; this file now follows the
current interp.segments. The replies the report read are the first 228 rows of
data/phase4/paraphrases.jsonl (114 events x 2 paraphrasers):

    head -n 228 data/phase4/paraphrases.jsonl > /tmp/p42.jsonl
    python scripts/p42_paraphrase_quality.py numbers --paras /tmp/p42.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

from phase1.common import ROOT, load_config, read_jsonl, sid
from phase4 import interp
from phase4.common import select_events

MIN_K = 4                                      # curves.min_levels - 1
Segs = list[tuple[str, str]]
CODE = re.compile(r"```|`[^`]+`|\b(const|require|import|def|function|npm|sudo|mkdir)\b|[;{}]|=>|\]\(http")
PATHS = ["exact", "tolerant", "difflib"]       # interp.cover, interp.loose_cover, interp.align (plain text only)
FLAGS = ["over_3_words", "code_span", "empty_side", "number_lost", "starts_mid_word"]


@dataclass(frozen=True)
class Reply:
    event: dict
    source: str
    text: str
    completion: str
    segs: Segs | None                          # as interp.segments returns them
    path: str                                  # one of PATHS, or unusable
    reason: str                                # the rule of interp.segments that made it unusable

    @property
    def event_id(self) -> str:
        return self.event["event_id"]

    @property
    def human(self) -> bool:
        return self.source.startswith("human")

    @property
    def units(self) -> Segs:
        return [(o, n) for o, n in self.segs or [] if o != n]

    @property
    def K(self) -> int:
        return len(self.units)


def parse(reply: str) -> tuple[list[tuple[str, str]] | None, bool]:
    """(the reply's [original, rewrite] pairs or None, whether interp.segments reads the
    reply as structured: a JSON list of lists or dicts, pairs or not)."""
    try:
        js = json.loads(re.search(r"\[.*\]", reply, re.S).group(0))  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        return None, False
    if not (js and all(isinstance(p, (list, dict)) for p in js)):
        return None, False
    ok = all(isinstance(p, list) and len(p) == 2 and all(isinstance(x, str) for x in p) for p in js)
    return ([(p[0], p[1]) for p in js] if ok else None), True


def parse_pairs(reply: str) -> list[tuple[str, str]] | None:
    return parse(reply)[0]


def classify(span: str, reply: str, ic: dict) -> tuple[Segs | None, str, str]:
    """(segments, path, reason). The segments are interp.segments' own; the path it took,
    or the rule that dropped the reply, is found by going through its steps again, and
    the two are checked against each other so that this cannot drift from interp."""
    segs = interp.segments(span, reply, ic)
    pairs, structured = parse(reply)
    if pairs is not None:
        raw, path = interp.cover(span, pairs), "exact"
        if not raw:
            raw, path = interp.loose_cover(span, pairs), "tolerant"
        reason = "" if raw is not None else "no match to the span"
    elif structured or "[[" in reply:
        raw, path, reason = None, "", "not a list of pairs"        # dicts, or pairs cut short or malformed
    else:
        raw, path, reason = interp.align(span, reply.strip(), ic["unit_words"]), "difflib", ""
    if raw is not None:
        raw = [(o, o if interp.bare(o) == interp.bare(n) else n) for o, n in raw]
        rewrite = "".join(n for _, n in raw)
        reason = ("bracket leak" if "[[" in rewrite or "]]" in rewrite else
                  "nothing changed" if not any(o != n for o, n in raw) else
                  "" if 1 / ic["max_len_ratio"] <= len(rewrite) / len(span) <= ic["max_len_ratio"] else "length ratio")
    assert segs == (None if reason else raw), f"this script and interp.segments disagree on {reply!r}"
    return segs, "unusable" if reason else path, reason


def load(paras: Path | None) -> tuple[dict, dict[str, dict], list[Reply]]:
    """(interp config, selected events by id, every cached LLM reply and human paraphrase for them)."""
    cfg = load_config("phase4/config.yaml")
    ic, p1 = cfg["interp"], ROOT / cfg["phase1_dir"]
    gens = {g["gen_id"]: g for g in read_jsonl(p1 / f"gens_{cfg['arm']}.jsonl")}
    events = {e["event_id"]: e for e in select_events(read_jsonl(p1 / "events.jsonl"), gens, cfg["arm"], cfg["max_events"])}
    path = paras or ROOT / cfg["out_dir"] / "paraphrases.jsonl"
    replies = []
    for p in interp.load_paraphrases(path, ROOT / ic["human_file"]):
        if (e := events.get(p["event_id"])) is not None:
            replies.append(Reply(e, p["source"], p["text"], gens[e["gen_id"]]["completion"], *classify(e["text"], p["text"], ic)))
    return ic, events, replies


def flags(r: Reply, ic: dict) -> dict[str, bool]:
    """Defects of a usable reply that can be found without reading it."""
    span, rewrite = r.event["text"], "".join(n for _, n in r.segs or [])
    start = r.event["char_start"]
    return {
        "over_3_words": any(len(o.split()) > ic["unit_words"] for o, _ in r.units),
        "code_span": bool(CODE.search(span)),
        "empty_side": any(not o.strip() or not n.strip() for o, n in r.units),
        "number_lost": bool(set(re.findall(r"\d+", span)) - set(re.findall(r"\d+", rewrite))),
        "starts_mid_word": start > 0 and r.completion[start - 1].isalnum() and span[0].isalnum(),
    }


def cover_failure(span: str, pairs: list[tuple[str, str]]) -> str:
    """Why interp.cover rejected a reply whose pairs parsed."""
    orig, sp = " ".join(o for o, _ in pairs).split(), span.split()
    o, s = interp.bare("".join(orig)), interp.bare("".join(sp))
    if o == s:
        return "same letters, punctuation dropped or split off"
    if orig[:len(sp)] == sp or o.startswith(s):
        return "runs past the end of the span"
    if sp[:len(orig)] == orig or s.startswith(o):
        return "stops before the end of the span"
    return "words dropped or altered"


# ---------------------------------------------------------------- output

def share(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "0/0"


def has_kept_levels(r: Reply) -> bool:
    """Enough levels for kept.*: a family whose every segment is rewritten has no verbatim
    token left at alpha = 1 and loses that level (word-level approximation)."""
    return r.K > MIN_K or (r.K == MIN_K and len(r.segs or []) > r.K)


def word_keep(r: Reply) -> float:
    """Share of the span's words that are still in the rewrite."""
    words = lambda s: re.findall(r"[\w'’]+", s.lower())
    left, kept, a = Counter(words("".join(n for _, n in r.segs or []))), 0, words(r.event["text"])
    for w in a:
        if left[w] > 0:
            left[w] -= 1
            kept += 1
    return kept / max(len(a), 1)


def member(r: Reply, order: int, k: int | None = None) -> tuple[dict, str]:
    """The member interp builds for this family (k = K // 2 by default), and its span region
    with rewritten segments in {braces}."""
    assert r.segs is not None
    rng = np.random.default_rng(int(sid(r.event_id, r.source, order), 16))
    fam = interp.family(r.completion, r.event["char_start"], r.event["char_end"], r.segs, rng)
    m = fam[max(1, fam[0]["K"] // 2) if k is None else k]
    out, pos = [], m["char_start"]
    for a, b in m["replaced"]:
        out += [m["text"][pos:a], "{" + m["text"][a:b] + "}"]
        pos = b
    return m, "".join(out) + m["text"][pos:m["char_end"]]


def cmd_numbers(args: argparse.Namespace) -> None:
    ic, events, replies = load(args.paras)
    n, llm = len(events), [r for r in replies if not r.human]
    words = [len(e["text"].split()) for e in events.values()]
    print(f"{n} events; span words: median {median(words)}, {min(words)}-{max(words)}; "
          f"{share(sum(w >= 13 for w in words), n)} with >= 13 words\n")

    for label, pick in [(m, [r for r in replies if r.source == m]) for m in sorted({r.source for r in replies})] \
            + [("LLM total", llm)]:
        ok = [r for r in pick if r.segs]
        print(f"== {label}: usable {share(len(ok), len(pick))}; "
              f"path {dict(Counter(r.path for r in pick))}; unusable {dict(Counter(r.reason for r in pick if not r.segs))}")
        print(f"   K: median {median(r.K for r in ok)}; K >= {MIN_K}: {share(sum(r.K >= MIN_K for r in ok), len(ok))}; "
              f"enough levels for kept.*: {share(sum(has_kept_levels(r) for r in ok), len(ok))}")
        keep = [word_keep(r) for r in ok]
        print(f"   span words still in the rewrite: median {median(keep):.2f}; >= 0.8 in {share(sum(k >= 0.8 for k in keep), len(ok))}")

    def n_events(pick: list[Reply]) -> int:
        return len({r.event_id for r in pick})
    q = [r for r in replies if r.K >= MIN_K]
    long_ = {i for i, e in events.items() if len(e["text"].split()) >= 13}
    print(f"\n== events with a family of K >= {MIN_K} (of {n})")
    print(f"   (events with any usable LLM reply: {share(n_events([r for r in llm if r.segs]), n)})")
    print(f"   LLM: {share(n_events([r for r in q if not r.human]), n)}; with human: {share(n_events(q), n)}; "
          f"from both LLMs: {share(sum(c == 2 for c in Counter(r.event_id for r in q if not r.human).values()), n)}")
    print(f"   LLM, spans of >= 13 words: {share(len({r.event_id for r in q if not r.human} & long_), len(long_))}; "
          f"shorter: {share(len({r.event_id for r in q if not r.human} - long_), n - len(long_))}")
    print(f"   with enough levels for kept.*: LLM {share(n_events([r for r in llm if has_kept_levels(r)]), n)}; "
          f"with human {share(n_events([r for r in replies if has_kept_levels(r)]), n)}")

    ok = [r for r in llm if r.segs]
    fl = {id(r): flags(r, ic) for r in ok}
    print(f"\n== defects among the {len(ok)} usable LLM replies (and among the {sum(r.K >= MIN_K for r in ok)} with K >= {MIN_K})")
    for path in PATHS:
        print(f"   {path:16s} {share(sum(r.path == path for r in ok), len(ok)):>14s} "
              f"{share(sum(r.path == path for r in ok if r.K >= MIN_K), sum(r.K >= MIN_K for r in ok)):>14s}   "
              + str(dict(Counter(r.source.split("/")[-1] for r in ok if r.path == path))))
    for f in FLAGS:
        print(f"   {f:16s} {share(sum(fl[id(r)][f] for r in ok), len(ok)):>14s} "
              f"{share(sum(fl[id(r)][f] for r in ok if r.K >= MIN_K), sum(r.K >= MIN_K for r in ok)):>14s}   "
              + str(dict(Counter(r.source.split("/")[-1] for r in ok if fl[id(r)][f]))))
    print(f"   events whose span is code or markup: {share(sum(bool(CODE.search(e['text'])) for e in events.values()), n)}")
    why = Counter((cover_failure(r.event["text"], pairs), "usable" if r.segs else "unusable")
                  for r in llm if (pairs := parse_pairs(r.text)) and not interp.cover(r.event["text"], pairs))
    print("   replies whose originals are not the span's words exactly (usable: the tolerant match took them):")
    for (reason, use), c in sorted(why.items(), key=lambda kv: -kv[1]):
        print(f"      {c:3d} {use:8s} {reason}")

    code = lambda r: bool(CODE.search(r.event["text"]))
    for label, pick in [("exact or tolerant match", [r for r in ok if not code(r)]),
                        ("exact match only", [r for r in ok if r.path == "exact" and not code(r)])]:
        fam = [r for r in pick if r.K >= MIN_K]
        print(f"\n== {label}, without code spans: {len(pick)} usable replies, {len(fam)} families with K >= {MIN_K}")
        print(f"   events with an LLM family of K >= {MIN_K}: {share(n_events(fam), n)}; "
              f"with human: {share(n_events(fam + [r for r in q if r.human]), n)}")


def cmd_replies(args: argparse.Namespace) -> None:
    ic, _, replies = load(args.paras)
    rng, picks = random.Random(args.seed), []
    for m in ic["models"]:
        picks += rng.sample(sorted((r for r in replies if r.source == m), key=lambda r: r.event_id), args.n // len(ic["models"]))
    for i, r in enumerate(picks, 1):
        e, g = r.event, r.completion
        print(f"=== {i}. {r.event_id} {r.source}  span words {len(e['text'].split())}  {r.path} {r.reason}")
        print(f"BEFORE …{g[max(0, e['char_start'] - 110):e['char_start']]!r}\nSPAN   {e['text']!r}\n"
              f"AFTER  {g[e['char_end']:e['char_end'] + 110]!r}…")
        if r.segs is None:
            print(f"REPLY  {' '.join(r.text.split())[:400]}\n")
            continue
        print("UNITS  " + " | ".join(f"{o.strip()} → {u.strip() or '∅'}" for o, u in r.units))
        print(f"  order 0 k={max(1, r.K // 2)}/{r.K}: {member(r, 0)[1]}\n  order 0 k={r.K}/{r.K}: {member(r, 0, r.K)[1]}\n"
              f"  order 1 k={max(1, r.K // 2)}/{r.K}: {member(r, 1)[1]}\n")


def cmd_mixtures(args: argparse.Namespace) -> None:
    ic, _, replies = load(args.paras)
    llm = sorted((r for r in replies if not r.human), key=lambda r: (r.event_id, r.source))
    pools: dict[str, list[Reply]] = {}
    if args.rescued:
        pools["tolerant match, no code spans"] = [r for r in llm if r.path == "tolerant" and not CODE.search(r.event["text"])]
    else:
        pools = {p: [r for r in llm if r.path == p] for p in PATHS}
    rng, i = random.Random(args.seed), 0
    for name, pool in pools.items():
        pool = [r for r in pool if r.K >= MIN_K]
        print(f"######## {name}: {len(pool)} families with K >= {MIN_K}")
        for r in rng.sample(pool, min(args.n, len(pool))):
            i += 1
            m, text = member(r, 0)
            g, e = r.completion, r.event
            print(f"{i:2d}. {r.event_id} {r.source.split('/')[-1]} k={m['k']}/{m['K']}\n"
                  f"    …{g[max(0, e['char_start'] - 70):e['char_start']]!r}\n    >> {text!r}\n"
                  f"    {g[e['char_end']:e['char_end'] + 50]!r}…")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["numbers", "replies", "mixtures"])
    ap.add_argument("--paras", type=Path, help="a paraphrases.jsonl other than the one in phase4's out_dir")
    ap.add_argument("--n", type=int, help="replies: sample size (20); mixtures: members per path (10)")
    ap.add_argument("--seed", type=int, help="default: 0 for replies, 1 for mixtures")
    ap.add_argument("--rescued", action="store_true", help="mixtures: only families from the tolerant match")
    args = ap.parse_args()
    defaults = {"numbers": (0, 0), "replies": (20, 0), "mixtures": (10, 1)}[args.command]
    args.n, args.seed = args.n or defaults[0], defaults[1] if args.seed is None else args.seed
    {"numbers": cmd_numbers, "replies": cmd_replies, "mixtures": cmd_mixtures}[args.command](args)


if __name__ == "__main__":
    main()
