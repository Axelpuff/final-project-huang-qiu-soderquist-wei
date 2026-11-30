"""Step 2: detect reproduction spans (maximal verbatim matches against D).

Query-frugal scan. Let ids be the output's Llama-2 tokens.
  1. At every `stride`-th token end e, one suffix query gives k_e = length of the
     longest match ending at e.
  2. e is a candidate iff k_e >= tau. Any match of >= tau + stride - 1 tokens
     contains an aligned e at least tau tokens after its start, so recall is
     complete for spans of at least  L_tok = tau + stride - 1  tokens.
  3. For a candidate, the left edge is e - k_e; one count query on the first
     L_tok tokens rejects short matches; survivors get their right edge by
     galloping + binary search (count > 0 is monotone under truncation).
Cost: ~len(ids)/stride suffix queries + ~10 count queries per real span.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from functools import lru_cache


@dataclass
class Span:
    tok_start: int
    tok_end: int          # exclusive
    char_start: int
    char_end: int         # exclusive
    text: str
    n_tokens: int
    n_chars: int
    count: int            # corpus frequency of the full span
    prompt_lcs: int = 0   # longest substring shared with the prompt (chars)

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=2)
def load_tokenizer(name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, use_fast=True)


def tokenize(text: str, tokenizer) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]


def _right_edge(ids: list[int], left: int, lo: int, corpus) -> int:
    """Largest r such that ids[left:r] occurs in D, given ids[left:lo] occurs."""
    n = len(ids)
    step, hi = 4, lo
    while hi < n:                       # gallop
        nxt = min(n, hi + step)
        if corpus.count(ids[left:nxt]) > 0:
            hi, step = nxt, step * 2
        else:
            bad = nxt
            break
    else:
        return n
    good = hi
    while bad - good > 1:               # binary search in (good, bad)
        mid = (good + bad) // 2
        if corpus.count(ids[left:mid]) > 0:
            good = mid
        else:
            bad = mid
    return good


def find_spans(text: str, corpus, tokenizer, *, stride: int = 6, tau: int = 8,
               max_ctx: int = 256) -> list[Span]:
    """All maximal matches of >= tau+stride-1 tokens (plus shorter ones that
    happen to align), as Span objects with character offsets into `text`."""
    ids, offsets = tokenize(text, tokenizer)
    n = len(ids)
    l_tok = tau + stride - 1
    if n < l_tok:
        return []
    found: dict[tuple[int, int], int] = {}
    covered_until: dict[int, int] = {}   # left edge -> right edge already resolved
    ends = list(range(stride, n + 1, stride))
    if ends[-1] != n:
        ends.append(n)
    for e in ends:
        ctx = ids[max(0, e - max_ctx):e]
        k = min(corpus.suffix_len(ctx), len(ctx))
        if k < tau:
            continue
        left = e - k
        if k == len(ctx) and left > 0:   # match may extend past the context window
            while left > 0 and corpus.count(ids[left - 1:e]) > 0:
                left -= 1
        if covered_until.get(left, -1) >= e:
            continue                      # same span seen from an earlier aligned end
        probe_end = max(e, min(n, left + l_tok))
        if probe_end > e and corpus.count(ids[left:probe_end]) == 0:
            continue                      # too short to reach L_tok
        right = _right_edge(ids, left, probe_end, corpus)
        covered_until[left] = right
        found[(left, right)] = 0
    # keep maximal spans only (drop any contained in another)
    keys = sorted(found, key=lambda s: (s[0], -s[1]))
    maximal, best_end = [], -1
    for a, b in keys:
        if b > best_end:
            maximal.append((a, b))
            best_end = b
    spans = []
    for a, b in maximal:
        cs, ce = offsets[a][0], offsets[b - 1][1]
        raw = text[cs:ce]
        lead = len(raw) - len(raw.lstrip())
        cs, s_text = cs + lead, raw.strip()
        spans.append(Span(a, b, cs, cs + len(s_text), s_text, b - a, len(s_text),
                          corpus.count(ids[a:b])))
    return spans


def longest_common_substring(a: str, b: str) -> int:
    if not a or not b:
        return 0
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match(
        0, len(a), 0, len(b)).size


def annotate_prompt_overlap(spans: list[Span], prompt: str) -> None:
    for s in spans:
        s.prompt_lcs = longest_common_substring(s.text, prompt)


def classify(span: dict, *, l_chars: int, f_max: int) -> str:
    """Step 3 filters. Returns 'event' or the reason the span is excluded.

    Following Aerni et al., a span is discounted by its overlap with the prompt:
    it survives only if >= l_chars remain after removing the copied part.
    """
    if span["n_chars"] < l_chars:
        return "short"
    if span["n_chars"] - span["prompt_lcs"] < l_chars:
        return "prompt_copy"
    if span["count"] > f_max:
        return "boilerplate"
    return "event"
