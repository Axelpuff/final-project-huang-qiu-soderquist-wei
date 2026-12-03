"""token_signals: one forward pass per Phase 1 generation, saved as
<out>/<gen_id>.npz (the arrays of acts.project), and the CPU-side readers every
later analysis uses instead of the model."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .acts import gen_prompt, project, span_mask


def save_npz(path: Path, **arrays) -> None:
    """Write then rename, so a kill mid-write never leaves a half file that globs as *.npz."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        np.savez(fh, **arrays)
    tmp.replace(path)


def run_token_signals(model, tok, gens: list[dict], layers: list[int], out: Path,
                      raw_template: str | None = None) -> int:
    """Resumable: a generation whose file exists is skipped.

    raw_template (used to score M_post's generations under M_base): the prompt is
    rendered with it and continued as raw text, and activations are not kept. The
    completion is tokenized as in the chat files, newline by newline, so that token t
    is the same token in both (Phase 3 joins them by index). M_base then reads "\n\n"
    as two tokens, which is not how it would write it: its log-probability at
    newlines is lower than under its own tokenization."""
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for g in tqdm(gens, desc=f"token_signals[{out.name}]"):
        f = out / f"{g['gen_id']}.npz"
        if f.exists() or not g["completion"]:
            continue
        prompt, chat = (raw_template.format(prompt=g["prompt"]), False) if raw_template else gen_prompt(g)
        sig = project(model, tok, prompt, g["completion"], layers, chat, split_newlines=True if raw_template else None)
        if raw_template:
            del sig["acts"]
        save_npz(f, **sig)
        n += 1
    return n


@lru_cache(maxsize=4)
def _load(path: Path) -> dict:
    return dict(np.load(path))


def load_signals(sig_dir: Path, gen_id: str) -> dict | None:
    f = Path(sig_dir) / f"{gen_id}.npz"
    return _load(f) if f.exists() else None


def window(sig_dir: Path, row: dict) -> dict | None:
    """Signals of the tokens overlapping row's [char_start, char_end) in generation
    row['gen_id'] (an event or a negative): acts (L, n, d) float32, logprob, entropy.
    None if that generation has no signals yet."""
    sig = load_signals(sig_dir, row["gen_id"])
    if sig is None:
        return None
    m = span_mask(sig["offsets"], row["char_start"], row["char_end"])
    return {"acts": sig["acts"][:, m].astype(np.float32), "logprob": sig["logprob"][m],
            "entropy": sig["entropy"][m], "ids": sig["ids"][m]}


def check_alignment(sig_dir: Path, events: list[dict], gens: dict[str, dict], tok, n: int = 5) -> int:
    """phase2/README.md, "Teacher forcing": the model tokens selected for an event must decode
    to text that contains the event's text. Returns the number of failures."""
    bad = seen = 0
    for e in events:
        w = window(sig_dir, e)
        if w is None:
            continue
        seen += 1
        text = tok.decode(w["ids"])
        ok = e["text"] in text and gens[e["gen_id"]]["completion"][e["char_start"]:e["char_end"]] == e["text"]
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {e['event_id']} {len(w['ids'])} tokens: {text[:70]!r}")
        if seen == n:
            break
    print(f"checked {seen} events, {bad} misaligned")
    return bad
