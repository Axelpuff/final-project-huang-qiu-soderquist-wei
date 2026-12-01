"""Exploratory paired effect of one phrase substitution on its unchanged suffix."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from contextlib import closing
from hashlib import sha256

import numpy as np

from phase1.common import JsonlAppender, read_jsonl, sid
from phase2.acts import gen_prompt
from phase2.probes import event_groups
from phase3.stats import bootstrap, to_json
from . import interp


def negative_windows(events, gens, negatives):
    """Index Phase 1 controls by positive event. Cache each specific negative window."""
    selected = {e["event_id"] for e in events}
    windows = {}
    for neg in negatives:
        eid = neg["event_id"]
        if eid not in selected:
            continue
        text = neg["text"]
        completion = gens[neg["gen_id"]]["completion"]
        start, end = neg["char_start"], neg["char_end"]
        if completion[start:end] != text:
            raise ValueError(f"negative offsets disagree with the completion for {eid}")
        if not text.strip():
            continue
        start += len(text) - len(text.lstrip())
        end -= len(text) - len(text.rstrip())
        windows[eid] = {**neg, "char_start": start, "char_end": end, "text": text.strip(),
                        "event_id": sid(eid, neg["gen_id"], start, end, text)}
    return windows


def choose_edit(window, reply, ic, source, relative_start=None):
    """Return (absolute start, original phrase, rewrite, fractional start).

    The effect of an edit is scored on the unchanged text after it, so a phrase that
    ends the window cannot be scored. Such a phrase is chosen only if no other
    editable phrase exists (the pair is then excluded as an empty suffix)."""
    segs = interp.segments(window["text"], reply, ic) if reply else None
    if not segs:
        return None
    edits = []
    offset = 0
    for old, new in segs:
        if old != new:
            edits.append((window["char_start"] + offset, old, new, offset / len(window["text"])))
        offset += len(old)
    n = len(window["text"])
    scorable = [edit for edit in edits if edit[0] - window["char_start"] + len(edit[1]) < n]
    if relative_start is not None:
        return min(scorable or edits, key=lambda edit: abs(edit[3] - relative_start))
    # Same permutation of editable phrases as family(...), order 0: its first phrase if text
    # follows it (the edited passage is then the family's k = 1 member, already cached),
    # otherwise the next phrase of the permutation that has text after it.
    rng = np.random.default_rng(int(sid(window["event_id"], source, 0), 16))
    ranked = [edits[i] for i in rng.permutation(len(edits))]
    return next((edit for edit in ranked if edit in scorable), ranked[0])


def aligned_suffix(original, edited, old_end, new_end, span_end):
    """Pair tokens wholly inside the common suffix by relative offsets, ID and occurrence."""
    def tokens(sig, start):
        for i, ((a, b), token) in enumerate(zip(sig["offsets"], sig["ids"])):
            if start <= a < b <= start + span_end - old_end:
                yield (int(a - start), int(b - start), int(token)), i

    available = defaultdict(deque)
    for key, i in tokens(original, old_end):
        available[key].append(i)
    pairs = [(available[key].popleft(), j) for key, j in tokens(edited, new_end) if available[key]]
    return np.asarray(pairs, dtype=int).reshape(-1, 2).T


def score_window(window, gen, edit, signals, passes, probe):
    start, old, new, relative = edit
    text = gen["completion"]
    end = start + len(old)
    if end == window["char_end"]:
        return None
    prompt, chat = gen_prompt(gen)
    before = signals(prompt, chat, text, passes)
    after = signals(prompt, chat, text[:start] + new + text[end:], passes)
    i, j = aligned_suffix(before, after, end, start + len(new), window["char_end"])
    if not len(i):
        return None
    drops = {"logprob": float(np.mean(before["logprob"][i] - after["logprob"][j]))}
    if probe is not None:
        layer_index, scale = probe
        delta = before["proj_mem_logreg"][layer_index, i] - after["proj_mem_logreg"][layer_index, j]
        drops["probe_logit"] = float(delta.mean() * scale)  # bias cancels, projection uses a unit direction
    return {"gen_id": window["gen_id"], "start": start, "old": old, "new": new,
            "relative_start": relative, "n_tokens": len(i), "drops": drops}


def summarize(events, rows, primary, layer, source, n_boot, seed):
    groups = dict(zip((e["event_id"] for e in events), event_groups(events)))
    usable = [r for r in rows if r["status"] == "ok"]
    clusters = [groups[r["event_id"]] for r in usable]
    result = {"source": source, "primary": primary, "probe_layer": layer,
              "n_events": len(events), "n_pairs": len(usable), "n_groups": len(set(clusters)),
              "exclusions": dict(Counter(r["status"] for r in rows if r["status"] != "ok")),
              "measures": {}}
    for measure in (usable[0]["positive"]["drops"] if usable else []):
        values = np.array([[r["positive"]["drops"][measure], r["negative"]["drops"][measure]] for r in usable])
        values = np.column_stack((values, values[:, 0] - values[:, 1]))
        stats = bootstrap(lambda ix: values[ix].mean(axis=0), clusters, n_boot, seed)
        result["measures"][measure] = {name: {k: stats[k][i] for k in ("est", "lo", "hi")}
                                       for i, name in enumerate(("positive", "negative", "paired_difference"))}
    return to_json(result)


def run_with_pairs(model, tok, events, gens, paras, windows, out, arm, axis, mem, dirs, cfg):
    """Score one pair per event while its ordinary interpolation passes are still cached."""
    ic = cfg["interp"]
    source = ic["models"][0]
    replies = {r["event_id"]: r["text"] for r in paras if r["source"] == source}
    negatives = {r["event_id"]: r["text"] for r in read_jsonl(out / "negative_paraphrases.jsonl")
                 if r["source"] == source}
    primary, layer, probe = None, None, None
    instrument = "pending"
    if mem is not None:
        primary = {"probe": "probe_logit", "logprob": "logprob"}[mem["m_t"]]
        instrument = primary
        if primary == "probe_logit":
            layer = mem["best_layer"]
            li = mem["layers"].index(layer)
            w = np.asarray(mem["logreg"]["w"][li])
            probe = li, float(np.linalg.norm(w))
            instrument = sid(primary, layer, sha256(w.tobytes()).hexdigest())

    path = out / f"first_edit_pairs_{arm}.jsonl"
    cached = {r["key"]: r for r in read_jsonl(path)}
    rows = []

    def signals(prompt, chat, text, passes):
        return interp.member_signals(model, tok, prompt, chat, text, axis["layers"], dirs, passes)

    with closing(JsonlAppender(path)) as writer:
        def after_event(e, passes):
            eid = e["event_id"]
            neg = windows.get(eid)
            positive = choose_edit(e, replies.get(eid), ic, source)
            row = {"event_id": eid}
            if neg is None:
                row["status"] = "missing_negative"
            elif positive is None:
                row["status"] = "missing_or_unusable_positive_paraphrase"
            elif primary is None:
                row["status"] = "missing_phase2_selection"
            else:
                control = choose_edit(neg, negatives.get(neg["event_id"]), ic, source, positive[3])
                if control is None:
                    row["status"] = "missing_or_unusable_negative_paraphrase"
                    rows.append(row)
                    return
                key = sid(eid, neg["event_id"], source, positive, control, cfg["models"][arm], instrument)
                if key in cached:
                    rows.append(cached[key])
                    return
                pos = score_window(e, gens[e["gen_id"]], positive, signals, passes, probe)
                status, neg_score = "empty_positive_suffix", None
                if pos is not None:
                    neg_score = score_window(neg, gens[neg["gen_id"]], control, signals, {}, probe)
                    status = "empty_negative_suffix" if neg_score is None else "ok"
                row.update(key=key, positive=pos, negative=neg_score, status=status)
                writer.write(row)
            rows.append(row)

        n = interp.run_interp(model, tok, events, gens, paras, axis["layers"], dirs, out / "interp.jsonl", ic,
                              after_event=after_event)
    return n, summarize(events, rows, primary, layer, source, cfg["curves"]["n_boot"], cfg["seed"])
