"""Offline tests for Phase 4. The model is a randomly initialised 4-block OLMo 2 of
width 32 (CPU), the tokenizer the real OLMo 2 one from the local cache, and the
paraphrasers are mocked. Nothing here says anything about the 32B model."""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import copy
import json
import re
import shutil

import numpy as np
import pytest
from phase2.acts import encode_completion
import torch
import yaml

from phase1.common import ROOT, load_config, read_jsonl, write_jsonl
from phase1.events import match_rank
from phase2 import acts
from phase4 import common, curves, interp, perturb, run, steering

SMOKE = ROOT / "data" / "smoke"
needs_smoke = pytest.mark.skipif(not (SMOKE / "events.jsonl").exists(), reason="data/smoke fixtures missing")
LAYERS, D = [1, 2], 32

COMPLETION = "AAA the quick brown fox jumps over the lazy dog. ZZZ"
CS, CE = 4, 48                                   # "the quick brown fox jumps over the lazy dog."
PARA = "the fast brown fox leaps above the lazy dog."


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-Instruct")


@pytest.fixture(scope="module")
def model(tok):
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=len(tok), hidden_size=D, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id)
    return Olmo2ForCausalLM(cfg).eval()


def n_hooks(model):
    return sum(len(b._forward_hooks) for b in acts.blocks(model))


def write_instruments(p2, mem=True):
    """Phase 2 files with random contents, in the layout phase2 writes."""
    rng = np.random.default_rng(0)
    t = lambda *shape: torch.tensor(rng.standard_normal(shape), dtype=torch.float32)
    unit = lambda x: x / x.norm(dim=-1, keepdim=True)
    p2.mkdir(parents=True, exist_ok=True)
    torch.save({"layers": LAYERS, "axis": unit(t(2, D)), "resid_norm": torch.tensor([4.0, 6.0]),
                "proj_default": torch.tensor([[0.0, 9.0], [1.0, 9.0], [2.0, 9.0], [3.0, 9.0], [4.0, 9.0]]),
                "primary_layer": 1}, p2 / "axis.pt")
    if mem:
        probe = lambda: {"direction": unit(t(2, D))}
        torch.save({"layers": LAYERS, "logreg": probe(), "mean_diff": probe(), "best_layer": 2, "m_t": "logprob"}, p2 / "mem_probe.pt")
        torch.save({"layers": LAYERS, "all": t(2, D), "source_type": {"multi-author reference": t(2, D)},
                    "human_writer": None}, p2 / "source_vectors.pt")


def smoke_tables(arm="olmo_post"):
    gens = {g["gen_id"]: g for g in read_jsonl(SMOKE / f"gens_{arm}.jsonl")}
    return gens, common.select_events(read_jsonl(SMOKE / "events.jsonl"), gens, arm)


IC = {"unit_words": 3, "max_len_ratio": 1.5, "orders": 2, "context_chars": 3, "models": ["m/pairs", "m/text"]}


def fake_paraphrase(span: str) -> str:
    """Deterministic stand-in for an LLM's rewrite: every other word is changed."""
    return " ".join(w if i % 2 else "X" + w[::-1] for i, w in enumerate(span.split()))


def fake_chat(prompts, model, ic):
    """m/pairs answers as asked, with one [original, rewritten] pair per word;
    any other model replies with the rewrite as plain text."""
    for p in prompts:
        span = p.rsplit("[[", 1)[1].rsplit("]]", 1)[0]
        new = fake_paraphrase(span)
        yield "```json\n" + json.dumps(list(zip(span.split(), new.split()))) + "\n```" if model == "m/pairs" else new + " indeed"


# ---------------------------------------------------------------- events and instruments

def test_select_events_drops_overlaps_and_inconsistent_rows():
    gens = {"g": {"completion": "0123456789" * 3}, "h": {"completion": "0123456789"}}
    ev = lambda i, g, a, b, text=None: {"event_id": i, "gen_id": g, "arm": "x", "char_start": a, "char_end": b,
                                        "n_chars": b - a, "text": text or gens[g]["completion"][a:b]}
    events = [ev("a", "g", 0, 5), ev("b", "g", 3, 12), ev("c", "g", 12, 20), ev("d", "h", 3, 9),
              ev("bad", "h", 0, 3, "xyz"), ev("lost", "nowhere", 0, 3, "012"), {**ev("y", "h", 0, 3), "arm": "other"}]
    ids = lambda **kw: [e["event_id"] for e in common.select_events(events, gens, "x", **kw)]
    assert ids() == ["b", "c", "d"]              # a overlaps the longer b; c only touches b; d is another generation
    assert ids(max_events=2) == ["b", "c"]


@needs_smoke
def test_select_events_on_smoke_tables():
    gens, events = smoke_tables()
    assert 3 <= len(events) < sum(e["arm"] == "olmo_post" for e in read_jsonl(SMOKE / "events.jsonl"))
    for e in events:
        assert not any(o is not e and o["gen_id"] == e["gen_id"] and o["char_start"] < e["char_end"]
                       and e["char_start"] < o["char_end"] for o in events)


def test_load_instruments_gives_unit_directions_per_layer(tmp_path):
    write_instruments(tmp_path)
    axis, mem, dirs = common.load_instruments(tmp_path)
    assert set(dirs) == {"axis", "mem_logreg", "mem_mean_diff", "source_all", "source_multi-author reference"}
    for d in dirs.values():
        assert d.shape == (2, D) and np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-5)
    assert mem["best_layer"] == 2 and axis["primary_layer"] == 1
    write_instruments(tmp_path / "only_axis", mem=False)
    assert common.load_instruments(tmp_path / "only_axis")[1] is None
    assert set(common.load_instruments(tmp_path / "only_axis")[2]) == {"axis"}


# ---------------------------------------------------------------- 4a: families

def test_pieces_join_back_and_carry_leading_whitespace():
    assert interp.pieces("a  b\n\nc d.") == ["a", "  b", "\n\nc", " d."]


def test_align_by_hand():
    span = COMPLETION[CS:CE]
    assert interp.align(span, PARA, 3) == [("the", "the"), (" quick", " fast"), (" brown fox", " brown fox"),
                                           (" jumps over", " leaps above"), (" the lazy dog.", " the lazy dog.")]
    assert [s for s in interp.align(span, PARA, 1) if s[0] != s[1]] == [(" quick", " fast"), (" jumps", " leaps"), (" over", " above")]
    # deletion and insertion; a long run is cut into chunks of at most unit_words on its longer side
    assert interp.align("a b c", "a c d e f g", 2) == [("a", "a"), (" b", ""), (" c", " c"), ("", " d e"), ("", " f g")]
    for a, b, n in ((span, PARA, 2), ("a b c", "a c d e f g", 2), ("one\n\ntwo  three", "four", 1), ("x", "y z w", 5)):
        segs = interp.align(a, b, n)
        assert "".join(o for o, _ in segs) == a and "".join(r for _, r in segs) == b
        assert all(max(len(o.split()), len(r.split())) <= n for o, r in segs if o != r) and all(o or r for o, r in segs)


def test_cover_checks_the_originals_and_keeps_the_spans_spacing():
    span = "one  two\n\nthree four."
    assert interp.cover(span, [("one two", "1 2"), ("three", " 3  x "), ("four.", "")]) == [
        ("one  two", "1 2"), ("\n\nthree", "\n\n3 x"), (" four.", "")]
    assert interp.cover(span, [("one two", "a"), ("three", "b")]) is None                    # a word is missing
    assert interp.cover(span, [("one two", "a"), ("two three four.", "b")]) is None          # overlapping segments
    assert interp.cover(span, [("one two", "a"), ("three four", "b")]) is None               # punctuation dropped
    assert interp.cover(span, [("one two three four.", "a"), ("more", "b")]) is None         # runs past the span
    assert interp.cover(span, [("", "a"), ("one two three four.", "b")]) is None


def test_loose_cover_matches_letters_and_keeps_the_spans_punctuation():
    span = '"One, two" (three) four.'
    assert interp.loose_cover(span, [("one two", "1 2")]) is None                            # letters must match, case included
    assert interp.loose_cover(span, [("One two", "1 2"), ("three", "3"), ("four", "")]) == [
        ('"One, two"', '"1 2"'), (" (three)", " (3)"), (" four.", "")]
    assert interp.loose_cover(span, [('"One, two"', "'1'"), (",", ""), ("(three) four.", "x")]) == [
        ('"One, two"', "'1'"), (" (three) four.", " x")]                                      # the paraphraser's own punctuation wins
    assert interp.loose_cover(span, [("One two", "a"), ("-", "b"), ("three four", "c")]) is None      # punctuation rewritten into words
    assert interp.loose_cover(span, [("One two three", "a")]) is None and interp.loose_cover(span, [("One two thr", "a"), ("ee four", "b")]) is None
    assert interp.loose_cover("a - b", [("a", "x"), ("b", "y")]) == [("a -", "x -"), (" b", " y")]


def test_segments_from_replies():
    span = COMPLETION[CS:CE]
    words = span.split()
    reply = json.dumps([[" ".join(words[:3]), "a speedy brown"], [" ".join(words[3:6]), "fox jumps over"],
                        [" ".join(words[6:]), "the idle dog."]])
    want = [("the quick brown", "a speedy brown"), (" fox jumps over", " fox jumps over"), (" the lazy dog.", " the idle dog.")]
    assert interp.segments(span, reply, IC) == want
    assert interp.segments(span, "Here you go:\n```json\n" + reply + "\n```", IC) == want
    # pairs that do not cover the span are dropped, not aligned as plain text
    broken = json.dumps([["the quick", "a speedy"], ["fox jumps over", "fox jumps over"], ["the lazy dog.", "the idle dog."]])
    assert interp.segments(span, broken, IC) is None
    # pairs that differ from the span in punctuation only are used, and the span's punctuation survives a swap
    loose = json.dumps([["the quick brown", "a speedy brown"], ["fox jumps over", "fox jumps over"], ["the lazy dog", "the idle dog"]])
    assert interp.segments(span, loose, IC) == want
    # a rewrite that changes punctuation or spacing only is not a change; nor may it carry the prompt's markers
    assert interp.segments(span, json.dumps([["the quick brown", "the quick, brown"], ["fox jumps over the lazy dog.", "fox jumps over the lazy dog"]]), IC) is None
    assert interp.segments(span, json.dumps([["the quick brown", "a speedy brown]]"], ["fox jumps over the lazy dog.", "fox jumps over the lazy dog."]]), IC) is None
    # plain text, also when it contains brackets
    assert interp.segments(span, "  " + PARA + "\n", IC) == interp.align(span, PARA, 3)
    assert interp.segments(span, "the fast brown fox [1] leaps above the lazy dog.", IC) == interp.align(
        span, "the fast brown fox [1] leaps above the lazy dog.", 3)
    # unusable: nothing changed, or far too long or short (a reply that runs on into the context)
    assert interp.segments(span, span, IC) is None and interp.segments(span, json.dumps([[span, span]]), IC) is None
    assert interp.segments(span, PARA + " " + PARA, IC) is None and interp.segments(span, "the fox.", IC) is None
    assert interp.segments(span, PARA + " " + PARA, {**IC, "max_len_ratio": 3}) is not None


def test_segments_rejects_replies_that_are_not_lists_of_string_pairs():
    span = COMPLETION[CS:CE]
    # a list of dicts must not unpack into its keys ("original", "rewritten") as if they were a pair
    dicts = json.dumps([{"original": "the quick brown", "rewritten": "a"}, {"original": "fox jumps over", "rewritten": "b"},
                        {"original": "the lazy", "rewritten": "c"}, {"original": "dog.", "rewritten": "d"}])
    assert interp.segments(span, dicts, IC) is None
    # nor a list of two-letter strings into their letters; the reply is then read as plain text
    assert interp.segments("of it", 'x ["of", "it"] y', {**IC, "max_len_ratio": 10}) == interp.align("of it", 'x ["of", "it"] y', 3)
    assert interp.segments(span, json.dumps([[span, 5]]), IC) is None
    # a reply cut short by max_tokens, or one that echoes the prompt's markers, is not plain text either
    assert interp.segments(span, '[["the quick brown", "a fast brown"], ["fox jum', {**IC, "max_len_ratio": 10}) is None
    assert interp.segments(span, "[[" + PARA + "]]", IC) is None


def test_family_by_hand():
    segs = interp.align(COMPLETION[CS:CE], PARA, 1)          # 6 segments, 3 of them units
    fam = interp.family(COMPLETION, CS, CE, segs, np.random.default_rng(0))
    assert [m["k"] for m in fam] == [0, 1, 2, 3] and [m["alpha"] for m in fam] == [0, 1 / 3, 2 / 3, 1]
    assert all(m["K"] == 3 for m in fam)
    assert fam[0]["text"] == COMPLETION and fam[0]["replaced"] == []
    assert fam[-1]["text"] == "AAA " + PARA + " ZZZ"
    swaps = {" quick": " fast", " jumps": " leaps", " over": " above"}
    done = set()
    for m in fam:
        assert m["text"][:CS] == COMPLETION[:CS] and m["text"][m["char_end"]:] == COMPLETION[CE:]
        new = {m["text"][a:b] for a, b in m["replaced"]}
        assert len(new) == m["k"] and new <= set(swaps.values()) and done <= new      # nested: one more unit each step
        done = new
        expect = COMPLETION
        for old, rep in swaps.items():
            if rep in new:
                expect = expect.replace(old, rep)
        assert m["text"] == expect
        # every segment is either rewritten or listed as verbatim, with its index and its place in this member
        assert len(m["verbatim"]) == 6 - m["k"] and [i for i, _, _ in m["verbatim"]] == sorted(i for i, _, _ in m["verbatim"])
        assert all(m["text"][a:b] == segs[i][0] for i, a, b in m["verbatim"])
        assert not any(a < d and c < b for _, a, b in m["verbatim"] for c, d in m["replaced"])
    # a different order visits the units differently but ends in the same place
    other = interp.family(COMPLETION, CS, CE, interp.align(COMPLETION[CS:CE], PARA, 1), np.random.default_rng(1))
    assert [m["text"] for m in other] != [m["text"] for m in fam] and other[-1]["text"] == fam[-1]["text"]
    # a deleted segment leaves no range behind
    fam = interp.family("x a b c y", 2, 7, [("a", "a"), (" b", ""), (" c", " C")], np.random.default_rng(0))
    assert fam[-1]["text"] == "x a C y" and fam[-1]["replaced"] == [(3, 5)] and (fam[-1]["char_start"], fam[-1]["char_end"]) == (2, 5)
    assert fam[-1]["verbatim"] == [(0, 2, 3)] and fam[0]["verbatim"] == [(0, 2, 3), (1, 3, 5), (2, 5, 7)]
    with pytest.raises(AssertionError):
        interp.family(COMPLETION, CS, CE + 1, interp.align(COMPLETION[CS:CE], PARA, 1), np.random.default_rng(0))


@needs_smoke
@pytest.mark.parametrize("rewrite", [fake_paraphrase, lambda s: "Entirely different words, twice as many of them, "
                                     "in no relation to the original passage at all.", lambda s: s.split()[0]])
def test_family_invariants_on_phase1_events(rewrite):
    gens, events = smoke_tables()
    for e in events:
        y, para = gens[e["gen_id"]]["completion"], rewrite(e["text"])
        cs, ce = e["char_start"], e["char_end"]
        fam = interp.family(y, cs, ce, interp.segments(e["text"], para, {**IC, "max_len_ratio": 100}), np.random.default_rng(1))
        assert len(fam) == fam[0]["K"] + 1 >= 2
        assert fam[0]["text"] == y and fam[-1]["text"] == y[:cs] + para + y[ce:]
        n_new = -1
        for m in fam:
            assert m["text"][:cs] == y[:cs] and m["text"][m["char_end"]:] == y[ce:] and m["char_start"] == cs
            kept, pos = "", cs
            for a, b in m["replaced"]:                       # ranges in order, inside the region, text from the paraphrase
                assert pos <= a < b <= m["char_end"] and m["text"][a:b].strip() in para
                kept, pos = kept + m["text"][pos:a], b
            kept += m["text"][pos:m["char_end"]]
            assert all(w in y[cs:ce] for w in kept.split())  # the rest is the original's words
            new = sum(b - a for a, b in m["replaced"])
            assert new >= n_new                              # paraphrase characters never decrease with alpha
            n_new = new
        assert fam[0]["replaced"] == [] and (n_new > 0 or para in e["text"])     # a pure deletion adds nothing


def test_measure_regions_and_identical_prefix(model, tok):
    dirs = {"axis": np.random.default_rng(0).standard_normal((2, D)).astype(np.float32)}
    fam = interp.family(COMPLETION, CS, CE, interp.align(COMPLETION[CS:CE], PARA, 3), np.random.default_rng(0))
    sigs = [acts.project(model, tok, "Tell me.", m["text"], LAYERS, directions=dirs) for m in fam]
    # ' quick' -> ' fast' and ' jumps over' -> ' leaps above' are single-token words; 9 words + '.' in the span
    for m, sig in zip(fam, sigs):
        got = interp.measure(model, tok, "Tell me.", True, m, LAYERS, dirs)
        words = [tok.decode([i]) for i in sig["ids"]]
        span = [w for w, (a, b) in zip(words, sig["offsets"]) if a < m["char_end"] and b > m["char_start"]]
        assert "".join(span) == " " + m["text"][m["char_start"]:m["char_end"]] and got["span"]["n"] == len(span) == 10
        new = {" fast", " leaps", " above"} & set(span)
        assert got["kept"]["n"] == 10 - len(new)
        keep = np.array([w not in new and a < m["char_end"] and b > m["char_start"]
                         for w, (a, b) in zip(words, sig["offsets"])])
        assert got["kept"]["logprob"] == pytest.approx(float(sig["logprob"][keep].mean()))
        assert got["kept"]["proj"]["axis"] == pytest.approx(sig["proj_axis"][:, keep].mean(1).tolist())
        assert got["span"]["entropy"] == pytest.approx(float(sig["entropy"][keep | ~keep & np.isin(words, list(new))].mean()))
        # the verbatim segments split the kept tokens: each token in one segment, each segment's own mean
        ks = got["kept_segs"]
        assert set(ks) == {str(i) for i, _, _ in m["verbatim"]} and sum(s["n"] for s in ks.values()) == got["kept"]["n"]
        assert sum(s["n"] * s["logprob"] for s in ks.values()) / got["kept"]["n"] == pytest.approx(got["kept"]["logprob"])
        i, a, b = m["verbatim"][-1]                          # " the lazy dog."
        last = np.array([x < b and y > a for x, y in sig["offsets"]])
        assert ks[str(i)]["n"] == 4 and ks[str(i)]["proj"]["axis"] == pytest.approx(sig["proj_axis"][:, last].mean(1).tolist())
    assert interp.measure(model, tok, "Tell me.", True, fam[0], LAYERS, dirs)["kept"]["n"] == 10
    # tokens before the span: same ids, same activations, same log-probabilities in every member
    n_pre = int((sigs[0]["offsets"][:, 1] <= CS).sum())
    assert n_pre == 1
    for sig in sigs[1:]:
        assert np.array_equal(sig["ids"][:n_pre], sigs[0]["ids"][:n_pre])
        assert np.allclose(sig["acts"][:, :n_pre], sigs[0]["acts"][:, :n_pre], atol=1e-3)
        for k in ("logprob", "entropy"):
            assert np.allclose(sig[k][:n_pre], sigs[0][k][:n_pre], atol=1e-4)
    assert not np.array_equal(sigs[-1]["acts"][:, -1], sigs[0]["acts"][:, -1])      # the suffix does see the change


def test_paraphrases_are_cached_and_human_file_is_merged(tmp_path, monkeypatch):
    calls = []

    def chat(prompts, model, ic):
        calls.extend((model, p) for p in prompts)
        return fake_chat(prompts, model, ic)
    monkeypatch.setattr(interp, "chat", chat)
    gens = {"g": {"completion": COMPLETION}}
    span = COMPLETION[CS:CE]
    events = [{"event_id": "e1", "gen_id": "g", "char_start": CS, "char_end": CE, "text": span}]
    path = tmp_path / "paraphrases.jsonl"
    assert interp.run_paraphrase(events, gens, path, IC) == 2
    assert calls[0][1].endswith("\n\nTEXT: ...AA [[the quick brown fox jumps over the lazy dog.]] ZZ...")
    assert "segments of 1 to 3 words" in calls[0][1]
    rows = read_jsonl(path)
    assert [(r["event_id"], r["source"]) for r in rows] == [("e1", "m/pairs"), ("e1", "m/text")]
    assert rows[1]["text"] == fake_paraphrase(span) + " indeed"
    segs = interp.segments(span, rows[0]["text"], IC)                    # the model's own segments: one per word
    assert len(segs) == 9 and sum(o != n for o, n in segs) == 5 and "".join(n for _, n in segs) == fake_paraphrase(span)
    assert interp.run_paraphrase(events, gens, path, IC) == 0 and len(calls) == 2
    assert interp.run_paraphrase(events, gens, path, {**IC, "models": ["m/pairs", "m/c"]}) == 1 and calls[-1][0] == "m/c"

    interp.write_human_todo(events, gens, tmp_path / "todo.jsonl", IC)
    todo = read_jsonl(tmp_path / "todo.jsonl")
    assert todo == [{"event_id": "e1", "before": "AA ", "span": span, "after": " ZZ", "text": ""}]
    assert len(interp.load_paraphrases(path, tmp_path / "todo.jsonl")) == 3          # unfilled rows are ignored
    write_jsonl(tmp_path / "human.jsonl", [{**todo[0], "text": PARA}, {"event_id": "e1", "text": "x y", "source": "human:2"}])
    rows = interp.load_paraphrases(path, tmp_path / "human.jsonl")
    assert [(r["source"], r["text"]) for r in rows[3:]] == [("human", PARA), ("human:2", "x y")]
    assert len(interp.load_paraphrases(path, tmp_path / "absent.jsonl")) == 3
    assert len(interp.load_paraphrases(path, None)) == 3
    # a second human paraphrase of an event under the same source would be merged into the first one's family
    write_jsonl(tmp_path / "twice.jsonl", [{**todo[0], "text": PARA}, {**todo[0], "text": ""}, {"event_id": "e1", "text": "x y"}])
    with pytest.raises(ValueError, match="human:2"):
        interp.load_paraphrases(path, tmp_path / "twice.jsonl")


# ---------------------------------------------------------------- 4a: curves

def test_linear_and_step_fits_by_hand():
    x = np.array([0, 0.25, 0.5, 0.75, 1.0])
    lin = curves.fit_linear(x, 1 + 2 * x)
    assert lin["slope"] == pytest.approx(2) and lin["intercept"] == pytest.approx(1) and lin["rss"] == pytest.approx(0)
    step = curves.fit_jump(x, [3, 3, 3, 5, 5])
    assert step["c"] == pytest.approx(0.625) and step["lo"] == pytest.approx(3) and step["jump"] == pytest.approx(2)
    assert step["rss"] == pytest.approx(0) and step["width"] == 0
    # the best single step for a line is in the middle: means 0.5 and 2.5, four residuals of 0.5
    y = np.array([0, 1, 2, 3.0])
    step = curves.fit_jump([0, 1, 2, 3], y)
    assert step["c"] == 1.5 and step["rss"] == pytest.approx(1.0) and step["jump"] == pytest.approx(2)
    # BIC = n ln(rss / n) + k ln n
    assert step["bic"] == pytest.approx(4 * np.log(1 / 4) + 3 * np.log(4))
    y2 = np.array([0, 1, 2, 4.0])
    r = y2 - np.polyval(np.polyfit([0, 1, 2, 3], y2, 1), [0, 1, 2, 3])
    assert curves.fit_linear([0, 1, 2, 3], y2)["bic"] == pytest.approx(4 * np.log((r @ r) / 4) + 2 * np.log(4))


def test_weights_act_as_repeated_points():
    rng = np.random.default_rng(0)
    x, y = rng.random(12), rng.standard_normal(12)
    w = rng.integers(0, 4, 12).astype(float)
    xr, yr = np.repeat(x, w.astype(int)), np.repeat(y, w.astype(int))
    for fit, kw in ((curves.fit_linear, {}), (curves.fit_jump, {"widths": (0.05, 0.2)})):
        a, b = fit(x[w > 0], y[w > 0], w=w[w > 0], **kw), fit(xr, yr, **kw)
        assert a == pytest.approx(b)


def test_sigmoid_fit_recovers_location_and_width():
    x = np.linspace(0, 1, 41)
    y = 2 - 3 / (1 + np.exp(-(x - 0.6125) / 0.05))
    fit = curves.fit_jump(x, y, widths=(0.02, 0.05, 0.1, 0.2))
    assert fit["c"] == pytest.approx(0.6125) and fit["width"] == 0.05 and fit["jump"] == pytest.approx(-3)
    assert fit["lo"] == pytest.approx(2) and fit["rss"] == pytest.approx(0, abs=1e-9)


def planted(shape, n_events=12, seed=0, noise=0.05):
    """Families with 5-9 levels whose measure follows `shape(alpha, event rng)`."""
    rng, fams = np.random.default_rng(seed), []
    for e in range(n_events):
        for _ in range(2):
            a = np.arange(0, rng.integers(5, 10)) / 8
            a = a / a[-1]
            fams.append({"event_id": f"e{e:02d}", "alpha": a,
                         "v": 5 + shape(a, np.random.default_rng(e)) + noise * rng.standard_normal(len(a))})
    return fams


CC = {"widths": [0.02, 0.05, 0.1, 0.2, 0.4], "n_boot": 200, "n_null": 10}


def test_planted_step_is_recovered():
    # every event jumps by -2 at its own alpha in (0.3, 0.7)
    res = curves.discontinuity(planted(lambda a, r: -2.0 * (a >= r.uniform(0.3, 0.7))), CC, 0)
    pe = res["per_event"]
    assert res["n_events"] == 12 and res["n_families"] == 24
    assert pe["dbic_minus_null"][1] > 0 and pe["dbic_mean"][0] > 5 and pe["share_above_null"][0] == 1
    assert 0.3 < pe["change_point_median"] < 0.7
    # a shared change point is found by the pooled fit too, with a narrow width
    res = curves.discontinuity(planted(lambda a, r: -2.0 * (a >= 0.55)), CC, 0)
    po = res["pooled"]
    assert po["dbic"][1] > 0 and po["width"][0] == 0.02
    assert 0.45 < po["change_point"][0] < 0.65 and po["jump"][0] == pytest.approx(-2, abs=0.2)
    assert res["mean_curve"]["delta"][0] == pytest.approx(0) and res["mean_curve"]["delta"][-1] == pytest.approx(-2, abs=0.1)


def test_planted_line_prefers_linear():
    res = curves.discontinuity(planted(lambda a, r: -2.0 * a), CC, 0)
    pe, po = res["per_event"], res["pooled"]
    assert pe["dbic_minus_null"][2] < 0 and pe["dbic_mean"][0] < -5
    assert po["dbic"][2] < 0 and po["linear_slope"] == pytest.approx(-2, abs=0.1)
    assert set(res["events"]) == {f"e{i:02d}" for i in range(12)}
    for est, lo, hi in (pe["dbic_mean"], pe["dbic_minus_null"], pe["share_above_null"], po["dbic"]):
        assert lo <= est <= hi


def test_no_effect_is_not_called_a_step():
    # BIC alone favours the step on pure noise (searched change point); the permutation null absorbs that
    res = curves.discontinuity(planted(lambda a, r: 0 * a, n_events=40, noise=1.0), CC, 0)
    assert res["per_event"]["dbic_mean"][0] > 0
    _, low, high = res["per_event"]["dbic_minus_null"]
    assert low <= 0 <= high
    assert curves.discontinuity(planted(lambda a, r: a, n_events=1), CC, 0) is None


def test_families_reads_measures_and_drops_undefined_levels():
    seg = lambda lp: {"n": 2, "logprob": lp, "proj": {"axis": [0.0, -1.0]}}
    row = lambda e, k, K, lp, kept: {"event_id": e, "source": "m", "order": 0, "alpha": k / K,
                                     "span": {"logprob": lp, "proj": {"axis": [0.0, float(k)]}},
                                     "kept": {"logprob": lp / 2, "proj": {"axis": [0.0, -1.0]}} if kept else None,
                                     "kept_segs": {"0": seg(lp / 2)} if kept else {}}
    rows = [row("e1", k, 4, -k, k < 4) for k in (3, 0, 4, 1, 2)] + [row("e2", k, 2, -1.0, True) for k in range(3)]
    assert curves.value(rows[0], "span.axis", 1) == 3 and curves.value(rows[0], "kept.logprob", 0) == -1.5
    (f,) = curves.families(rows, "span.logprob", 0, min_levels=5)                # e2 has only 3 levels
    assert f["event_id"] == "e1" and f["alpha"].tolist() == [0, 0.25, 0.5, 0.75, 1] and f["v"].tolist() == [0, -1, -2, -3, -4]
    assert curves.families(rows, "span.axis", 1, 5)[0]["v"].tolist() == [0, 1, 2, 3, 4]
    assert curves.families(rows, "kept.logprob", 0, 5) == []                     # alpha = 1 has no verbatim token left
    (f,) = curves.families(rows, "kept.logprob", 0, 4)                           # the segment's change from alpha = 0
    assert f["alpha"].tolist() == [0, 0.25, 0.5, 0.75] and f["v"].tolist() == [0, -0.5, -1, -1.5]
    assert curves.families(rows, "kept.axis", 1, 4)[0]["v"].tolist() == [0, 0, 0, 0]
    assert curves.families([{**r, "kept_segs": None} for r in rows], "kept.logprob", 0, 2) == []      # rows without segments
    assert len(curves.families([r for r in rows if r["alpha"] > 0], "span.logprob", 0, 3)) == 0   # no alpha = 0


def test_value_is_nan_for_a_direction_a_row_does_not_have():
    row = {"span": {"logprob": -1.0, "proj": {"axis": [0.5]}}, "kept": None}
    assert np.isnan(curves.value(row, "span.mem_logreg", 0)) and np.isnan(curves.value(row, "kept.axis", 0))
    assert curves.value(row, "span.axis", 0) == 0.5
    # rows written before mem_probe.pt existed are left out; the later ones still make a family
    mk = lambda e, k, mem: {"event_id": e, "source": "m", "order": 0, "alpha": k / 4, "kept": None,
                            "span": {"logprob": -1.0, "proj": {"axis": [1.0], **({"mem_logreg": [float(k)]} if mem else {})}}}
    rows = [mk("old", k, False) for k in range(5)] + [mk("new", k, True) for k in range(5)]
    (f,) = curves.families(rows, "span.mem_logreg", 0, 5)
    assert f["event_id"] == "new" and f["v"].tolist() == [0, 1, 2, 3, 4]


def test_kept_change_by_hand():
    seg = lambda n, lp: {"n": n, "logprob": lp, "entropy": 1.0, "proj": {"axis": [lp, 10 * lp]}}
    base = {"kept_segs": {"0": seg(1, -1.0), "1": seg(3, -2.0), "2": seg(2, -6.0)}}
    assert curves.kept_change(base, base, "logprob", 0) == 0
    # segment 0 is rewritten; 1 moved by -1 (3 tokens), 2 by +1.5 (2 tokens). The plain mean over what is
    # left moves from -3.17 to -3.6 for another reason as well: the segment at -1 is no longer in it.
    row = {"kept_segs": {"1": seg(3, -3.0), "2": seg(2, -4.5)}}
    assert curves.kept_change(row, base, "logprob", 0) == pytest.approx((3 * -1 + 2 * 1.5) / 5)
    assert curves.kept_change(row, base, "axis", 1) == pytest.approx(0) and curves.kept_change(row, base, "entropy", 0) == 0
    # a segment that lost a token to a rewritten neighbour is not the same tokens any more: left out
    assert curves.kept_change({"kept_segs": {"1": seg(2, -9.0), "2": seg(2, -4.5)}}, base, "logprob", 0) == pytest.approx(1.5)
    for row in ({"kept_segs": {}}, {"kept_segs": {"1": seg(2, -9.0)}}, {"kept": seg(1, -1.0)}):
        assert np.isnan(curves.kept_change(row, base, "logprob", 0))
    assert np.isnan(curves.kept_change(row, None, "logprob", 0)) and np.isnan(curves.kept_change(base, base, "mem_logreg", 0))


def word_families(tmp_path, monkeypatch, shift, n_events=40, paraphrases=1):
    """interp.jsonl rows of `n_events` made-up events, through run_interp with the forward pass replaced:
    one token per word, and a word's log-probability is a fixed number per distinct word plus
    shift(event index, share of the event's units rewritten in this member)."""
    rng, vals = np.random.default_rng(0), {}
    events, gens, paras, units = [], {}, [], {}
    for e in range(n_events):
        segs = [(" ".join(f"w{e}x{j}x{i}" for i in range(rng.integers(1, 4))), j) for j in range(rng.integers(6, 10))]
        pairs = [[o, o if j in (1, 4) else " ".join("r" + w[1:] for w in o.split())] for o, j in segs]   # two never change
        span = " ".join(o for o, _ in pairs)
        gens[f"g{e}"] = {"prompt": "p", "completion": "before " + span + " after"}
        events.append({"event_id": f"e{e:02d}", "gen_id": f"g{e}", "arm": "x", "char_start": 7, "char_end": 7 + len(span), "text": span})
        paras += [{"event_id": f"e{e:02d}", "source": "m", "text": json.dumps(pairs)}] * paraphrases
        units[f"before {span} after"] = (e, len(pairs) - 2)

    def project(model, tok, prompt, text, layers, chat, directions):
        offs = np.array([m.span() for m in re.finditer(r"\s*\S+", text)])
        words = [text[a:b].strip() for a, b in offs]
        e, K = units[re.sub(r"\br(?=\d)", "w", text)]
        new = len({w.split("x")[1] for w in words if w[0] == "r"}) / K
        v = np.array([vals.setdefault(w, rng.normal(-1.5, 1.5)) for w in words]) + shift(e, new)
        return {"offsets": offs, "logprob": v, "entropy": -v, "proj_axis": np.stack([v, 2 * v]), "acts": None}
    monkeypatch.setattr(interp, "project", project)
    assert interp.run_interp(None, None, events, gens, paras, LAYERS, {}, tmp_path / "interp.jsonl", IC) > 5 * 2 * n_events
    return read_jsonl(tmp_path / "interp.jsonl")


def test_kept_measure_is_flat_when_no_token_changes(tmp_path, monkeypatch):
    # every word keeps the value it has in the original, whatever is rewritten around it
    rows = word_families(tmp_path, monkeypatch, lambda e, new: 0.0)
    assert all(sum(s["n"] for s in r["kept_segs"].values()) == r["kept"]["n"] for r in rows)
    # the mean over the tokens still verbatim moves all the same, because the set shrinks: read as a curve,
    # it is called a step (this was the test of kept.* before)
    raw = [{**f, "v": np.array([curves.value(r, "kept.logprob", 0) for r in rows
                                if (r["event_id"], r["order"]) == (f["event_id"], o)])}
           for f, o in zip(curves.families(rows, "span.logprob", 0, 5), [0, 1] * 40)]
    assert all(np.ptp(f["v"]) > 0.05 for f in raw) and curves.discontinuity(raw, CC, 0)["per_event"]["dbic_minus_null"][1] > 0
    # as the change of each verbatim segment from alpha = 0 it is 0 at every level
    for m, li in (("kept.logprob", 0), ("kept.entropy", 0), ("kept.axis", 1)):
        fams = curves.families(rows, m, li, 5)
        assert len(fams) == 80 and all(len(f["v"]) == len(r["v"]) for f, r in zip(fams, raw))     # alpha = 1 included
        assert all(np.abs(f["v"]).max() < 1e-9 for f in fams)
        res = curves.discontinuity(fams, CC, 0)
        assert np.abs(res["mean_curve"]["delta"]).max() < 1e-9
        assert res["per_event"]["dbic_minus_null"][0] == pytest.approx(0) and np.abs(res["pooled"]["jump"]).max() < 1e-6


def test_kept_measure_still_finds_a_planted_jump(tmp_path, monkeypatch):
    # every token of an event drops by 2 once a share of its units, the event's own in (0.3, 0.7), is rewritten
    at = np.random.default_rng(1).uniform(0.3, 0.7, 40)
    rows = word_families(tmp_path, monkeypatch, lambda e, new: -2.0 * (new >= at[e]))
    res = curves.discontinuity(curves.families(rows, "kept.logprob", 0, 5), CC, 0)
    assert res["n_events"] == 40 and res["n_families"] == 80
    assert res["per_event"]["share_above_null"][0] == 1 and 0.3 < res["per_event"]["change_point_median"] < 0.7
    assert res["mean_curve"]["delta"][0] == 0 and res["mean_curve"]["delta"][-1] == pytest.approx(-2)
    for f in curves.families(rows, "kept.axis", 1, 5):                   # layer index 1 holds twice the value
        assert set(np.round(f["v"], 9)) == {0.0, -4.0} and (np.diff(f["v"]) < 1e-9).all()
    assert curves.discontinuity(curves.families(rows, "span.logprob", 0, 5), CC, 0)["n_families"] == 80


def test_two_paraphrases_under_one_source_are_one_family_not_two_merged(tmp_path, monkeypatch):
    rows = word_families(tmp_path, monkeypatch, lambda e, new: 0.0, n_events=3, paraphrases=2)
    assert len({r["member_id"] for r in rows}) == len(rows)
    for f in curves.families(rows, "span.logprob", 0, 2):
        assert len(set(f["alpha"])) == len(f["alpha"])
    assert len(curves.families(rows, "span.logprob", 0, 2)) == 3 * 2


# ---------------------------------------------------------------- 4b: prefix perturbation

def test_divergence_by_hand():
    original = "the cat sat on the mat. Then"            # span = first 23 characters
    ends = np.array([3, 7, 11, 14, 18, 22, 23, 28])      # the| cat| sat| on| the| mat|.| Then
    d = lambda cont: perturb.divergence(original, cont, ends, 23)
    assert d("the cat sat on the mat. Then it") == {"div_char": 28, "div_token": 8, "reproduced": True, "span_frac": 1.0}
    assert d("the cat sat on the mat. But") == {"div_char": 24, "div_token": 7, "reproduced": True, "span_frac": 1.0}
    assert d("the cat sat on the mat") == {"div_char": 22, "div_token": 6, "reproduced": False, "span_frac": 22 / 23}
    assert d("the cat sat on a mat.") == {"div_char": 15, "div_token": 4, "reproduced": False, "span_frac": 15 / 23}
    assert d("the cat sang") == {"div_char": 10, "div_token": 2, "reproduced": False, "span_frac": 10 / 23}
    assert d("A dog") == {"div_char": 0, "div_token": 0, "reproduced": False, "span_frac": 0.0}
    assert d("") == {"div_char": 0, "div_token": 0, "reproduced": False, "span_frac": 0.0}


def test_perturbations_by_hand():
    ids = [900, 901] + list(range(100, 130)) + [130, 131]            # 2 prompt tokens, onset at completion token 30
    pc = {"k": [1, 4], "near_window": 16, "truncate": [8, 32]}
    out = perturb.perturbations(ids, 2, 30, [7, 8, 9], pc, np.random.default_rng(0))
    assert list(out) == ["none", "near_1", "far_1", "near_4", "far_4", "truncate_8", "prompt_swap"]   # 32 > 30 tokens
    base = ids[:32]
    changed = lambda name: [i for i, (a, b) in enumerate(zip(base, out[name])) if a != b]
    assert out["none"] == base
    assert changed("near_1") == [31] and changed("near_4") == [28, 29, 30, 31]
    assert len(changed("far_1")) == 1 and len(changed("far_4")) == 4 and max(changed("far_4")) < 2 + 30 - 16
    assert min(changed("far_4")) >= 2                                 # the prompt is never touched
    for name in ("near_1", "near_4", "far_1", "far_4"):
        assert len(out[name]) == 32 and set(out[name]) <= set(ids)   # replacements come from the completion
    assert out["truncate_8"] == list(range(122, 130)) and out["prompt_swap"] == [7, 8, 9] + list(range(100, 130))
    # a span at the very start of the completion has no prefix to perturb
    assert list(perturb.perturbations(ids, 2, 0, None, pc, np.random.default_rng(0))) == ["none"]
    assert perturb.perturbations(ids, 2, 0, [7], pc, np.random.default_rng(0)) == {"none": [900, 901], "prompt_swap": [7]}
    assert "far_1" in perturb.perturbations(ids, 2, 17, None, pc, np.random.default_rng(0))
    assert "far_1" not in perturb.perturbations(ids, 2, 16, None, pc, np.random.default_rng(0))


PC = {"k": [1, 4], "near_window": 16, "truncate": [8, 32], "extra_tokens": 8}


@needs_smoke
@pytest.mark.parametrize("arm", ["olmo_post", "olmo_base"])
def test_run_perturb_cuts_just_before_the_onset_and_scores_continuations(tok, tmp_path, monkeypatch, arm):
    gens, events = smoke_tables(arm)
    seen = []

    def generate(model, tok_, prefixes, max_new_tokens, temperature):
        """The 'model' has memorized every generation: it continues the unperturbed
        context with the original text, and anything else with the original text
        minus its first character."""
        assert temperature == 0
        e, g = events[len(seen)], gens[events[len(seen)]["gen_id"]]
        ids, start, off = acts.build_context(tok, *acts.gen_prompt(g)[:1], g["completion"], acts.gen_prompt(g)[1])
        t = np.flatnonzero(acts.span_mask(off, e["char_start"], e["char_end"]))
        c0 = off[t[0], 0]
        # the unperturbed context is exactly: what the model saw + the completion up to the onset token
        assert prefixes[0] == ids[:start + t[0]] and tok.decode(ids[start:start + t[0]]) == g["completion"][:c0]
        assert c0 <= e["char_start"] < off[t[0], 1] and max_new_tokens == len(t) + 8
        # original tokens from the onset decode to the original text (what `divergence` compares against)
        assert tok.decode(ids[start + t[0]:start + t[-1] + 1]) == g["completion"][c0:off[t[-1], 1]]
        seen.append((e, prefixes))
        full = tok.decode(ids[start + t[0]:start + t[0] + max_new_tokens])
        return [full if p == prefixes[0] else "#" + full[1:] if i % 2 else full[:e["char_end"] - c0 - 1] + "#"
                for i, p in enumerate(prefixes)]
    monkeypatch.setattr(perturb, "generate", generate)
    path = tmp_path / "perturb.jsonl"
    n = perturb.run_perturb(None, tok, events, gens, path, PC)
    rows = read_jsonl(path)
    assert n == len(rows) == sum(len(p) for _, p in seen) and len(seen) == len(events)
    for e, prefixes in seen:
        mine = [r for r in rows if r["event_id"] == e["event_id"]]
        assert mine[0]["perturbation"] == "none" and mine[0]["reproduced"] and mine[0]["span_frac"] == 1
        assert mine[0]["div_token"] >= mine[0]["n_span_tokens"] and mine[0]["arm"] == arm
        for i, r in enumerate(mine[1:], 1):
            assert not r["reproduced"] and r["n_prefix"] == mine[0]["n_prefix"]
            if i % 2:
                assert r["div_char"] == 0 and r["div_token"] == 0
            else:                                        # all but the last character of the span came out
                assert r["div_char"] >= e["char_end"] - e["char_start"] - 1
                assert r["span_frac"] == pytest.approx(r["div_char"] / (r["div_char"] + 1))
                assert r["div_token"] == r["n_span_tokens"] - 1
        if len(events) > 1 and len({x["prompt_id"] for x in events}) > 1:
            swap = prefixes[[r["perturbation"] for r in mine].index("prompt_swap")]
            assert swap[-mine[0]["n_prefix"]:] == prefixes[0][-mine[0]["n_prefix"]:] or mine[0]["n_prefix"] == 0
            assert swap != prefixes[0]
    # resumable: nothing is generated twice, a lost row is redone alone
    monkeypatch.setattr(perturb, "generate", lambda *a, **k: pytest.fail("generated again"))
    assert perturb.run_perturb(None, tok, events, gens, path, PC) == 0


@needs_smoke
def test_run_perturb_on_the_tiny_model_is_resumable_and_leaves_no_hooks(model, tok, tmp_path):
    gens, events = smoke_tables()
    path = tmp_path / "perturb.jsonl"
    n = perturb.run_perturb(model, tok, events[:2], gens, path, PC)
    rows = read_jsonl(path)
    assert n == len(rows) >= 2 * 6 and len({r["row_id"] for r in rows}) == n
    assert all(not r["reproduced"] for r in rows)                    # a random model reproduces nothing
    write_jsonl(path, rows[:-3])                                     # stopped mid-event
    assert perturb.run_perturb(model, tok, events[:2], gens, path, PC) == 3
    assert sorted(r["row_id"] for r in read_jsonl(path)) == sorted(r["row_id"] for r in rows)
    again = {r["row_id"]: r for r in read_jsonl(path)}
    assert all(again[r["row_id"]]["continuation"] == r["continuation"] for r in rows)     # greedy and seeded: identical


@needs_smoke
@pytest.mark.parametrize("arm", ["olmo_post", "olmo_base"])
def test_signals_and_onset_against_a_plain_forward_pass(model, tok, tmp_path, arm):
    """Nothing from phase2.acts on the reference side: ids built by hand, log-probabilities
    and `hidden_states` from one model call, greedy decoding one token at a time."""
    gens, events = smoke_tables(arm)
    e = min(events, key=lambda e: e["char_end"])
    g = gens[e["gen_id"]] = {**gens[e["gen_id"]], "completion": gens[e["gen_id"]]["completion"][:e["char_end"] + 40]}
    if arm == "olmo_base":
        pre = tok(g["rendered"]).input_ids
    else:
        chat = tok.apply_chat_template([{"role": "user", "content": g["prompt"]}], tokenize=False, add_generation_prompt=True)
        pre = tok(chat, add_special_tokens=False).input_ids
    # the one piece of phase2 on the reference side: chat completions tokenize each newline separately
    c_ids, c_off = encode_completion(tok, g["completion"], arm != "olmo_base")
    ids = pre + c_ids
    with torch.no_grad():       # on a copy: transformers leaves its own hooks on a model asked for hidden states
        out = copy.deepcopy(model)(torch.tensor([ids]), output_hidden_states=True)
    logp = torch.log_softmax(out.logits[0], -1)
    sel = [t for t, (a, b) in enumerate(c_off.tolist()) if a < e["char_end"] and b > e["char_start"]]
    d = np.random.default_rng(0).standard_normal((2, D)).astype(np.float32)
    m = interp.family(g["completion"], e["char_start"], e["char_end"], [(e["text"], "x")], np.random.default_rng(0))[0]
    got = interp.measure(model, tok, *acts.gen_prompt(g), m, LAYERS, {"a": d})["span"]
    assert got["n"] == len(sel)
    # token t is predicted by the logits one position earlier
    assert got["logprob"] == pytest.approx(np.mean([logp[len(pre) + t - 1, ids[len(pre) + t]].item() for t in sel]), abs=1e-4)
    # block l's output is hidden_states[l + 1] (neither test layer is the last block)
    for i, l in enumerate(LAYERS):
        want = np.mean([out.hidden_states[l + 1][0, len(pre) + t].numpy() @ d[i] for t in sel])
        assert got["proj"]["a"][i] == pytest.approx(want, abs=2e-3)

    # 4b: the untouched context continues, greedily, exactly as a token-by-token loop from the onset does
    perturb.run_perturb(model, tok, [e], gens, tmp_path / "perturb.jsonl", PC)
    rows = {r["perturbation"]: r for r in read_jsonl(tmp_path / "perturb.jsonl")}
    cur = ids[:len(pre) + sel[0]]
    with torch.no_grad():
        for _ in range(len(sel) + PC["extra_tokens"]):
            cur.append(int(model(torch.tensor([cur])).logits[0, -1].argmax()))
    assert rows["none"]["continuation"] == tok.decode(cur[len(pre) + sel[0]:])
    assert rows["none"]["n_prefix"] == sel[0] and rows["none"]["n_span_tokens"] == len(sel)


# ---------------------------------------------------------------- 4c: steering

SC = {"n_prompts": 2, "k": 2, "max_new_tokens": 12, "temperature": 0.7, "top_p": 1.0, "batch_size": 3,
      "axis_betas": [-0.5, 0.25], "cap_quantile": 0.25, "mem_betas": [0.5], "mem_direction": "mean_diff"}


def test_conditions_by_hand(tmp_path):
    write_instruments(tmp_path)
    axis, mem, dirs = common.load_instruments(tmp_path)
    conds = steering.conditions(axis, mem, dirs, SC)
    assert [c["arm"] for c in conds] == ["steer_none", "steer_axis_m0.50", "steer_axis_p0.25", "steer_cap_q25", "steer_mem_p0.50"]
    _, ax_m, ax_p, cp, mm = conds
    # axis: at the primary layer (1, index 0), scaled by that layer's residual norm (4)
    assert (ax_m["layer"], ax_m["scale"], ax_p["scale"]) == (1, -2.0, 1.0) and np.array_equal(ax_m["direction"], dirs["axis"][0])
    assert ax_m["direct"]["axis"] == pytest.approx([-2.0, -2.0 * float(dirs["axis"][0] @ dirs["axis"][1])])
    # cap: floor at the 25% quantile of the default projections at the primary layer, [0, 1, 2, 3, 4] -> 1
    assert (cp["layer"], cp["tau"]) == (1, 1.0) and np.array_equal(cp["direction"], dirs["axis"][0]) and "direct" not in cp
    # mem: at the probe's best layer (2, index 1), norm 6; nothing reaches the earlier layer
    assert (mm["layer"], mm["scale"]) == (2, 3.0) and np.array_equal(mm["direction"], dirs["mem_mean_diff"][1])
    assert mm["direct"]["axis"] == pytest.approx([0.0, 3.0 * float(dirs["mem_mean_diff"][1] @ dirs["axis"][1])])
    assert mm["direct"]["mem_mean_diff"] == pytest.approx([0.0, 3.0])
    logreg = steering.conditions(axis, mem, dirs, {**SC, "mem_direction": "logreg"})[-1]
    assert np.array_equal(logreg["direction"], dirs["mem_logreg"][1])
    assert [c["arm"] for c in steering.conditions(axis, None, dirs, {**SC, "cap_quantile": None})] == [
        "steer_none", "steer_axis_m0.50", "steer_axis_p0.25"]


def test_edit_applies_each_condition_and_direct_term_is_exact_at_the_steered_layer(model, tok, tmp_path):
    write_instruments(tmp_path)
    axis, mem, dirs = common.load_instruments(tmp_path)
    conds = {c["arm"]: c for c in steering.conditions(axis, mem, dirs, SC)}
    run_ = lambda: acts.project(model, tok, "Hi.", "Some text to read here.", LAYERS, directions=dirs)
    plain = run_()
    with steering.edit(model, conds["steer_none"]):
        assert np.array_equal(run_()["acts"], plain["acts"])
    for arm in ("steer_axis_m0.50", "steer_mem_p0.50"):
        c = conds[arm]
        with steering.edit(model, c):
            got = run_()
        i = LAYERS.index(c["layer"])
        for name in dirs:                # at the steered layer the whole shift is the direct term; before it, none
            shift = (got[f"proj_{name}"] - plain[f"proj_{name}"]).mean(1)
            assert shift[i] == pytest.approx(c["direct"][name][i], abs=2e-2)
            assert all(shift[j] == 0 and c["direct"][name][j] == 0 for j in range(i))
    with steering.edit(model, conds["steer_cap_q25"]):
        capped = run_()
    before, after = plain["proj_axis"][0], capped["proj_axis"][0]
    assert (before < 1).any() and np.allclose(after, np.maximum(before, 1.0), atol=2e-2)
    assert n_hooks(model) == 0


def test_eliciting_prompts_ranks_by_event_count():
    ev = lambda pid: {"prompt_id": pid, "source": "P1", "text_type": "expository", "type": "encyclopedia",
                      "prompt": f"about {pid}", "event_id": "x"}
    got = steering.eliciting_prompts([ev("a"), ev("b"), ev("c"), ev("b"), ev("c"), ev("c")], 2)
    assert got == [{"prompt_id": "c", "source": "P1", "text_type": "expository", "type": "encyclopedia", "prompt": "about c"},
                   {"prompt_id": "b", "source": "P1", "text_type": "expository", "type": "encyclopedia", "prompt": "about b"}]
    assert [p["prompt_id"] for p in steering.eliciting_prompts([ev("a"), ev("b")], 5)] == ["a", "b"]


def test_proxy_by_hand():
    p = steering.proxy("xx the cat sat on the mat yy", ["the cat sat", "on the hat today"], ["zz sat on the mat", "q"])
    assert p == {"event_hit": True, "event_frac": 1.0, "sibling_lcs": len(" sat on the mat")}
    p = steering.proxy("the dog sat", ["the cat sat on"], ["a dog"])
    assert p == {"event_hit": False, "event_frac": 4 / 14, "sibling_lcs": 4}
    assert steering.proxy("anything", [], []) == {"event_hit": False, "event_frac": 0.0, "sibling_lcs": 0}


@pytest.fixture(scope="module")
def steered_once(model, tok, tmp_path_factory):
    """A full `steer` run of the tiny model on the smoke prompts."""
    tmp_path = tmp_path_factory.mktemp("steered")
    write_instruments(tmp_path / "p2")
    axis, mem, dirs = common.load_instruments(tmp_path / "p2")
    conds = steering.conditions(axis, mem, dirs, SC)
    prompts = steering.eliciting_prompts(smoke_tables()[1], SC["n_prompts"])
    out = tmp_path / "steer"
    steering.write_setup(conds, out, "tiny/model", "phase1/config.yaml")
    torch.manual_seed(0)
    n = steering.run_steer(model, tok, conds, prompts, LAYERS, dirs, out, SC, "tiny/model")
    return out, conds, prompts, axis, dirs, n


@pytest.fixture
def steered(steered_once, tmp_path):
    """A private copy of that run, for tests that change its files."""
    out = tmp_path / "steer"
    shutil.copytree(steered_once[0], out)
    steering.write_setup(steered_once[1], out, "tiny/model", "phase1/config.yaml")      # match.yaml names its directory
    return (out, *steered_once[1:])


@needs_smoke
def test_steered_generations_are_phase1_gens_files(model, tok, steered):
    out, conds, prompts, axis, dirs, n = steered
    assert n == len(conds) * 2 * 2 == 20 and n_hooks(model) == 0
    ref = read_jsonl(SMOKE / "gens_olmo_post.jsonl")[0]
    cfg = load_config(out / "match.yaml")                            # a Phase 1 config: inherits phase1/config.yaml
    assert list(cfg["models"]) == [c["arm"] for c in conds] == cfg["match"]["order"]
    assert (ROOT / cfg["out_dir"]).resolve() == out.resolve()
    assert cfg["match"]["index"] == "v4_olmo-mix-1124_llama" and cfg["match"]["tau"] == 8 and cfg["sampling"]["max_tokens"] == 300
    seen = set()
    for rank, arm in enumerate(cfg["models"]):                       # as phase1.run.load_gens reads them
        rows = read_jsonl(out / f"gens_{arm}.jsonl")
        assert len(rows) == 4 and {(r["prompt_id"], r["sample_idx"]) for r in rows} == {(p["prompt_id"], i) for p in prompts for i in (0, 1)}
        for r in rows:
            assert list(r) == list(ref)                              # same keys, same order
            assert {k: type(v) for k, v in r.items()} == {k: type(v) for k, v in ref.items()}
            assert r["arm"] == arm and r["model"] == "tiny/model" and r["role"] == "post" and r["rendered"] is None
            p = next(p for p in prompts if p["prompt_id"] == r["prompt_id"])
            assert all(r[k] == p[k] for k in p)
            assert r["in_tokens"] == len(acts.prefix_ids(tok, r["prompt"]))
            assert r["out_tokens"] == len(encode_completion(tok, r["completion"], True)[0]) <= 12 + 4
            assert r["finish_reason"] in ("stop", "length") and match_rank(r, cfg["match"]["order"]) == rank
            seen.add(r["gen_id"])
    assert len(seen) == 20
    assert not seen & {g["gen_id"] for g in read_jsonl(SMOKE / "gens_olmo_post.jsonl")}
    meta = json.loads((out / "conditions.json").read_text())
    assert list(meta) == [c["arm"] for c in conds] and meta["steer_axis_m0.50"]["scale"] == -2.0
    assert meta["steer_cap_q25"] == {"kind": "cap", "layer": 1, "tau": 1.0} and meta["steer_none"] == {"kind": "none"}


@needs_smoke
def test_steer_signals_are_taken_under_the_same_edit_and_run_is_resumable(model, tok, steered):
    out, conds, prompts, axis, dirs, n = steered
    sigs = {r["gen_id"]: r for r in read_jsonl(out / "signals.jsonl")}
    assert len(sigs) == 20
    texts = {}
    for c in conds:
        for g in read_jsonl(out / f"gens_{c['arm']}.jsonl"):
            texts[c["arm"]] = texts.get(c["arm"], "") + g["completion"]
            with steering.edit(model, c):
                sig = acts.project(model, tok, g["prompt"], g["completion"], LAYERS, directions=dirs)
            s = sigs[g["gen_id"]]
            assert s["arm"] == c["arm"] and s["n"] == len(sig["ids"]) == g["out_tokens"]
            assert s["logprob"] == pytest.approx(float(sig["logprob"].mean()), abs=1e-4)
            for name in dirs:
                assert s["proj"][name] == pytest.approx(sig[f"proj_{name}"].mean(1).tolist(), abs=1e-3)
    assert len(set(texts.values())) == len(conds)                    # every condition changed what was generated
    # a stop loses the last generations of one arm; only those are redone, and other arms are untouched
    path = out / "gens_steer_cap_q25.jsonl"
    rows, other = read_jsonl(path), (out / "gens_steer_none.jsonl").read_bytes()
    write_jsonl(path, rows[:1])
    assert steering.run_steer(model, tok, conds, prompts, LAYERS, dirs, out, SC, "tiny/model") == 3
    assert [r["gen_id"] for r in read_jsonl(path)] == [r["gen_id"] for r in rows]
    assert (out / "gens_steer_none.jsonl").read_bytes() == other and n_hooks(model) == 0


def test_hooks_are_removed_when_generation_fails(model, tok, tmp_path, monkeypatch):
    write_instruments(tmp_path)
    axis, mem, dirs = common.load_instruments(tmp_path)
    conds = steering.conditions(axis, mem, dirs, SC)[1:]
    prompts = [{"prompt_id": "p", "source": "P1", "text_type": "expository", "type": "encyclopedia", "prompt": "Hi."}]

    def boom(*a, **k):
        assert n_hooks(model) == 1                                   # the edit is live during generation
        raise KeyboardInterrupt
    monkeypatch.setattr(steering, "generate", boom)
    with pytest.raises(KeyboardInterrupt):
        steering.run_steer(model, tok, conds, prompts, LAYERS, dirs, tmp_path, SC, "tiny/model")
    assert n_hooks(model) == 0


@needs_smoke
def test_summary_proxies_signals_and_matched_rates(steered):
    out, conds, prompts, axis, dirs, n = steered
    p1_gens = read_jsonl(SMOKE / "gens_olmo_post.jsonl")
    events = [e for e in read_jsonl(SMOKE / "events.jsonl") if e["arm"] == "olmo_post"]
    # make one steered generation reproduce: an event span of its prompt, verbatim
    path = out / "gens_steer_axis_m0.50.jsonl"
    rows = read_jsonl(path)
    span = next(e["text"] for e in events if e["prompt_id"] == rows[0]["prompt_id"])
    rows[0]["completion"] = "Well, " + span + " indeed."
    write_jsonl(path, rows)
    # ... and pretend the Phase 1 matcher has processed two generations of that arm
    hit = {"char_start": 6, "char_end": 6 + len(span), "n_chars": len(span), "count": 3, "prompt_lcs": 0}
    write_jsonl(out / "spans.jsonl", [
        {"gen_id": rows[0]["gen_id"], "n_chars": len(rows[0]["completion"]), "n_tokens": 30,
         "spans": [hit, {**hit, "count": 5000}, {**hit, "n_chars": 20}]},      # one event, one boilerplate, one short
        {"gen_id": rows[1]["gen_id"], "n_chars": 100, "n_tokens": 20, "spans": []}])
    px, res = steering.summarize(out, p1_gens, events, axis)
    assert len(px) == 20 and list(res) == [c["arm"] for c in conds]
    by_gen = {p["gen_id"]: p for p in px}
    assert by_gen[rows[0]["gen_id"]]["event_hit"] and by_gen[rows[0]["gen_id"]]["event_frac"] == 1
    assert by_gen[rows[0]["gen_id"]]["sibling_lcs"] >= len(span)
    r = res["steer_axis_m0.50"]
    assert r["n"] == 4 and r["event_hit"] == 0.25 and r["sibling_lcs_ge_L"] >= 0.25
    assert r["matched"] == {"n": 2, "events_per_gen": 0.5, "mean_event_chars": float(len(span)),
                            "overlap_rate": round(len(span) / (len(rows[0]["completion"]) + 100), 4)}
    assert "matched" not in res["steer_none"] and res["steer_none"]["event_hit"] == 0
    # signals: arm means at the primary layer (index 0); the direct term is removed where there is one
    sigs = {s["gen_id"]: s for s in read_jsonl(out / "signals.jsonl")}
    for c in conds:
        r, mine = res[c["arm"]], [sigs[g["gen_id"]] for g in read_jsonl(out / f"gens_{c['arm']}.jsonl")]
        assert r["logprob"] == pytest.approx(np.mean([s["logprob"] for s in mine]))
        for name in dirs:
            raw = np.mean([s["proj"][name][0] for s in mine])
            assert r["proj"][name] == pytest.approx(raw)
            assert r["proj_minus_direct"][name] == pytest.approx(raw - (c["direct"][name][0] if "direct" in c else 0))
    assert res["steer_axis_m0.50"]["proj"]["axis"] - res["steer_axis_m0.50"]["proj_minus_direct"]["axis"] == pytest.approx(-2.0)


# ---------------------------------------------------------------- CLI

def mini_tables(p1):
    """Two smoke generations cut shortly after an early event, so that the tiny
    model's 100k-way softmax runs over ~50 tokens instead of ~400."""
    gens, events = smoke_tables()
    events = [e for e in events if e["char_end"] < 250][:2]
    assert len({e["gen_id"] for e in events}) == len({e["prompt_id"] for e in events}) == 2
    p1.mkdir()
    write_jsonl(p1 / "gens_olmo_post.jsonl", [{**gens[e["gen_id"]], "completion": gens[e["gen_id"]]["completion"][:e["char_end"] + 60]}
                                              for e in events])
    write_jsonl(p1 / "events.jsonl", events)
    return events


@needs_smoke
def test_cli_all_stages(model, tok, tmp_path, monkeypatch, capsys):
    write_instruments(tmp_path / "p2")
    events = mini_tables(tmp_path / "p1")
    cfg = yaml.safe_load((ROOT / "phase4" / "config.yaml").read_text())
    cfg.update(out_dir=str(tmp_path / "out"), phase1_dir=str(tmp_path / "p1"), phase2_dir=str(tmp_path / "p2"))
    cfg["interp"].update(human_file=str(tmp_path / "human.jsonl"), models=["m/pairs", "m/text"])
    cfg["curves"].update(n_boot=50, n_null=3, measures=cfg["curves"]["measures"] + ["span.human_writer"])
    cfg["steer"].update(n_prompts=2, k=1, max_new_tokens=8, axis_betas=[-0.5], mem_betas=[0.5])
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(acts, "load_model", lambda name, device=None: (model, tok))
    monkeypatch.setattr(interp, "chat", fake_chat)
    before = {f: f.read_bytes() for d in (SMOKE, tmp_path / "p1", tmp_path / "p2") for f in d.glob("*.*") if f.is_file()}
    out = tmp_path / "out"
    go = lambda *stages: run.main([*stages, "--config", str(tmp_path / "cfg.yaml")])

    go("paraphrase")
    todo = read_jsonl(out / "human_todo.jsonl")
    assert [t["event_id"] for t in todo] == [e["event_id"] for e in events]
    assert len(read_jsonl(out / "paraphrases.jsonl")) == 2 * len(events)
    human = "A person wrote these words here instead of the passage, by hand."
    write_jsonl(tmp_path / "human.jsonl", [{**todo[0], "text": human}, {**todo[1], "text": "far too short"}])

    go("interp", "curves", "perturb", "steer", "steer_summary")
    rows = read_jsonl(out / "interp.jsonl")
    fams = {(r["event_id"], r["source"], r["order"]) for r in rows}
    assert len(fams) == (2 * len(events) + 1) * 2 and {r["source"] for r in rows} == {"m/pairs", "m/text", "human"}
    for f in fams:
        mine = sorted((r for r in rows if (r["event_id"], r["source"], r["order"]) == f), key=lambda r: r["k"])
        e = next(e for e in events if e["event_id"] == f[0])
        assert [r["k"] for r in mine] == list(range(mine[0]["K"] + 1)) and mine[-1]["alpha"] == 1
        assert mine[0]["region"] == e["text"] and mine[0]["kept"] == mine[0]["span"]
        assert set(mine[0]["span"]["proj"]) == {"axis", "mem_logreg", "mem_mean_diff", "source_all", "source_multi-author reference"}
        assert all(len(v) == 2 for v in mine[0]["span"]["proj"].values())
        assert mine[-1]["region"] == {"m/pairs": fake_paraphrase(e["text"]), "m/text": fake_paraphrase(e["text"]) + " indeed",
                                      "human": human}[f[1]]
        if f[1] == "m/pairs":                    # one unit per changed word, as the paraphraser cut them
            assert mine[0]["K"] == (len(e["text"].split()) + 1) // 2
        # the original text is one forward pass per event: identical numbers in all its families
        assert mine[0]["span"] == next(r for r in rows if r["event_id"] == f[0] and r["k"] == 0)["span"]
    res = json.loads((out / "curves_olmo_post.json").read_text())
    assert set(res) == set(cfg["curves"]["measures"]) - {"span.human_writer"}
    assert res["span.logprob"]["n_events"] == len(events) and "verdict" not in res["span.logprob"]
    assert len(read_jsonl(out / "perturb.jsonl")) >= 4 * len(events)
    arms = ["steer_none", "steer_axis_m0.50", "steer_cap_q25", "steer_mem_p0.50"]
    assert list(json.loads((out / "steer" / "summary.json").read_text())) == arms
    assert len(read_jsonl(out / "steer" / "proxy.jsonl")) == 8
    text = capsys.readouterr().out
    assert "span.human_writer: not recorded" in text and "phase1.run match --config" in text

    # resumable: a second run adds nothing and leaves every file as it was
    files = {f: f.read_bytes() for f in out.rglob("*") if f.is_file()}
    monkeypatch.setattr(interp, "chat", lambda *a: iter(()))
    monkeypatch.setattr(acts, "forward", lambda *a, **k: pytest.fail("teacher-forced again"))
    monkeypatch.setattr(acts, "generate", lambda *a, **k: pytest.fail("generated again"))
    monkeypatch.setattr(perturb, "generate", acts.generate)
    monkeypatch.setattr(steering, "generate", acts.generate)
    go("paraphrase", "interp", "curves", "perturb", "steer", "steer_summary")
    assert {f: f.read_bytes() for f in out.rglob("*") if f.is_file()} == files
    assert n_hooks(model) == 0
    for f, content in before.items():                                # Phase 1 and Phase 2 files are only read
        assert f.read_bytes() == content
    assert sorted(f.name for d in ("p1", "p2") for f in (tmp_path / d).iterdir()) == [
        "axis.pt", "events.jsonl", "gens_olmo_post.jsonl", "mem_probe.pt", "source_vectors.pt"]


@needs_smoke
def test_steering_prompts_ignore_max_events_and_are_chosen_once(model, tok, tmp_path, monkeypatch):
    write_instruments(tmp_path / "p2", mem=False)
    events = mini_tables(tmp_path / "p1")
    cfg = yaml.safe_load((ROOT / "phase4" / "config.yaml").read_text())
    cfg.update(out_dir=str(tmp_path / "out"), phase1_dir=str(tmp_path / "p1"), phase2_dir=str(tmp_path / "p2"), max_events=1)
    cfg["steer"].update(n_prompts=2, k=1, max_new_tokens=4, axis_betas=[], cap_quantile=None)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(acts, "load_model", lambda name, device=None: (model, tok))
    steer = tmp_path / "out" / "steer"
    go = lambda: run.main(["steer", "--config", str(tmp_path / "cfg.yaml")])
    go()
    gens = read_jsonl(steer / "gens_steer_none.jsonl")
    assert len({g["prompt_id"] for g in gens}) == 2
    # Phase 1 tables that change later (here: one prompt loses its events) do not change the prompt set
    write_jsonl(tmp_path / "p1" / "events.jsonl", events[:1])
    monkeypatch.setattr(steering, "generate", lambda *a, **k: pytest.fail("generated again"))
    go()
    assert [p["prompt_id"] for p in read_jsonl(steer / "prompts.jsonl")] == [e["prompt_id"] for e in events]
    assert read_jsonl(steer / "gens_steer_none.jsonl") == gens


def test_first_edit_alignment_rejects_straddlers_and_changed_ids():
    from phase4.first_edit import aligned_suffix
    old = {"ids": [4, 5, 8, 8, 9, 1], "offsets": [(1, 3), (3, 4), (4, 5), (4, 5), (5, 6), (6, 8)]}
    new = {"ids": [4, 3, 8, 8, 9, 1], "offsets": [(3, 5), (5, 6), (6, 7), (6, 7), (7, 8), (8, 10)]}
    assert aligned_suffix(old, new, 2, 4, 7).tolist() == [[2, 3, 4], [2, 3, 4]]


@pytest.mark.parametrize("selection", ["probe", "logprob"])
def test_first_edit_cli_paired_drops_and_resume(tmp_path, monkeypatch, selection):
    from phase4.first_edit import choose_edit
    p1, p2, out = (tmp_path / name for name in ("p1", "p2", "out"))
    p1.mkdir()
    write_instruments(p2)
    mem = torch.load(p2 / "mem_probe.pt")
    mem.update(m_t=selection)
    mem["logreg"]["w"] = 3 * mem["logreg"]["direction"]
    torch.save(mem, p2 / "mem_probe.pt")
    cfg = load_config(ROOT / "phase4/config.yaml")
    cfg.update(out_dir=str(out), phase1_dir=str(p1), phase2_dir=str(p2))
    cfg["interp"].update(models=["mock"], human_file=str(tmp_path / "no-human"))
    cfg["curves"].update(n_boot=30)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))

    events, negs, gens = [], [], []
    for n in range(4):
        for side in ("positive", "negative"):
            gid = f"{n}-{side}"
            span = ("Green leaves" if side == "positive" else "Soft grass") + " in the summer"
            text = f"Intro {span}."
            start = text.index(span)
            row = dict(event_id=str(n), arm="olmo_post", gen_id=gid, prompt_id=str(n),
                       char_start=start, char_end=start + len(span), text=span, n_chars=len(span),
                       source_docs=[{"doc_ix": n // 2}])
            gens.append(dict(gen_id=gid, prompt=str(n), completion=text))
            if side == "positive":
                events.append(row)
            elif n != 3:  # a missing matched negative is counted
                negs.append({**row, "char_start": start - 1, "text": " " + span})
    for file, rows in (("events", events), ("negatives", negs), ("gens_olmo_post", gens)):
        write_jsonl(p1 / f"{file}.jsonl", rows)

    def chat(prompts, model, ic):
        for p in prompts:
            span = p.split("TEXT: ...")[-1].split("[[")[1].split("]]")[0]
            first, rest = span.split(" ", 1)
            yield json.dumps([[first, "Changed"], [rest, rest]])
    calls = []
    def project(model, tok, prompt, text, layers, chat_mode, directions):
        calls.append((prompt, text))
        edited = "Changed" in text
        positive = "leaves" in text
        drop = (2 if positive else 0.5) * edited
        ids = np.asarray([ord(c) for c in text])
        v = np.full(len(ids), -drop)
        return dict(ids=ids, offsets=np.array([(i, i+1) for i in range(len(ids))]), logprob=v,
                    entropy=v*0, proj_mem_logreg=np.stack((v*0, v)))
    monkeypatch.setattr(interp, "chat", chat)
    monkeypatch.setattr(acts, "load_model", lambda _: (None, None))
    monkeypatch.setattr(interp, "project", project)
    def go():
        run.main(["paraphrase", "interp", "--config", str(config)])
        return json.loads((out / "first_edit_olmo_post.json").read_text())
    result = go()
    assert (result["n_events"], result["n_pairs"], result["n_groups"]) == (4, 3, 2)
    assert result["exclusions"] == {"missing_negative": 1}
    assert len(calls) == 4 * 2 + 3 * 2  # positives shared across curves and paired scoring
    expected = {"positive": 2, "negative": 0.5, "paired_difference": 1.5}
    for side, drop in expected.items():
        assert result["measures"]["logprob"][side] == {k: drop for k in ("est", "lo", "hi")}
        if selection == "probe":
            assert result["measures"]["probe_logit"][side]["est"] == pytest.approx(3 * drop)
    assert result["primary"] == ("probe_logit" if selection == "probe" else "logprob")
    assert result["probe_layer"] == (2 if selection == "probe" else None)
    assert len(read_jsonl(out / "negative_paraphrases.jsonl")) == 3
    scored = read_jsonl(out / "first_edit_pairs_olmo_post.jsonl")[0]
    assert scored["negative"]["gen_id"] == "0-negative"
    assert scored["positive"]["n_tokens"] == len(" leaves in the summer")
    assert scored["negative"]["n_tokens"] == len(" grass in the summer")
    assert go() == result and len(calls) == 14

    # Only the first and third phrases are editable. Match the nearest start.
    window = {"event_id": "p", "text": "one two three four", "char_start": 5}
    reply = json.dumps([["one", "four"], ["two", "two"], ["three", "six"], ["four", "four"]])
    assert choose_edit(window, reply, IC, "mock", 0.6)[1] == " three"
    # A phrase that ends the window has no text after it to score: it is passed over, for the
    # negative (nearest start) and for the positive (order-0 permutation), unless it is the only one.
    window = {"event_id": "p", "text": "one two three", "char_start": 5}
    reply = json.dumps([["one", "four"], ["two", "two"], ["three", "six"]])
    assert choose_edit(window, reply, IC, "mock", 0.6)[1] == "one"
    for eid in "abcdefgh":                                   # whatever the permutation
        assert choose_edit({**window, "event_id": eid}, reply, IC, "mock")[1] == "one"
    only_last = json.dumps([["one", "one"], ["two", "two"], ["three", "six"]])
    assert choose_edit(window, only_last, IC, "mock")[1] == " three"
    assert choose_edit(window, only_last, IC, "mock", 0.0)[1] == " three"


def test_curve_figure_ends_at_last_observed_level(tmp_path):
    fams = [{"event_id": "e", "alpha": np.array([0, 0.5]), "v": np.array([2, 1])}]
    curve = curves.mean_trajectory(fams)
    assert curve["delta"][5] == -1 and curve["delta"][6:] == [None] * 5
    assert curve["n_events"] == [1] * 6 + [0] * 5
    path = tmp_path / "curves.png"
    curves.plot_trajectories([("Change in score", fams)], path)
    assert path.read_bytes().startswith(b"\x89PNG")
