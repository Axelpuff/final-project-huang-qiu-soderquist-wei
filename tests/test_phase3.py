"""Offline tests for Phase 3 on synthetic data with planted effects. Token signals
are written in Phase 2's file format; the only model is a randomly initialised
4-block OLMo 2 of width 32 (CPU) for the doc_signals stage. Nothing here says
anything about the 32B model or about real events."""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import csv
import json

import numpy as np
import pytest
import torch
import yaml

from phase1.common import read_jsonl, write_jsonl
from phase2 import acts
from phase2.probes import group_folds
from phase3 import decode, docs, locked, run, stats

D, T, W, LAYERS = 32, 120, 30, [1, 2]
N_POST, N_BASE = 24, 6
A, B = "legal/boilerplate", "single-author prose"       # real Phase 1 source types: a slash and a space
PC = {"model": "m", "request": "What would a user ask to get this?\n\n{passage}"}      # docs.prompts; docs.chat is replaced


# ---------------------------------------------------------------- statistics

def test_bootstrap_interval_covers_the_planted_mean_and_resamples_clusters():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 1.0, size=400)
    b = stats.bootstrap(lambda ix: x[ix].mean(), np.arange(400), 1000, seed=0)
    assert b["lo"] < 0.5 < b["hi"] and b["est"] == pytest.approx(x.mean())
    assert b["hi"] - b["lo"] == pytest.approx(2 * 1.96 / 20, rel=0.2)          # 2 x 1.96 x sd / sqrt(n)
    assert b["p"] < 0.01
    # 40 clusters of 10 identical values: the honest interval is that of 40 values, not 400
    y = np.repeat(rng.normal(0.0, 1.0, size=40), 10)
    wide = stats.bootstrap(lambda ix: y[ix].mean(), np.repeat(np.arange(40), 10), 1000, seed=0)
    narrow = stats.bootstrap(lambda ix: y[ix].mean(), np.arange(400), 1000, seed=0)
    assert wide["hi"] - wide["lo"] == pytest.approx(2 * 1.96 * y.std() / np.sqrt(40), rel=0.25)
    assert wide["hi"] - wide["lo"] > 2.5 * (narrow["hi"] - narrow["lo"])
    assert wide["lo"] < 0 < wide["hi"] and wide["p"] > 0.05


def test_bootstrap_handles_arrays_and_missing_values():
    x = np.array([[1.0, np.nan], [3.0, np.nan], [2.0, np.nan]])
    b = stats.bootstrap(lambda ix: stats.nanmean(x[ix]), np.arange(3), 200, seed=0)
    assert b["est"][0] == 2.0 and 1.0 <= b["lo"][0] <= b["hi"][0] <= 3.0 and 0.01 < b["p"][0] < 0.2
    assert np.isnan(b["est"][1]) and np.isnan(b["lo"][1]) and np.isnan(b["p"][1])


def test_bootstrap_of_a_single_cluster_reports_no_interval_and_no_p():
    """One cluster resamples to itself every time: zero spread must not come out as p = 0."""
    x = np.array([1.0, 2.0, 3.0])
    b = stats.bootstrap(lambda ix: x[ix].mean(), ["g", "g", "g"], 50, seed=0)
    assert b["est"] == 2.0 and np.isnan(b["lo"]) and np.isnan(b["hi"]) and np.isnan(b["p"])
    assert np.isnan(stats.holm([b["p"], 0.01])[0]) and stats.holm([b["p"], 0.01])[1] == 0.01


def test_holm_by_hand():
    # sorted 0.01, 0.03, 0.04 -> x3, x2, x1 = 0.03, 0.06, 0.04 -> running maximum 0.03, 0.06, 0.06
    assert stats.holm([0.01, 0.04, 0.03, np.nan]).tolist()[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(stats.holm([0.01, 0.04, 0.03, np.nan])[3])
    assert stats.holm([0.6, 0.9]).tolist() == [1.0, 1.0]


def test_null_summary_and_json():
    null = np.arange(-49, 50) / 10.0                                              # 99 values, -4.9 .. 4.9
    s = stats.null_summary(-4.85, null)
    assert s["null_p"] == pytest.approx((1 + 2) / 100) and s["null_lo"] == pytest.approx(-4.655)
    assert stats.to_json({"a": np.array([1.0, np.nan]), 2: np.int64(3)}) == {"a": [1.0, None], "2": 3}


# ---------------------------------------------------------------- windows

def test_locked_by_hand():
    x = np.arange(10.0)
    every = np.ones(10, dtype=bool)
    assert locked.locked(x, 2, 3, every).tolist()[1:] == [0, 1, 2, 3, 4, 5]       # entry w + k is x[anchor + k]
    assert np.isnan(locked.locked(x, 2, 3, every)[0])                               # index -1: before the start
    out = locked.locked(x, 9, 2, every)
    assert out[:3].tolist() == [7, 8, 9] and np.isnan(out[3:]).all()                # past the end
    out = locked.locked(x, 10, 1, every)                                            # anchor = T: a span that ends the text
    assert out[0] == 9 and np.isnan(out[1:]).all()
    out = locked.locked(np.stack([x, -x]), 5, 1, x != 4)                            # leading axes, invalid positions
    assert np.isnan(out[:, 0]).all() and out[:, 1:].tolist() == [[5, 6], [-5, -6]]


def test_token_range_from_characters():
    off = np.array([(5 * t, 5 * t + 5) for t in range(10)])
    assert locked.token_range(off, {"char_start": 12, "char_end": 28}) == (2, 6)    # tokens 2..5: one character is enough
    assert locked.token_range(off, {"char_start": 10, "char_end": 15}) == (2, 3)
    assert locked.token_range(off, {"char_start": 0, "char_end": 50}) == (0, 10)


# ---------------------------------------------------------------- synthetic Phase 1 + Phase 2 output

def span_len(i):
    return 10 + i % 8


def onset(i):
    return 3 if i == 0 else 40 + i


def chars(t0, t1):
    """A character range that starts and ends inside its edge tokens (5 characters each)."""
    return {"char_start": 5 * t0 + 2, "char_end": 5 * t1 - 2}


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    """24 M_post events (prompts p0..p23) and 6 M_base events (p0..p5), each with its
    negative at the same tokens of a sibling generation. Planted, at both layers:
      feature 0 (the Assistant axis)  +2 on M_post span tokens, +1 on M_base span tokens
      feature 1 (the register probe)  noise only
      features 2..9                   +1 / -1 on span tokens of source type A / B
      logprob                         -1 on span tokens, -5 elsewhere
    Generation a1 also has a boilerplate span on the three tokens t0-6..t0-4 with
    feature 0 = 100, and a `short` span on t0-12..t0-11 with feature 0 = 7."""
    tmp = tmp_path_factory.mktemp("phase3")
    p1, p2 = tmp / "p1", tmp / "p2"
    (p2 / "token_signals").mkdir(parents=True)
    (p2 / "token_signals_base").mkdir()
    p1.mkdir()
    rng = np.random.default_rng(0)
    events, negs, labels, spans = [], [], [], []
    # hand labels: e0..e9 and e12, e13 are generic (y) if of type A, specific (n) if B; the other cells do not count
    (tmp / "labels").mkdir()
    sheet = lambda name, cells: (tmp / "labels" / name).write_text(
        "event_id,span,YOUR_generic_phrasing (y/n),YOUR_notes\n" + "".join(f'{e},"a, b",{v},\n' for e, v in cells), encoding="utf-8-sig")
    sheet("label_check_1.csv", [(f"e{i}", "yn"[i % 2]) for i in range(10)] + [("e10", ""), ("e11", "?")])
    sheet("generic_labels_2.csv", [("e12", "Y"), ("e13", " N "), ("e14", ""), ("be0", "y"), ("unknown", "n")])

    def gen(gid, t0, t1, step, typ_sign, post):
        a = rng.normal(0, 0.1, size=(2, T, D))
        lp = np.full(T, -5.0)
        row = {"gen_id": gid, "spans": []}
        if step:
            a[:, t0:t1, 0] += step
            a[:, t0:t1, 2:10] += typ_sign
            lp[t0:t1] = -1.0
            row["spans"].append({**chars(t0, t1), "status": "event"})
        if gid == "a1":
            a[:, t0 - 6:t0 - 3, 0] = 100.0
            a[:, t0 - 12:t0 - 10, 0] = 7.0
            row["spans"] += [{**chars(t0 - 6, t0 - 3), "status": "boilerplate"}, {**chars(t0 - 12, t0 - 10), "status": "short"}]
        spans.append(row)
        np.savez(p2 / "token_signals" / f"{gid}.npz", ids=np.arange(T), layers=LAYERS, acts=a.astype(np.float16),
                 offsets=np.array([(5 * t, 5 * t + 5) for t in range(T)]), logprob=lp, entropy=-lp)
        if post:
            np.savez(p2 / "token_signals_base" / f"{gid}.npz", ids=np.arange(T), logprob=np.full(T, -2.0))

    for arm, n, step, pre in (("olmo_post", N_POST, 2.0, ""), ("olmo_base", N_BASE, 1.0, "b")):
        for i in range(n):
            t0, t1 = onset(i), onset(i) + span_len(i)
            typ = A if (i % 2 == 0 or pre) else B
            gen(f"{pre}a{i}", t0, t1, step, 1.0 if typ == A else -1.0, not pre)
            gen(f"{pre}b{i}", t0, t1, 0, 0, not pre)
            eid = f"{pre}e{i}"
            events.append({"event_id": eid, "gen_id": f"{pre}a{i}", "arm": arm, "prompt_id": f"p{i}",
                           "type": "encyclopedia" if i < 12 else "topic_article", "n_chars": 5 * (t1 - t0) - 4,
                           **chars(t0, t1), "source_docs": [{"doc_ix": (1000 if pre else 0) + i}],
                           "count": 2 if typ == A else 40})                         # M_post: few copies = type A
            negs.append({"event_id": eid, "gen_id": f"{pre}b{i}", **chars(t0, t1)})
            labels.append({"event_id": eid, "source_type": typ})
    for name, rows in (("events", events), ("negatives", negs), ("labels", labels), ("spans", spans)):
        write_jsonl(p1 / f"{name}.jsonl", rows)
    eye = torch.eye(D)
    torch.save({"layers": LAYERS, "axis": eye[[0, 0]], "primary_layer": 2}, p2 / "axis.pt")
    rnd = torch.randn(2, 100, D, generator=torch.Generator().manual_seed(0))
    torch.save({"layers": LAYERS, "random": rnd / rnd.norm(dim=-1, keepdim=True),
                "register": {"logreg": {"direction": eye[[1, 1]]}}}, p2 / "controls.pt")
    cfg2 = {"out_dir": str(p2), "phase1_dir": str(p1), "models": {"olmo_post": "tiny"}, "layer_fracs": [0.25, 0.5],
            "probe": {"folds": 4, "C": 0.01}}
    (tmp / "p2.yaml").write_text(yaml.safe_dump(cfg2))
    cfg = {"out_dir": str(tmp / "out"), "phase2_config": str(tmp / "p2.yaml"), "seed": 0, "window": W, "min_count": 5,
           "mask_spans": ["event", "boilerplate", "prompt_copy"], "n_boot": 300, "min_type_events": 5,
           "min_group_events": 5, "label_dir": str(tmp / "labels"), "decode": {"n_perm": 20},
           "docs": {"prompts": PC, "skip_tokens": 2, "min_class_docs": 3}}
    (tmp / "p3.yaml").write_text(yaml.safe_dump(cfg))
    return tmp, p1, p2, cfg, cfg2


@pytest.fixture(scope="module")
def collected(fixture):
    _, p1, p2, cfg, cfg2 = fixture
    out = locked.collect(p1, p2, cfg, cfg2["probe"])
    return out, json.loads(out["meta"])


def col(out, name):
    return out["names"].tolist().index(name)


# ---------------------------------------------------------------- collect

def test_collect_shapes_and_groups(collected):
    out, meta = collected
    n, S = N_POST + N_BASE, len(out["names"])
    assert [m["event_id"] for m in meta] == [f"e{i}" for i in range(N_POST)] + [f"be{i}" for i in range(N_BASE)]
    assert set(out["names"]) == {f"{s}@{l}" for s in ("p", "register", "p_noreg", "mem_probe", "type_true") for l in LAYERS} \
        | {"logprob", "entropy", "logprob_base"}
    assert out["onset_E"].shape == out["offset_N"].shape == (n, S, 2 * W + 1)
    assert out["mean_E"].shape == (n, S) and out["rand_N"].shape == (n, 2, 100) and out["acts_E"].shape == (n, 2, D)
    # an M_base event shares its prompt with an M_post event, so they share a group; other prompts do not
    assert meta[0]["group"] == meta[N_POST]["group"] != meta[1]["group"] and len({m["group"] for m in meta}) == N_POST
    assert np.isnan(out["mean_E"][N_POST:, col(out, "mem_probe@2")]).all()          # no cross-fitted readout for M_base
    assert np.isnan(out["mean_E"][N_POST:, col(out, "logprob_base")]).all()
    # hand labels: y / n in any case and with spaces; blank, "?" and events without a row are unlabelled
    assert [m["generic"] for m in meta[:16]] == [True, False] * 5 + [None, None, True, False, None, None]
    assert meta[N_POST]["generic"] is True and meta[0]["count"] == 2 and meta[1]["count"] == 40


def test_planted_step_is_at_offset_zero_not_one_off(collected):
    out, _ = collected
    post = slice(1, N_POST)                                  # event 0 starts at token 3 and is checked separately
    for name in ("p@1", "p@2", "p_noreg@2"):
        s = col(out, name)
        on, off = out["onset_E"][post, s], out["offset_E"][post, s]
        assert np.abs(on[:, W] - 2).max() < 0.5 and np.abs(on[:, W - 1]).max() < 0.5       # first span token; the one before
        assert np.abs(off[:, W - 1] - 2).max() < 0.5 and np.abs(off[:, W]).max() < 0.5     # last span token; the one after
        assert np.abs(out["onset_N"][post, s][:, W - 3:W + 3]).max() < 0.5                 # nothing in the negatives
    lp = col(out, "logprob")                                 # logprob[t] is about token t itself: same alignment
    assert (out["onset_E"][post, lp][:, W] == -1).all() and (out["onset_E"][post, lp][:, W - 1] == -5).all()
    assert (out["offset_E"][post, lp][:, W - 1] == -1).all() and (out["offset_E"][post, lp][:, W] == -5).all()
    assert (out["mean_E"][:N_POST, lp] == -1).all() and (out["mean_N"][:, lp] == -5).all()
    assert np.allclose(out["mean_E"][:N_POST, col(out, "p@2")], 2, atol=0.15)
    assert np.allclose(out["mean_E"][N_POST:, col(out, "p@2")], 1, atol=0.15)
    assert (out["mean_E"][:N_POST, col(out, "logprob_base")] == -2).all()


def test_windows_stop_at_the_text_the_span_and_other_spans(collected):
    out, _ = collected
    s = col(out, "p@2")
    on, off = out["onset_E"][:, s], out["offset_E"][:, s]
    # event 0 starts at token 3: three tokens of history, nothing before
    assert np.isfinite(on[0, W - 3:W]).all() and np.isnan(on[0, :W - 3]).all()
    for i in range(N_POST):
        n = span_len(i)
        assert np.isfinite(on[i, W:W + n]).all() and np.isnan(on[i, W + n:]).all()        # onset window ends at t1
        assert np.isfinite(off[i, W - n:]).all() and np.isnan(off[i, :W - n]).all()       # offset window starts at t0
    # event 1: the boilerplate span (feature 0 = 100) is cut out, the `short` one (7) is not
    assert np.isnan(on[1, W - 6:W - 3]).all() and np.isfinite(on[1, W - 3:W]).all()
    assert np.allclose(on[1, W - 12:W - 10], 7, atol=0.5) and np.nanmax(on) < 10
    # the same rules for a negative window
    assert np.isnan(out["onset_N"][2, s, W + span_len(2):]).all() and np.isfinite(out["onset_N"][2, s, :W + span_len(2)]).all()


def test_random_direction_means_are_projections_of_the_mean_activation(collected, fixture):
    out, _ = collected
    rnd = torch.load(fixture[2] / "controls.pt")["random"].numpy()
    assert np.allclose(out["rand_E"][5], np.einsum("ld,lrd->lr", out["acts_E"][5], rnd), atol=1e-5)
    assert np.allclose(out["acts_E"][5][:, 0], out["mean_E"][5, [col(out, "p@1"), col(out, "p@2")]], atol=1e-5)


def test_overlapping_events_and_a_negative_in_the_events_own_generation(tmp_path, capsys):
    """Feature 0 of every token is its own index, so each window entry can be read
    off. g0 holds two overlapping events, A = tokens [40, 50) and B = [45, 55);
    g1 holds event C = [22, 32) and C's own negative at [10, 20)."""
    p1, p2, w = tmp_path / "p1", tmp_path / "p2", 8
    (p2 / "token_signals").mkdir(parents=True)
    p1.mkdir()
    a = np.zeros((2, 80, 4), dtype=np.float16)
    a[:, :, 0] = np.arange(80)
    for gid in ("g0", "g1", "g2"):
        np.savez(p2 / "token_signals" / f"{gid}.npz", ids=np.arange(80), layers=LAYERS, acts=a,
                 offsets=np.array([(5 * t, 5 * t + 5) for t in range(80)]), logprob=np.arange(80.0), entropy=np.zeros(80))
    ev = lambda eid, gid, pid, t0, t1: {"event_id": eid, "gen_id": gid, "arm": "olmo_post", "prompt_id": pid, "type": "x",
                                         "n_chars": 5 * (t1 - t0) - 4, **chars(t0, t1), "source_docs": [], "status": "event"}
    events = [ev("A", "g0", "p0", 40, 50), ev("B", "g0", "p0", 45, 55), ev("C", "g1", "p1", 22, 32)]
    write_jsonl(p1 / "events.jsonl", events)
    write_jsonl(p1 / "negatives.jsonl", [{"event_id": "A", "gen_id": "g2", **chars(40, 50)}, {"event_id": "B", "gen_id": "g2", **chars(50, 60)},
                                         {"event_id": "C", "gen_id": "g1", **chars(10, 20)}])
    write_jsonl(p1 / "spans.jsonl", [{"gen_id": "g0", "spans": events[:2]}, {"gen_id": "g1", "spans": events[2:]}, {"gen_id": "g2", "spans": []}])
    eye = torch.eye(4)
    torch.save({"layers": LAYERS, "axis": eye[[0, 0]], "primary_layer": 2}, p2 / "axis.pt")
    torch.save({"layers": LAYERS, "random": eye[None, :2].repeat(2, 1, 1), "register": None}, p2 / "controls.pt")
    # M_base scores: g0 with other token ids, g2 six tokens short (Phase 2 without the newline split), g1 as it should be
    (p2 / "token_signals_base").mkdir()
    for gid, ids in (("g0", np.arange(80)[::-1]), ("g1", np.arange(80)), ("g2", np.arange(74))):
        np.savez(p2 / "token_signals_base" / f"{gid}.npz", ids=ids, logprob=np.full(len(ids), -3.0))
    cfg = {"seed": 0, "window": w, "mask_spans": ["event"], "min_type_events": 5, "label_dir": str(tmp_path)}
    out = locked.collect(p1, p2, cfg, {"folds": 2, "C": 1.0})
    said = capsys.readouterr().out
    assert said.count("WARNING") == 2 and "no register probe" in said and "for 2 of 3 generations" in said
    assert not {n.partition("@")[0] for n in out["names"]} & {"register", "p_noreg"}
    lb = col(out, "logprob_base")                            # only C and its negative (both in g1) have a usable base file
    assert np.isnan(out["mean_E"][:2, lb]).all() and np.isnan(out["mean_N"][:2, lb]).all()
    assert out["mean_E"][2, lb] == out["mean_N"][2, lb] == -3
    meta = json.loads(out["meta"])
    assert [m["event_id"] for m in meta] == ["A", "B", "C"] and meta[0]["group"] == meta[1]["group"] != meta[2]["group"]
    s = col(out, "p@2")
    win = lambda key, i: [None if np.isnan(v) else int(v) for v in out[key][i, s]]
    n = None
    assert win("onset_E", 0) == list(range(32, 49))                                  # A: its own tokens shared with B stay
    assert win("offset_E", 0) == list(range(42, 50)) + [n] * 5 + [55, 56, 57, 58]    # A: the rest of B is cut out
    assert win("onset_E", 1) == [37, 38, 39] + [n] * 5 + list(range(45, 54))         # B: the part of A before it is cut out
    assert win("offset_E", 1) == list(range(47, 64))
    assert win("onset_E", 2) == list(range(14, 31))                                  # C: its negative is ordinary text
    assert win("onset_N", 2) == list(range(2, 19))
    assert win("offset_N", 2) == list(range(12, 22)) + [n] * 7                       # C's negative: stops where C begins
    assert out["mean_E"][:, s].tolist() == [44.5, 49.5, 26.5] and out["mean_N"][:, s].tolist() == [44.5, 54.5, 14.5]
    lp = col(out, "logprob")                                 # logprob[t] is token t's own: same indices as the projection
    assert np.array_equal(out["onset_E"][:, lp], out["onset_E"][:, s], equal_nan=True)
    rows = locked.contrasts(out, meta, 2, {**cfg, "n_boot": 20})
    r = next(r for r in rows if (r["group"], r["signal"], r["layer"]) == ("post", "p", 2))
    assert r["est"] == pytest.approx((0 - 5 + 12) / 3) and r["n"] == 3               # E minus E-minus, per event, then averaged


def test_token_range_with_a_real_tokenizer():
    """Characters -> model tokens through the tokenizer's offsets: the selected
    tokens cover the character range and neither neighbour touches it."""
    tok = acts.load_tokenizer("allenai/OLMo-2-0425-1B-Instruct")
    text = "The quick brown fox jumps over the lazy dog, twice. Then it sleeps."
    _, _, off = acts.build_context(tok, "Write.", text)
    row = {"char_start": text.index("rown"), "char_end": text.index(" twice")}      # starts inside a word, ends after the comma
    t0, t1 = locked.token_range(off, row)
    assert off[t0][0] <= row["char_start"] < off[t0][1] and off[t1 - 1][0] < row["char_end"] <= off[t1 - 1][1]
    assert off[t0 - 1][1] <= row["char_start"] and off[t1][0] >= row["char_end"]
    ids = tok(text, add_special_tokens=False).input_ids
    assert tok.decode(ids[t0:t1]).strip() == "brown fox jumps over the lazy dog,"


# ---------------------------------------------------------------- held-out readouts

def test_crossfit_readouts_never_see_their_own_group():
    """Span tokens of group g are marked on feature g only, so a probe fitted
    without group g knows nothing about it: the held-out readout must score the
    span and its negative identically, while a probe fitted on everything would not."""
    G = 8
    def w(g, on):
        a = np.zeros((1, 6, G), dtype=np.float32)
        a[0, :, g] = 3.0 * on
        return {"acts": a, "ids": np.zeros(6)}
    pairs = [({"event_id": f"e{g}"}, w(g, 1), w(g, 0)) for g in range(G)]
    labels = {f"e{g}": {"source_type": "AB"[g % 2]} for g in range(G)}
    groups = [f"g{g}" for g in range(G)]
    cross = locked.crossfit_directions(pairs, groups, labels, ["A", "B"], {"folds": 4, "C": 1.0}, seed=0)
    for g, (_, pos, neg) in enumerate(pairs):
        for name in ("mem_probe", "type_true"):
            W_, b = cross[f"e{g}"][name]
            assert W_.shape == (1, G) and np.isfinite(b).all()
            assert W_[0, g] == 0 and (pos["acts"][0] @ W_[0] == neg["acts"][0] @ W_[0]).all()
    # an event whose type is not analysed gets a NaN readout rather than a wrong one
    cross = locked.crossfit_directions(pairs, groups, labels, ["A"], {"folds": 4, "C": 1.0}, seed=0)
    assert np.isnan(cross["e1"]["type_true"][1]).all()


def test_cv_predict_cannot_use_group_specific_features():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 5)
    y = np.repeat(rng.integers(0, 2, size=20), 5)
    X = np.eye(20, dtype=np.float32)[groups] + rng.normal(0, 0.01, size=(100, 20)).astype(np.float32)
    folds = group_folds(groups, 5, seed=0)
    assert all(len(set(folds[groups == g])) == 1 for g in range(20))                # a group is never on both sides
    leaky = decode.cv_predict(X, y, rng.integers(0, 5, size=100), 2, C=10.0)        # folds that split groups
    held = decode.cv_predict(X, y, folds, 2, C=10.0)
    assert decode.balanced_accuracy(y, leaky) > 0.95 and decode.balanced_accuracy(y, held) < 0.75


def test_balanced_accuracy_and_ovr_fit_by_hand():
    y, pred = np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 0, 1, 1, 0])
    assert decode.balanced_accuracy(y, pred) == pytest.approx((0.75 + 0.5) / 2)
    X = np.array([[0.0], [0.2], [1.0], [1.2]], dtype=np.float32)
    W_, b = decode.ovr_fit(X, np.array([0, 0, 1, 1]), 3, C=10.0)
    assert W_[1, 0] > 0 > W_[0, 0] and np.isnan(b[2]) and (W_[2] == 0).all()        # class 2 has no examples
    assert decode.cv_predict(X, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), 2, C=10.0).tolist() == [0, 0, 1, 1]


def test_heldout_auroc_compares_within_folds_only():
    y, f = np.array([1, 0, 0, 1, 0, 1]), np.array([0, 0, 0, 1, 1, 2])
    s = np.array([5.0, 1.0, 9.0, 50.0, 40.0, -100.0])
    # fold 0: 1 of 2 pairs right; fold 1: 1 of 1; fold 2 has one class and no pairs. Pooled, it would be 4 of 9.
    assert decode.heldout_auroc(y, s, f) == pytest.approx(2 / 3)
    s[1] = np.nan                                            # a sample without a score drops out
    assert decode.heldout_auroc(y, s, f) == pytest.approx(1 / 2)
    assert np.isnan(decode.heldout_auroc(np.zeros(6, dtype=int), s, f))


def test_permute_groups_moves_whole_label_vectors_between_groups_of_equal_size():
    groups = np.array(list("aabbccddeeefffg"))
    y = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1])
    vec = lambda v, g: tuple(v[groups == g])
    seen = set()
    for seed in range(50):
        ys = decode.permute_groups(y, groups, np.random.default_rng(seed))
        assert sorted(vec(ys, g) for g in "abcd") == sorted(vec(y, g) for g in "abcd")   # vectors intact, order included
        assert sorted(vec(ys, g) for g in "ef") == sorted(vec(y, g) for g in "ef")
        assert vec(ys, "g") == (1,) and ys.sum() == y.sum()                               # a size no other group has: fixed
        seen.add(tuple(ys))
    assert len(seen) > 10 and (y == np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1])).all()


def split_meta():
    """20 M_post events (3 code, 15 other labels, 2 unlabelled; counts 1..20, one missing) and 2 M_base events."""
    meta = [{"arm": "olmo_post", "source_type": "code" if i < 3 else None if i >= 18 else "multi-author reference",
             "count": i + 1, "generic": [True, False, None][i % 3], "group": f"g{i // 2}"} for i in range(20)]
    meta[4]["count"] = None
    return meta + [{"arm": "olmo_base", "source_type": "code", "count": 1, "generic": True, "group": "b"}] * 2


def test_splits_and_subsets_by_hand():
    meta = split_meta()
    s = decode.splits(meta)
    assert s["code"].tolist() == [1] * 3 + [0] * 15 + [-1] * 4                      # unlabelled and M_base: in neither half
    assert s["dup"].tolist() == [0] * 4 + [-1] + [0] * 6 + [1] * 9 + [-1] * 2       # median of the 19 counts is 11: <= 11 is low
    assert s["generic"].tolist() == [1, 0, -1] * 6 + [1, 0, -1, -1]
    cfg = {"min_type_events": 16, "min_group_events": 7}
    sub = locked.subsets(meta, cfg)
    assert {k: int(v.sum()) for k, v in sub.items()} == {"post": 20, "base": 2, "post:prose": 15, "post:dup_low": 10,
                                                         "post:dup_high": 9, "post:generic": 7, "post:specific": 7}
    assert "post:code" in locked.subsets(meta, {**cfg, "min_group_events": 3})      # 3 code events: its own threshold
    sub = locked.subsets(meta, {"min_type_events": 15})                             # default 8; source types as before
    assert set(sub) == {"post", "base", "post:prose", "post:dup_low", "post:dup_high", "post:multi-author reference"}
    old = [{k: v for k, v in m.items() if k not in ("count", "generic")} for m in meta]   # an events.npz from before
    assert set(locked.subsets(old, cfg)) == {"post", "base", "post:prose"}


def test_real_label_sheets_and_phase1_tables_split_as_decided():
    """The formats of the real inputs: the checked-in hand-label sheets and the
    frozen Phase 1 tables (read-only)."""
    from phase1.common import ROOT, read_jsonl
    generic = locked.generic_labels(ROOT / "annotations")
    assert len(generic) >= 50 and set(generic.values()) == {True, False}
    labels = {r["event_id"]: r for r in read_jsonl(ROOT / "data/phase1/labels.jsonl")}
    meta = [{"arm": e["arm"], "source_type": labels.get(e["event_id"], {}).get("source_type"), "count": e.get("count"),
             "generic": generic.get(e["event_id"]), "group": e["prompt_id"]}
            for e in read_jsonl(ROOT / "data/phase1/events.jsonl")]
    n = {k: int(v.sum()) for k, v in locked.subsets(meta, {"min_type_events": 15}).items()}
    assert n["post"] >= 137 and n["post:code"] >= 9 and n["post:prose"] >= 100      # 137 / 9 / 128 on the 30 Nov snapshot
    assert n["post:code"] + n["post:prose"] <= n["post"]
    assert n["post:dup_low"] + n["post:dup_high"] == n["post"] and min(n["post:dup_low"], n["post:dup_high"]) >= 30
    assert n["post:generic"] + n["post:specific"] >= 50


# ---------------------------------------------------------------- RQ2 contrasts and trajectories

def test_contrasts_recover_planted_effects_and_the_null_shows_none(collected, fixture):
    out, meta = collected
    rows = locked.contrasts(out, meta, 2, fixture[3])
    get = lambda g, s, l: next(r for r in rows if (r["group"], r["signal"], r["layer"]) == (g, s, l))
    for layer in LAYERS:
        r = get("post", "p", layer)
        assert r["n"] == N_POST and r["lo"] < 2 < r["hi"] and r["hi"] - r["lo"] < 0.2
        assert r["null_p"] == pytest.approx(1 / 101) and r["null_hi"] < 1.5               # no random direction comes close
    assert get("post", "p", 2)["p_holm"] < 0.05 and "p_holm" not in get("post", "p", 1)   # family: primary layer only
    r = get("base", "p", 2)
    assert r["n"] == N_BASE and r["lo"] < 1 < r["hi"]
    r = get("post-base", "p", 2)                             # M_post events on the base arm's prompt type only
    assert r["n"] == 12 + N_BASE and r["lo"] < 1 < r["hi"] and r["hi"] - r["lo"] < 0.3
    r = get("post", "register", 2)                           # nothing planted
    assert r["lo"] < 0 < r["hi"] and r["p_holm"] > 0.05 and r["null_p"] > 0.05
    assert get("post", "p_noreg", 2)["est"] == pytest.approx(get("post", "p", 2)["est"], abs=1e-4)   # axis is orthogonal to register
    assert get("post", "logprob", None)["est"] == 4 and get("post", "logprob_base", None)["est"] == 0
    assert get(f"post:{A}", "p", 2)["n"] == 12 and get(f"post:{B}", "p", 2)["lo"] < 2 < get(f"post:{B}", "p", 2)["hi"]
    n = {r["group"]: r["n"] for r in rows if (r["signal"], r["layer"]) == ("p", 2)}   # the decided splits, with their sizes
    assert n == {"post": 24, "base": 6, "post-base": 18, f"post:{A}": 12, f"post:{B}": 12, "post:prose": 24,
                 "post:dup_low": 12, "post:dup_high": 12, "post:generic": 6, "post:specific": 6}
    assert get("post:generic", "p", 2)["lo"] < 2 < get("post:generic", "p", 2)["hi"] and "p_holm" in get("post:dup_low", "p", 2)
    few = locked.contrasts(out, meta, 2, {**fixture[3], "min_group_events": 7, "n_boot": 20})
    assert {r["group"] for r in few} == set(n) - {"post:generic", "post:specific"}
    for name in ("mem_probe", "type_true"):                  # held-out readouts pick up the planted features
        assert get("post", name, 2)["lo"] > 0 and get("post", name, 2)["p_holm"] < 0.05
    assert not [r for r in rows if r["group"] == "base" and r["signal"] in ("mem_probe", "logprob_base")]


def test_trajectories_average_only_the_events_present(collected, fixture):
    out, meta = collected
    traj = locked.trajectories(out, meta, fixture[3])
    assert traj["offsets"] == list(range(-W, W + 1)) and set(traj["groups"]) == {
        "post", "base", f"post:{A}", f"post:{B}", "post:prose", "post:dup_low", "post:dup_high", "post:generic", "post:specific"}
    assert traj["groups"]["post:generic"]["n_events"] == 6
    on, off = traj["groups"]["post"]["onset"]["p@2"], traj["groups"]["post"]["offset"]["p@2"]
    at = lambda k: W + k
    n = on["E"]["n"]
    assert n[at(0)] == N_POST and n[at(-3)] == N_POST
    assert n[at(-4)] == N_POST - 2                           # event 0 has no token there, event 1 a masked one
    assert n[at(-7)] == N_POST - 1
    for k in (9, 10, 13, 17):
        assert n[at(k)] == sum(span_len(i) > k for i in range(N_POST))
    assert on["N"]["n"][at(-4)] == N_POST - 1 and on["diff"]["n"][at(-4)] == N_POST - 2
    assert abs(on["E"]["mean"][at(0)] - 2) < 0.1 and abs(on["E"]["mean"][at(-1)]) < 0.1
    assert abs(off["E"]["mean"][at(-1)] - 2) < 0.1 and abs(off["E"]["mean"][at(0)]) < 0.1
    assert on["E"]["lo"][at(0)] < 2 < on["E"]["hi"][at(0)] and on["diff"]["lo"][at(3)] < 2 < on["diff"]["hi"][at(3)]
    assert abs(on["N"]["mean"][at(0)]) < 0.1 and on["N"]["lo"][at(0)] < 0 < on["N"]["hi"][at(0)]
    assert abs(on["E"]["mean"][at(-5)]) < 0.1                # the masked 100s did not leak into the average
    # positions held by fewer than min_count (5) events are not reported: only 3 spans are 17 tokens long
    assert n[at(17)] == 0 and np.isnan(on["E"]["mean"][at(17)])
    assert n[at(16)] == 3 and np.isnan(on["E"]["mean"][at(16)]) and np.isfinite(on["E"]["mean"][at(14)])
    assert traj["groups"]["base"]["n_events"] == N_BASE and "mem_probe@2" not in traj["groups"]["base"]["onset"]


# ---------------------------------------------------------------- RQ3

def test_decoding_finds_the_planted_split_only_in_spans(collected, fixture):
    """Features 2..9 separate the fixture's two source types in spans only; the
    duplication split coincides with them and so do the 12 hand labels."""
    out, meta = collected
    res = decode.decode({k: v for k, v in out.items() if k != "meta"}, meta, 2, fixture[3], fixture[4]["probe"])
    assert set(res) == {"code", "dup", "generic"}
    assert res["code"]["n_events"] == [N_POST, 0] and "fewer than 5" in res["code"]["skipped"] and "layers" not in res["code"]
    dup, gen = res["dup"], res["generic"]
    assert dup["classes"] == ["dup_low", "dup_high"] and dup["n_events"] == [12, 12] and dup["n_groups"] == N_POST
    assert gen["classes"] == ["specific", "generic"] and gen["n_events"] == [6, 6] and gen["n_groups"] == 12
    for layer in LAYERS:
        r = dup["layers"][layer]
        assert r["span"]["est"] == 1.0 and r["negative"]["est"] < 0.8 and r["span_minus_negative"]["lo"] > 0
        assert r["balanced_acc"]["span"] == 1.0                                    # balanced classes: the threshold works too
        assert gen["layers"][layer]["span"]["est"] > 0.9
    r = dup["layers"][2]
    assert r["p_shuffled"] == pytest.approx(1 / 21) and 0.3 < r["shuffled"]["mean"] < 0.7 and "shuffled" not in dup["layers"][1]
    assert "p" not in r["span"] and "p" not in r["negative"] and r["span_minus_negative"]["p"] < 0.05
    few = decode.decode(out, meta, 2, {**fixture[3], "min_group_events": 13}, fixture[4]["probe"])
    assert all("skipped" in v and "layers" not in v for v in few.values())
    one = decode.decode(out, [{**m, "group": "g"} for m in meta], 2, fixture[3], fixture[4]["probe"])
    assert "one group" in one["dup"]["skipped"]              # a single group leaves nothing to hold out


def test_decoding_a_six_to_one_split_with_far_more_dimensions_than_events():
    """60 prose against 10 code events at d = 2000 with C = 0.01, the real
    proportions: every held-out score falls on the majority side, so balanced
    accuracy is exactly at chance although the classes separate. The AUROC sees
    it, and stays near 0.5 where nothing is planted (negatives, shuffled labels)."""
    rng = np.random.default_rng(0)
    y = np.repeat(rng.permutation(np.arange(35) < 5), 2)                           # 35 groups of 2, 5 of them code
    meta = [{"arm": "olmo_post", "source_type": "code" if c else "multi-author reference", "group": f"g{i // 2}"}
            for i, c in enumerate(y)]
    E, N = rng.normal(size=(2, 70, 1, 2000)).astype(np.float32)
    E[y, 0, :20] += 3.0
    cfg = {"seed": 0, "n_boot": 200, "decode": {"n_perm": 19}}
    res = decode.decode({"acts_E": E, "acts_N": N, "layers": np.array([7])}, meta, 7, cfg, {"folds": 5, "C": 0.01})
    assert res["code"]["n_events"] == [60, 10] and res["code"]["chance"] == 0.5
    assert "skipped" in res["dup"] and "skipped" in res["generic"]                 # no counts, no hand labels
    r = res["code"]["layers"][7]
    assert r["balanced_acc"] == {"span": 0.5, "negative": 0.5}
    assert r["span"]["est"] > 0.95 and r["span"]["lo"] > 0.8
    assert r["negative"]["lo"] < 0.5 < r["negative"]["hi"]
    assert r["span_minus_negative"]["lo"] > 0 and r["span_minus_negative"]["p"] < 0.05
    assert 0.35 < r["shuffled"]["mean"] < 0.65 and r["p_shuffled"] == pytest.approx(1 / 20)


# ---------------------------------------------------------------- RQ5, RQ6

def test_doc_text_restores_the_space_lost_between_prefix_and_reference():
    assert docs.doc_text({"prefix": "types", "reference": "of promoters"}) == "types of promoters"
    assert docs.doc_text({"prefix": "over two ", "reference": "stages"}) == "over two stages"
    assert docs.doc_text({"prefix": "the end", "reference": ". Next"}) == "the end. Next"
    assert docs.doc_text({"prefix": "", "reference": "x"}) == "x"


def doc_fixture(tmp_path):
    """40 memorized passages in 10 strata of 4 (2 emitted, 2 not). Mean activation:
      feature 1 (register)  r = 1 for wiki + noise
      feature 0 (axis)      1.0 emitted + 0.5 wiki + 0.3 log10(1 + dup) + 0.8 r + noise,
                            plus 2.0 in the chat context
    so p-bar's wiki coefficient is 0.5 adjusted and 0.5 + 0.8 unadjusted. The chat
    context is a pool of 3 prompts (pool key "k"), under which the emitted effect is
    0.8, 1.0 and 1.2: 1.0 in their mean."""
    rng = np.random.default_rng(1)
    rows, labels = [], {}
    for i in range(40):
        stratum, emitted = i // 4, i % 4 < 2
        subset, dup = ("wiki", "dclm")[stratum % 2], (1, 30, 400, 20, 150)[stratum // 2]
        r = float(subset == "wiki") + rng.normal(0, 0.3)
        p = 1.0 * emitted + 0.5 * (subset == "wiki") + 0.3 * np.log10(1 + dup) + 0.8 * r + rng.normal(0, 0.1)
        mean = np.zeros((2, 2, D), dtype=np.float32)                               # (context, layer, d)
        mean[..., 0], mean[..., 1] = p, r
        mean[1, :, 0] += 2.0
        each = np.repeat(mean[1][None], 3, axis=0)                                 # (prompt, layer, d)
        each[:, :, 0] += 0.2 * emitted * np.arange(-1, 2)[:, None]
        np.savez(tmp_path / f"c{i}.npz", mean_raw=mean[0], mean_chat=each.mean(0), mean_chat_each=each.astype(np.float16),
                 layers=LAYERS, pool="k")
        rows.append({"cand_id": f"c{i}", "format": "raw", "doc_ix": i, "doc_len": 1000, "subset": subset, "dup_count": dup,
                     "emitted": emitted, "memorized": True, "event_id": f"e{i}" if emitted else None})
        labels[f"e{i}"] = {"source_type": ("X", "Y")[stratum % 2]}
    eye = np.eye(D, dtype=np.float32)
    rnd = np.random.default_rng(0).standard_normal((2, 50, D)).astype(np.float32)
    return rows, labels, {"p": eye[[0, 0]], "register": eye[[1, 1]]}, rnd / np.linalg.norm(rnd, axis=-1, keepdims=True)


def test_rq5_and_rq6_recover_planted_effects(tmp_path):
    mem, labels, dirs, rnd = doc_fixture(tmp_path)
    cfg = {"n_boot": 300, "seed": 0, "docs": {"min_class_docs": 5}}
    extra = [{**mem[0], "cand_id": "nofile"}, {**mem[1], "format": "instruct", "memorized": False}]
    rows, proj, rand, each = docs.doc_table(mem + extra, tmp_path, dirs, rnd, LAYERS, "k")
    assert [r["cand_id"] for r in rows] == [f"c{i}" for i in range(40)]            # one row per cached passage
    assert proj["p"].shape == (40, 2, 2) and rand.shape == (40, 2, 2, 50) and each["p"].shape == (40, 3, 2)
    with pytest.raises(AssertionError, match="other layers"):                       # a cache from another layer choice
        docs.doc_table(mem, tmp_path, dirs, rnd, [1, 3])
    with pytest.raises(AssertionError, match="another prompt pool"):                # a cache from another pool than today's
        docs.doc_table(mem, tmp_path, dirs, rnd, LAYERS, "other")
    assert np.allclose(proj["p"][:, 1] - proj["p"][:, 0], 2.0)                     # contexts in the order raw, chat
    assert np.allclose(each["p"].mean(1), proj["p"][:, 1], atol=2e-3)              # chat is the mean over the pool (float16 cache)

    r5 = docs.rq5(mem + extra, rows, proj, rand, LAYERS, 2, cfg, each)
    get = lambda c, s, ctx: next(r for r in r5 if (r["comparison"], r["signal"], r["context"], r["layer"]) == (c, s, ctx, 2))
    assert {r["format"] for r in r5} == {"raw"}                                    # nothing memorized under "instruct"
    for ctx in docs.CONTEXTS:
        m, a = get("matched", "p", ctx), get("all", "p", ctx)
        assert m["n"] == 20 and a["n"] == 40 and a["n_emitted"] == 20
        assert m["lo"] < 1.0 < m["hi"] and a["lo"] < 1.0 < a["hi"] and m["p_holm"] < 0.05
        assert m["hi"] - m["lo"] < a["hi"] - a["lo"]                               # pairing removes the class and dup effects
        assert m["null_p"] < 0.05 and get("matched", "register", ctx)["lo"] < 0 < get("matched", "register", ctx)["hi"]
    for c in ("matched", "all"):                             # the range over single prompts: 0.2 either side, chat rows only
        r = get(c, "p", "chat")
        assert r["prompt_min"] == pytest.approx(r["est"] - 0.2, abs=0.01) and r["prompt_max"] == pytest.approx(r["est"] + 0.2, abs=0.01)
        assert "prompt_min" not in get(c, "p", "raw")
    assert "prompt_min" not in docs.rq5(mem, rows, proj, rand, LAYERS, 2, cfg)[-1]  # without `each`, as before
    assert "p_holm" not in next(r for r in r5 if r["layer"] == 1)
    np.savez(tmp_path / "c39.npz", **{**dict(np.load(tmp_path / "c39.npz")), "pool": "other"})
    with pytest.raises(AssertionError, match="another prompt pool"):                # one passage from another pool
        docs.doc_table(mem, tmp_path, dirs, rnd, LAYERS, "k")
    with pytest.raises(AssertionError, match="2 different prompt pools"):
        docs.doc_table(mem, tmp_path, dirs, rnd, LAYERS)
    np.savez(tmp_path / "c39.npz", **{k: v for k, v in np.load(tmp_path / "c39.npz").items() if k != "pool"})
    with pytest.raises(AssertionError, match="before there was a pool"):            # a cache in the format before the pool
        docs.doc_table(mem, tmp_path, dirs, rnd, LAYERS)

    r6 = docs.rq6(rows, labels, proj, LAYERS, 2, cfg)
    get = lambda scheme, model, term, ctx: next(r for r in r6 if (r["scheme"], r["model"], r["term"], r["context"], r["layer"])
                                                == (scheme, model, term, ctx, 2))
    for ctx in docs.CONTEXTS:
        adj, raw = get("subset", "adjusted", "wiki vs dclm", ctx), get("subset", "unadjusted", "wiki vs dclm", ctx)
        assert adj["n"] == 40 and adj["n_class"] == 20 and adj["lo"] < 0.5 < adj["hi"] and "p_holm" in adj
        assert raw["lo"] < 1.3 < raw["hi"] and raw["lo"] > adj["est"] and "p_holm" not in raw
        assert get("subset", "adjusted", "register", ctx)["est"] == pytest.approx(0.8, abs=0.45)
        assert get("subset", "adjusted", "log10_dup", ctx)["est"] == pytest.approx(0.3, abs=0.45)
        st = get("source_type", "adjusted", "Y vs X", ctx)                        # emitted passages only; Y = dclm
        assert st["n"] == 20 and st["lo"] < -0.5 < st["hi"]
    assert docs.rq6(rows, labels, proj, LAYERS, 2, {**cfg, "docs": {"min_class_docs": 21}}) == []



def test_extra_prompt_is_its_own_context_and_not_in_the_pool(tmp_path):
    """chat_generic: the extra prompt's mean, planted with an emitted effect of 3.0
    (pool: 1.0). It must come out as a third context and leave raw, chat and the
    prompt range of chat exactly as they are without it."""
    mem, labels, dirs, rnd = doc_fixture(tmp_path)
    cfg = {"n_boot": 300, "seed": 0, "docs": {"min_class_docs": 5}}
    before = docs.doc_table(mem, tmp_path, dirs, rnd, LAYERS, "k")
    r5_before = docs.rq5(mem, *before[:3], LAYERS, 2, cfg, before[3])
    for r in mem:
        z = dict(np.load(tmp_path / f"{r['cand_id']}.npz"))
        g = z["mean_raw"].copy()
        g[:, 0] += 2.0 * r["emitted"]                                               # emitted effect 1.0 + 2.0
        np.savez(tmp_path / f"{r['cand_id']}.npz", **z, mean_chat_generic=g)
    rows, proj, rand, each = docs.doc_table(mem, tmp_path, dirs, rnd, LAYERS, "k")
    assert proj["p"].shape == (40, 3, 2) and rand.shape == (40, 3, 2, 50) and each["p"].shape == (40, 3, 2)
    assert np.allclose(proj["p"][:, :2], before[1]["p"]) and np.allclose(each["p"], before[3]["p"])
    r5 = docs.rq5(mem, rows, proj, rand, LAYERS, 2, cfg, each)
    assert {r["context"] for r in r5} == {"raw", "chat", "chat_generic"}
    key = lambda r: (r["comparison"], r["signal"], r["context"], r["layer"])
    old = {key(r): r for r in r5_before}
    for r in r5:                                                                    # raw and chat unchanged (p_holm aside:
        if r["context"] != "chat_generic":                                          # it now covers more rows)
            assert {k: v for k, v in r.items() if k not in ("p_holm",)} == {k: v for k, v in old[key(r)].items() if k != "p_holm"}
    g = next(r for r in r5 if key(r) == ("matched", "p", "chat_generic", 2))
    assert g["lo"] < 3.0 < g["hi"] and "prompt_min" not in g                       # no prompt range: not the pool
    r6 = docs.rq6(rows, labels, proj, LAYERS, 2, cfg)
    assert {r["context"] for r in r6} == {"raw", "chat", "chat_generic"}
    z = dict(np.load(tmp_path / "c0.npz"))
    np.savez(tmp_path / "c0.npz", **{k: v for k, v in z.items() if k != "mean_chat_generic"})
    with pytest.raises(AssertionError, match="some passages have chat_generic"):
        docs.doc_table(mem, tmp_path, dirs, rnd, LAYERS, "k")


def test_load_extra_separates_marked_rows_from_the_pool(tmp_path):
    path = tmp_path / "doc_prompts.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        {"cand_id": "a", "prompt": "Explain A."}, {"cand_id": "b", "prompt": "Explain B."},
        {"cand_id": None, "prompt": "Write a short passage about a subject of your choice.", "extra": True}]) + "\n")
    assert docs.load_pool(path) == ["Explain A.", "Explain B."]
    assert docs.load_extra(path) == ["Write a short passage about a subject of your choice."]
    pool, extra = docs.load_pool(path), docs.load_extra(path)
    assert docs.pool_key(pool) == docs.pool_key(pool, []) != docs.pool_key(pool, extra)   # no extra: the key as before
    assert docs.pool_key(pool, extra) != docs.pool_key(pool + extra)                       # extra is not a pool member
    assert docs.load_extra(tmp_path / "none.jsonl") == []

# ---------------------------------------------------------------- stages

@pytest.fixture(scope="module")
def tiny():
    from transformers import AutoTokenizer, Olmo2Config, Olmo2ForCausalLM
    tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-Instruct")
    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=len(tok), hidden_size=D, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id)
    return Olmo2ForCausalLM(cfg).eval(), tok


def memtest_rows():
    rows = []
    for i in range(12):
        row = {"cand_id": f"m{i}", "doc_ix": i, "doc_len": 900, "subset": ("dclm", "wiki")[i % 2], "dup_count": 3,
               "emitted": i % 4 < 2, "event_id": f"e{i}" if i % 4 < 2 else None,
               "prefix": f"Passage number {i} begins with a few plain words and", "reference": "then carries on for a little while longer."}
        rows += [{**row, "format": fmt, "memorized": fmt == "raw"} for fmt in ("raw", "instruct")]
    return rows


def test_prompt_pool_is_one_prompt_per_paired_passage_asked_once(tmp_path, monkeypatch):
    """m0..m7 form 4 matched pairs under format raw; a memorized emitted passage with
    no partner in its subset and a passage that is not memorized are in no pair."""
    mem = memtest_rows()[:16] + [{**memtest_rows()[0], "cand_id": "lone", "subset": "code"},
                                 {**memtest_rows()[4], "cand_id": "notmem", "memorized": False}]
    assert {r["cand_id"] for r in docs.pool_passages(mem)} == {f"m{i}" for i in range(8)}
    assert docs.pool_passages([r for r in mem if r["format"] == "instruct"]) == []  # nothing memorized: no pair, no pool
    calls = []

    def chat(prompts, pc):
        calls.extend(prompts)
        return [' "Tell me about a passage."\n', "", "“Write a short passage.”"] + [f"Explain item {i}." for i in range(len(prompts) - 3)]
    monkeypatch.setattr(docs, "chat", chat)
    path = tmp_path / "doc_prompts.jsonl"
    assert docs.run_doc_prompts(mem, path, PC) == 8 and len(calls) == 8
    asked = docs.pool_passages(mem)[0]["cand_id"]
    assert calls[0] == (f"What would a user ask to get this?\n\nPassage number {asked[1:]} begins with a few plain words and "
                        "then carries on for a little while longer.")
    rows = read_jsonl(path)
    assert rows[0] == {"cand_id": asked, "prompt": "Tell me about a passage.", "reply": ' "Tell me about a passage."\n', "model": "m"}
    pool = docs.load_pool(path)                                                     # the empty reply is not in the pool
    assert docs.run_doc_prompts(mem, path, PC) == 1 and len(calls) == 9             # resumable: only the passage whose reply
    assert docs.run_doc_prompts(mem, path, PC) == 0 and len(calls) == 9             # was empty is asked again, once
    assert docs.load_pool(path) == pool                                             # (its new prompt repeats one: no new entry)
    assert pool == ["Tell me about a passage.", "Write a short passage."] + [f"Explain item {i}." for i in range(5)]
    with open(path, "a") as f:                                                      # rows by hand: a new prompt, a repeat
        f.write(json.dumps({"cand_id": None, "prompt": "Summarise this."}) + "\n" + json.dumps({"cand_id": None, "prompt": pool[0]}) + "\n")
    assert docs.load_pool(path) == pool + ["Summarise this."] and docs.load_pool(tmp_path / "none.jsonl") == []
    assert docs.pool_key(pool) == docs.pool_key(list(pool)) != docs.pool_key(pool[:-1])
    assert docs.clean_prompt("it's 'a' b") == "it's 'a' b" and docs.clean_prompt(None) == ""


def test_doc_signals_are_token_means_under_both_contexts_and_resumable(tiny, tmp_path):
    model, tok = tiny
    rows, dc, pool = memtest_rows()[:4], {"skip_tokens": 2}, ["Write a short passage.", "Explain how the thing works."]
    assert docs.run_doc_signals(model, tok, rows, LAYERS, tmp_path, dc, pool) == 2  # two passages, two formats each
    z = dict(np.load(tmp_path / "m0.npz"))
    text = "Passage number 0 begins with a few plain words and then carries on for a little while longer."
    raw = acts.project(model, tok, "", text, LAYERS, chat=False)["acts"].astype(np.float32)
    chat = np.stack([acts.project(model, tok, p, text, LAYERS, chat=True)["acts"].astype(np.float32)[:, 2:].mean(1) for p in pool])
    assert z["layers"].tolist() == LAYERS and z["n_raw"] == z["n_chat"] == raw.shape[1] - 2 and str(z["pool"]) == docs.pool_key(pool)
    assert np.allclose(z["mean_raw"], raw[:, 2:].mean(1), atol=1e-5) and np.allclose(z["mean_chat"], chat.mean(0), atol=1e-5)
    assert z["mean_chat_each"].shape == (2, 2, D) and np.allclose(z["mean_chat_each"], chat, rtol=2e-3, atol=2e-3)   # float16
    assert not np.allclose(chat[0], chat[1], atol=1e-3)                            # the prompt matters, and so does the context
    assert not np.allclose(z["mean_raw"], z["mean_chat"], atol=1e-3)
    stamp = (tmp_path / "m0.npz").stat().st_mtime_ns
    assert docs.run_doc_signals(model, tok, memtest_rows()[:6], LAYERS, tmp_path, dc, pool) == 1
    assert (tmp_path / "m0.npz").stat().st_mtime_ns == stamp and sorted(f.name for f in tmp_path.iterdir()) == ["m0.npz", "m1.npz", "m2.npz"]
    assert docs.run_doc_signals(model, tok, memtest_rows()[:6], LAYERS, tmp_path, dc, pool[:1]) == 3   # another pool: all again
    z = dict(np.load(tmp_path / "m0.npz"))
    assert z["mean_chat_each"].shape == (1, 2, D) and np.allclose(z["mean_chat"], chat[0], atol=1e-5)
    with pytest.raises(AssertionError, match="pool is empty"):
        docs.run_doc_signals(model, tok, rows, LAYERS, tmp_path, dc, [])
    extra = ["Write a short passage about a subject of your choice."]          # an extra prompt: its own mean, pool unchanged
    assert docs.run_doc_signals(model, tok, memtest_rows()[:6], LAYERS, tmp_path, dc, pool, extra) == 3
    z = dict(np.load(tmp_path / "m0.npz"))
    gen = acts.project(model, tok, extra[0], text, LAYERS, chat=True)["acts"].astype(np.float32)[:, 2:].mean(1)
    assert str(z["pool"]) == docs.pool_key(pool, extra) and z["mean_chat_each"].shape == (2, 2, D)
    assert np.allclose(z["mean_chat"], chat.mean(0), atol=1e-5) and np.allclose(z["mean_chat_generic"], gen, atol=1e-5)


def test_cli_stops_before_the_model_without_memtest_or_cached_passages(fixture, tmp_path, monkeypatch, capsys):
    tmp, _, p2, cfg, cfg2 = fixture
    monkeypatch.setattr(acts, "load_model", lambda *a, **k: pytest.fail("the model was loaded for zero passages"))
    monkeypatch.setattr(docs, "chat", lambda *a, **k: pytest.fail("a prompt was asked for although no passage is paired"))
    (tmp_path / "p1").mkdir()
    (tmp_path / "p2.yaml").write_text(yaml.safe_dump({**cfg2, "phase1_dir": str(tmp_path / "p1")}))
    (tmp_path / "p3.yaml").write_text(yaml.safe_dump({**cfg, "out_dir": str(tmp_path / "out"), "phase2_config": str(tmp_path / "p2.yaml")}))
    go = lambda stage: run.main([stage, "--config", str(tmp_path / "p3.yaml")])
    for stage in ("doc_prompts", "doc_signals", "docs"):     # no memtest.jsonl; then an empty one
        with pytest.raises(SystemExit, match="memtest.jsonl is missing or empty"):
            go(stage)
    (tmp_path / "p1" / "memtest.jsonl").write_text("")
    with pytest.raises(SystemExit, match="memtest.jsonl is missing or empty"):
        go("doc_signals")
    write_jsonl(tmp_path / "p1" / "memtest.jsonl", [r for r in memtest_rows() if r["emitted"]])
    go("doc_prompts")                                                               # passages, but no matched pair: no pool,
    said = capsys.readouterr().out                                                  # and that is said
    assert "0 passages in matched pairs; 0 new prompts; the pool has 0 prompts" in said and "WARNING: the pool is empty" in said
    assert not (tmp_path / "out" / "doc_prompts.jsonl").exists()
    write_jsonl(tmp_path / "p1" / "memtest.jsonl", memtest_rows())
    with pytest.raises(SystemExit, match="Run doc_prompts first"):                  # passages, but no prompt pool yet
        go("doc_signals")
    with pytest.raises(SystemExit, match="Run doc_signals first"):                  # passages, but none teacher-forced yet
        go("docs")
    assert not list((tmp_path / "out").glob("*.csv")) and not (tmp_path / "out" / "docs").exists()


def test_cli_without_a_register_probe_says_so_and_runs(fixture, tmp_path, capsys):
    """controls.pt as it is today: register None. collect, locked and decode run,
    the output has no register rows, and the reader is told."""
    tmp, p1, p2, cfg, cfg2 = fixture
    p2b = tmp_path / "p2"
    p2b.mkdir()
    for d in ("token_signals", "token_signals_base"):
        (p2b / d).symlink_to(p2 / d)
    torch.save(torch.load(p2 / "axis.pt"), p2b / "axis.pt")
    torch.save({**torch.load(p2 / "controls.pt"), "register": None}, p2b / "controls.pt")
    (tmp_path / "p2.yaml").write_text(yaml.safe_dump({**cfg2, "out_dir": str(p2b)}))
    (tmp_path / "p3.yaml").write_text(yaml.safe_dump({**cfg, "out_dir": str(tmp_path / "out"), "n_boot": 30, "min_count": 7,
                                                      "phase2_config": str(tmp_path / "p2.yaml")}))
    run.main(["collect", "locked", "decode", "--config", str(tmp_path / "p3.yaml")])
    said = capsys.readouterr().out
    assert "WARNING: controls.pt has no register probe" in said and "no `register` and `p_noreg` rows" in said
    signals = {r["signal"] for r in csv.DictReader((tmp_path / "out" / "contrasts.csv").open())}
    assert "p" in signals and not signals & {"register", "p_noreg"}
    assert (tmp_path / "out" / "fig_contrasts.png").exists() and (tmp_path / "out" / "decode.json").exists()
    # a group below min_count (6 hand-labelled generic events) has contrasts but no trajectory figure, and that is said
    assert "no trajectory figure for post:generic" in said and not (tmp_path / "out" / "fig_locked_post_generic.png").exists()
    assert (tmp_path / "out" / "fig_locked_post_dup_low.png").exists()


def test_cli_end_to_end(fixture, tiny, monkeypatch, capsys):
    tmp, p1, p2, cfg, _ = fixture
    monkeypatch.setattr(acts, "load_model", lambda name, device=None: tiny)
    monkeypatch.setattr(docs, "chat", lambda prompts, pc: [f"Explain item {i}." for i in range(len(prompts))])
    write_jsonl(p1 / "memtest.jsonl", memtest_rows())
    before = {f.name: f.read_bytes() for f in p1.iterdir()}
    go = lambda *stages: run.main([*stages, "--config", str(tmp / "p3.yaml")])
    go("collect", "locked", "decode", "doc_prompts", "doc_signals", "docs")
    out = tmp / "out"
    strict = lambda f: json.loads((out / f).read_text(), parse_constant=lambda c: pytest.fail(f"{c} in {f}"))
    table = lambda f: list(csv.DictReader((out / f).open()))

    with np.load(out / "events.npz") as z:
        assert z["mean_E"].shape[0] == N_POST + N_BASE and len(json.loads(str(z["meta"]))) == N_POST + N_BASE
    rows = table("contrasts.csv")
    r = next(r for r in rows if (r["group"], r["signal"], r["layer"]) == ("post", "p", "2"))
    assert float(r["lo"]) < 2 < float(r["hi"]) and float(r["p_holm"]) < 0.05 and float(r["null_p"]) < 0.05
    assert next(r for r in rows if r["signal"] == "logprob" and r["group"] == "post")["layer"] == ""
    traj = strict("locked.json")
    assert traj["groups"]["post"]["onset"]["p@2"]["E"]["mean"][W] == pytest.approx(2, abs=0.1)
    assert traj["groups"]["post"]["onset"]["p@2"]["E"]["mean"][W + 17] is None     # no span is that long: null, not NaN
    dec = strict("decode.json")
    assert dec["dup"]["layers"]["2"]["span"]["est"] == 1.0 and "skipped" in dec["code"] and dec["code"]["n_events"] == [24, 0]
    said = capsys.readouterr().out                           # the size of every split is said, reported or not
    assert "split code: post:prose 24 events, post:code 0 events (not reported: fewer than 5)" in said
    assert "split generic: post:specific 6 events, post:generic 6 events" in said and "post:dup_high 12" in said
    assert "WARNING: 1 cells" in said and "register probe" not in said and "no event has an M_base" not in said
    assert {r["group"] for r in rows} >= {"post:prose", "post:dup_low", "post:dup_high", "post:generic", "post:specific"}
    assert len(list((out / "docs").glob("*.npz"))) == 12
    assert "12 passages in matched pairs; 12 new prompts; the pool has 12 prompts" in said   # all 12 passages are paired
    assert "12 new passages, each as raw text and after 12 prompts" in said and "averaged over 12 prompts" in said
    assert len(read_jsonl(out / "doc_prompts.jsonl")) == 12 and np.load(next((out / "docs").glob("*.npz")))["mean_chat_each"].shape[0] == 12
    r5, r6 = table("rq5.csv"), table("rq6.csv")
    assert {r["comparison"] for r in r5} == {"matched", "all"} and {r["format"] for r in r5} == {"raw"}
    assert all((r["prompt_min"] != "") == (r["context"] == "chat") for r in r5)    # the range over prompts, chat rows only
    assert all(float(r["prompt_min"]) <= float(r["est"]) <= float(r["prompt_max"]) for r in r5 if r["context"] == "chat")
    assert {r["term"] for r in r6 if r["scheme"] == "subset"} == {"wiki vs dclm", "log10_dup", "register"}
    pngs = {f.name for f in out.glob("*.png")}
    assert pngs == {"fig_locked_post.png", "fig_locked_base.png", "fig_locked_post_legal_boilerplate.png", "fig_locked_post_single-author_prose.png",
                    "fig_contrasts.png", "fig_layers.png", "fig_docs.png"} | {
        f"fig_locked_post_{g}.png" for g in ("prose", "dup_low", "dup_high", "generic", "specific")}
    assert all((out / f).stat().st_size > 5000 for f in pngs)
    assert {f.name: f.read_bytes() for f in p1.iterdir()} == before                # Phase 1 tables untouched
    stamp = next((out / "docs").glob("*.npz")).stat().st_mtime_ns
    go("doc_prompts", "doc_signals")                                               # rerun: prompts and cached passages are kept
    assert next((out / "docs").glob("*.npz")).stat().st_mtime_ns == stamp and len(read_jsonl(out / "doc_prompts.jsonl")) == 12
    assert "0 new prompts" in capsys.readouterr().out
    kept = (out / "doc_prompts.jsonl").read_bytes()
    with open(out / "doc_prompts.jsonl", "a") as f:                                # a prompt of a passage that is in no pair now,
        f.write(json.dumps({"cand_id": "gone", "prompt": "Explain item 0."}) + "\n")   # which repeats another one
    go("doc_prompts")
    said = capsys.readouterr().out
    assert "WARNING: 1 prompts in doc_prompts.jsonl are from passages that are in no matched pair" in said
    assert "note: 1 of 13 rows of doc_prompts.jsonl are empty or repeat a prompt" in said and "the pool has 12 prompts" in said
    (out / "doc_prompts.jsonl").write_bytes(kept)
