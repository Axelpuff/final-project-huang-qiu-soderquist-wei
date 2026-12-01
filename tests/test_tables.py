"""Offline tests for negatives, memorization scoring, source parsing and the report."""
from phase1.events import build_negatives, parse_source
from phase1.memtest import emitted_candidates, score
from phase1.report import build_report, matched_pairs
from tests.test_match import WsTok


def tok_text(tok, ids):
    inv = {v: k for k, v in tok.vocab.items()}
    return [inv[i] for i in ids]


def _gen(gid, text, arm="a", pid="p"):
    return {"gen_id": gid, "arm": arm, "prompt_id": pid, "completion": text}


def _span(a, b):
    return {"tok_start": a, "tok_end": b}


def test_negative_prefers_sibling_and_avoids_spans():
    tok = WsTok()
    text = " ".join(f"w{i}" for i in range(60))
    gens = {"g1": _gen("g1", text), "g2": _gen("g2", text.replace("w", "v"))}
    spans = {"g1": {"spans": [_span(20, 30)]}, "g2": {"spans": [_span(15, 25)]}}
    ev = [{"event_id": "e1", "gen_id": "g1", "arm": "a", "prompt_id": "p", "n_tokens": 10, "tok_start": 20}]
    (neg,) = build_negatives(ev, gens, spans, tok)
    assert neg["gen_id"] == "g2" and not neg["same_generation"]
    assert neg["tok_end"] - neg["tok_start"] == 10
    assert neg["tok_end"] <= 15 or neg["tok_start"] >= 25          # outside g2's span
    assert neg["tok_start"] == 25                                   # nearest free window to position 20
    assert neg["text"] == " ".join(f"v{i}" for i in range(25, 35))


def test_negative_falls_back_to_same_generation_and_never_reuses_a_window():
    tok = WsTok()
    gens = {"g1": _gen("g1", " ".join(f"w{i}" for i in range(40)))}
    spans = {"g1": {"spans": [_span(0, 10), _span(10, 20)]}}
    evs = [{"event_id": f"e{i}", "gen_id": "g1", "arm": "a", "prompt_id": "p", "n_tokens": 10, "tok_start": s}
           for i, s in enumerate((0, 10))]
    negs = build_negatives(evs, gens, spans, tok)
    assert [n["same_generation"] for n in negs] == [True, True]
    assert sorted((n["tok_start"], n["tok_end"]) for n in negs) == [(20, 30), (30, 40)]
    # a third event has nowhere left to draw from
    evs.append({**evs[0], "event_id": "e2"})
    assert len(build_negatives(evs, gens, spans, tok)) == 2


def test_memorization_score():
    ref = "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness"
    assert score(" " + ref[:70] + " and then something else", ref, 50)["memorized"]
    assert not score("A completely different continuation that shares nothing with it.", ref, 50)["memorized"]
    # quoting only a later part of the reference is not a continuation
    assert not score(ref[40:], ref, 50)["memorized"]
    assert score("Sure! " + ref, ref, 50)["memorized"]      # preamble tolerated in the instruct format
    # one slip after 50 matching characters: the longest block starts after it, the first one still counts
    slip = score(ref[:50] + "#" + ref[51:], ref, 50)
    assert slip["memorized"] and slip["lcp_chars"] == 50 and slip["lcs_ref_start"] == 51
    assert not score(ref[:30] + "#" + ref[31:60] + " and something else entirely", ref, 50)["memorized"]


def test_passage_and_source_parsing():
    tok = WsTok()
    doc = " ".join(f"d{i}" for i in range(120))
    start = doc.index("d60")
    ev = {"event_id": "e", "source_docs": [{"doc_ix": 7, "doc_len": 120, "subset": "wiki", "url": "",
                                            "snippet": doc, "match_start": start}]}
    mc = {"prefix_tokens": 50, "ref_tokens": 50, "ref_min_tokens": 30, "prefix_min_tokens": 20}
    (c,) = emitted_candidates([ev, ev], tok, mc)                    # second copy is deduplicated
    assert tok_text(tok, c["prefix_ids"]) == [f"d{i}" for i in range(10, 60)]
    assert tok_text(tok, c["ref_ids"]) == [f"d{i}" for i in range(60, 110)]
    ev["source_docs"][0].update(doc_ix=8, match_start=doc.index("d5 "))
    assert emitted_candidates([ev], tok, mc) == []                  # too little preceding context
    meta = ('{"path": "dclm-0469.json.zst", "linenum": 1, "metadata": {"id": "https://a.example.com/x.html", '
            '"metadata": {"url": "https://www.example.com/essay.html"}}}')
    assert parse_source(meta) == {"subset": "dclm", "url": "https://www.example.com/essay.html", "host": "example.com"}
    assert parse_source("")["subset"] == "unknown"
    assert parse_source('{"path": "wiki-0001.json.gz", "metadata": "{}"}')["subset"] == "wiki"
    assert parse_source('{"path": "pes2o/pes2o-0012.json.gz"}')["subset"] == "pes2o"
    from phase1.infgram import _api_doc
    d = _api_doc({"doc_ix": 1, "doc_len": 9, "spans": [["It occurs over two", None], ["stages: light", "0"], [". Then", None]]})
    assert d["text"] == "It occurs over two stages: light. Then" and d["text"][d["match_start"]:].startswith("stages")


def _mem(i, emitted, memorized, dup=5, subset="dclm", doc_len=1000):
    return {"cand_id": str(i), "format": "raw", "emitted": emitted, "memorized": memorized,
            "dup_count": dup, "subset": subset, "doc_len": doc_len}


def test_matched_pairs_and_exit_criterion():
    mem = [_mem(1, True, True), _mem(2, False, True), _mem(3, True, True, dup=5000),
           _mem(4, False, True, subset="wiki"), _mem(5, False, False), _mem(6, True, False)]
    pairs = matched_pairs(mem, "raw")
    assert [(a["cand_id"], b["cand_id"]) for a, b in pairs] == [("1", "2")]
    cfg = {"match": {"L_chars": 50},
           "exit": {"n_min": 1, "long_chars": 100, "n_min_long": 1, "min_per_type": 1, "min_types": 1, "min_pairs": 1}}
    gens = {"g": {"gen_id": "g", "arm": "a"}}
    span = {"char_start": 0, "char_end": 120, "n_chars": 120, "prompt_lcs": 0, "status": "event"}
    rows = [{"gen_id": "g", "n_chars": 480, "n_tokens": 100, "spans": [span]}]
    ev = [{"event_id": "e", "arm": "a", "n_chars": 120}]
    rep = build_report(cfg, gens, rows, ev, [], [{"event_id": "e", "source_type": "quotation"}], mem, {})
    assert rep["overlap"]["a"]["overlap_rate"] == 0.25
    assert rep["memtest"]["raw"] == {"tested": 6, "emitted_tested": 3, "D_mem": 4, "D_mem_and_emit": 2,
                                     "D_mem_not_emit": 2, "matched_pairs": 1}
    assert rep["exit_criterion"]["met"]
    cfg["exit"]["min_pairs"] = 2
    assert not build_report(cfg, gens, rows, ev, [], [], mem, {})["exit_criterion"]["met"]


def test_match_order_and_limit(tmp_path):
    from phase1.events import match_rank, run_matching

    class NoCorpus:
        def suffix_len(self, ids): return 0
        def count(self, ids): return 0

    order = ["post:encyclopedia", "base:*", "post:wildchat"]
    gens = [{"gen_id": f"g{i}", "arm": a, "type": t, "prompt": "p", "completion": "a b c"}
            for i, (a, t) in enumerate([("post", "wildchat"), ("post", "sop"), ("base", "tutorial"),
                                        ("post", "encyclopedia"), ("post", "encyclopedia")])]
    assert [match_rank(g, order) for g in gens] == [2, 3, 1, 0, 0]
    cfg = {"match": {"stride": 12, "tau": 8, "threads": 1, "order": order}}
    path = tmp_path / "spans.jsonl"
    assert run_matching(cfg, gens, NoCorpus(), WsTok(), path, limit=3) == 3
    assert run_matching(cfg, gens, NoCorpus(), WsTok(), path, limit=3) == 2      # resumes with the rest
    assert run_matching(cfg, gens, NoCorpus(), WsTok(), path) == 0
    from phase1.common import read_jsonl
    assert [r["gen_id"] for r in read_jsonl(path)] == ["g3", "g4", "g2", "g0", "g1"]


def test_files_survive_a_kill_mid_write(tmp_path):
    from phase1.common import JsonlAppender, read_jsonl
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n{"a": 2')                       # second row cut short
    assert read_jsonl(path) == [{"a": 1}]
    w = JsonlAppender(path)
    w.write({"a": 3})
    w.close()
    assert read_jsonl(path) == [{"a": 1}, {"a": 3}]
