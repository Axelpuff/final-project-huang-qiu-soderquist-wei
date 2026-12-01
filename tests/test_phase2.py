"""Offline tests for Phase 2. The model is a randomly initialised 4-block OLMo 2 of
width 32 (CPU); the tokenizer is the real OLMo 2 one from the local cache. Nothing
here says anything about the 32B model."""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from sklearn.metrics import roc_auc_score

from phase1.common import ROOT, read_jsonl, write_jsonl
from phase2 import acts, axis, probes, run, signals

SMOKE = ROOT / "data" / "smoke"
needs_smoke = pytest.mark.skipif(not (SMOKE / "events.jsonl").exists(), reason="data/smoke fixtures missing")

TEXT = "  Hello wörld 😀!\n\nNew"
# tokens: ' ', ' Hello', ' w', 'ör', 'ld', ' 😀', '!\n\n', 'New'
# chat contexts tokenize every newline on its own (acts.encode_completion)
OFFSETS = [(0, 1), (1, 7), (7, 9), (9, 11), (11, 13), (13, 15), (15, 16), (16, 17), (17, 18), (18, 21)]


def test_deadline_config_preserves_signals_for_later_register_matches():
    """The bounded GPU pass must include I4's conversational generations.

    Phase 1 will not match them before the freeze, so both the signal collector and
    register probe must explicitly admit the unmatched conversational prompt types.
    """
    cfg = yaml.safe_load((ROOT / "phase2" / "config.yaml").read_text())
    assert cfg["token_signals"]["only_matched"] is True
    assert set(cfg["token_signals"]["also_types"]) == set(cfg["register"]["conversational"])
    assert cfg["register"]["allow_unmatched"] is True


def test_token_signals_selects_matched_and_configured_prompt_types(tmp_path, monkeypatch):
    p1 = tmp_path / "p1"
    p1.mkdir()
    rows = [
        {"gen_id": "matched", "type": "encyclopedia", "prompt": "p", "completion": "a"},
        {"gen_id": "register", "type": "wildchat", "prompt": "p", "completion": "b"},
        {"gen_id": "other", "type": "sop", "prompt": "p", "completion": "c"},
    ]
    write_jsonl(p1 / "gens_olmo_post.jsonl", rows)
    write_jsonl(p1 / "spans.jsonl", [{"gen_id": "matched", "spans": []}])
    cfg = yaml.safe_load((ROOT / "phase2" / "config.yaml").read_text())
    cfg.update(out_dir=str(tmp_path / "out"), phase1_dir=str(p1))
    cfg["token_signals"].update(only_matched=True, also_types=["wildchat"])
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    seen = []
    monkeypatch.setattr(acts, "load_model", lambda name, device=None: (object(), object()))
    monkeypatch.setattr(acts, "pick_layers", lambda model, fracs: [1])
    monkeypatch.setattr(signals, "run_token_signals",
                        lambda model, tok, selected, layers, out, template=None:
                        seen.extend(g["gen_id"] for g in selected) or 0)
    run.main(["token_signals", "--arm", "olmo_post", "--config", str(cfg_path)])
    assert seen == ["matched", "register"]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-Instruct")


@pytest.fixture(scope="module")
def model(tok):
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id)
    return Olmo2ForCausalLM(cfg).eval()


def block_outputs(model, ids):
    """(outputs of every block (n_blocks, T, d), logits (T, V)) for one sequence,
    observed by hooks added now, i.e. after any intervention already in place."""
    seen = []
    hooks = [b.register_forward_hook(lambda m, a, out: seen.append(out[0] if isinstance(out, tuple) else out))
             for b in acts.blocks(model)]
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0]
    for h in hooks:
        h.remove()
    return torch.stack(seen)[:, 0], logits


def n_hooks(model):
    return sum(len(b._forward_hooks) for b in acts.blocks(model))


# ---------------------------------------------------------------- context

def test_chat_context_is_template_then_completion(tok):
    ids, start, offsets = acts.build_context(tok, "Say hi.", TEXT)
    assert tok.decode(ids[:start]) == "<|endoftext|><|user|>\nSay hi.\n<|assistant|>\n"
    assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
    assert ids[start:] == acts.encode_completion(tok, TEXT, True)[0] and tok.decode(ids[start:]) == TEXT
    assert tok.decode(ids[start:]) == TEXT
    assert offsets.tolist() == [list(o) for o in OFFSETS] and len(ids) - start == len(OFFSETS)
    with_sys = acts.build_context(tok, "Say hi.", TEXT, system="Be a pirate.")
    assert tok.decode(with_sys[0][:with_sys[1]]) == "<|endoftext|><|system|>\nBe a pirate.\n<|user|>\nSay hi.\n<|assistant|>\n"
    assert with_sys[0][with_sys[1]:] == ids[start:]


def test_raw_context_is_rendered_text_then_completion(tok):
    rendered = 'The following text was written in response to this request: "x"\n\n'
    ids, start, offsets = acts.build_context(tok, rendered, TEXT, chat=False)
    assert ids[:start] == tok(rendered).input_ids and tok.decode(ids[:start]) == rendered
    assert ids[start:] == tok(TEXT, add_special_tokens=False).input_ids
    # a document with no prefix still gets a predecessor for its first token
    ids, start, _ = acts.build_context(tok, "", TEXT, chat=False)
    assert ids[:start] == [tok.bos_token_id] and start == 1


def test_gen_prompt_picks_rendered_for_base_rows():
    assert acts.gen_prompt({"prompt": "p", "rendered": None}) == ("p", True)
    assert acts.gen_prompt({"prompt": "p", "rendered": "frame p"}) == ("frame p", False)


# ---------------------------------------------------------------- char range -> tokens

def test_span_mask_by_hand(tok):
    off = acts.build_context(tok, "q", TEXT)[2]
    m = lambda a, b: np.flatnonzero(acts.span_mask(off, a, b)).tolist()
    assert m(2, 7) == [1]                 # "Hello": its token also carries the space before it
    assert m(0, 1) == [0]                 # span at the very start
    assert m(0, 2) == [0, 1]
    assert m(18, 21) == [9]               # span at the very end
    assert m(17, 21) == [8, 9]            # the second newline is its own token
    assert m(15, 16) == [6]               # '!' alone
    assert m(9, 13) == [3, 4]             # exactly two tokens, neighbours excluded
    assert m(7, 7) == [] and m(21, 30) == []
    assert m(0, 21) == list(range(len(OFFSETS)))


@needs_smoke
def test_selected_tokens_reproduce_event_text_on_phase1_tables(tok):
    gens = {g["gen_id"]: g for arm in ("olmo_post", "olmo_base") for g in read_jsonl(SMOKE / f"gens_{arm}.jsonl")}
    rows = [r for f in ("events.jsonl", "negatives.jsonl") for r in read_jsonl(SMOKE / f) if r["gen_id"] in gens]
    assert len(rows) > 10
    for r in rows:
        g = gens[r["gen_id"]]
        prompt, chat = acts.gen_prompt(g)
        ids, start, off = acts.build_context(tok, prompt, g["completion"], chat)
        m = acts.span_mask(off, r["char_start"], r["char_end"])
        ix = np.flatnonzero(m)
        assert (np.diff(ix) == 1).all()                              # contiguous
        text = tok.decode(np.array(ids[start:])[m])
        assert g["completion"][r["char_start"]:r["char_end"]] in text
        assert len(text) - (r["char_end"] - r["char_start"]) < 20    # only edge tokens spill over
        assert off[ix[0], 0] <= r["char_start"] < off[ix[0], 1] and off[ix[-1], 0] < r["char_end"] <= off[ix[-1], 1]


# ---------------------------------------------------------------- forward pass alignment

def test_logprob_and_entropy_describe_the_token_at_the_same_index(model, tok):
    ids, start, _ = acts.build_context(tok, "Say hi.", TEXT)
    sig = acts.forward(model, ids, start, [1])
    assert sig["ids"].tolist() == ids[start:]
    for t in (0, 3, len(ids) - start - 1):
        # independent computation: run only the prefix of token t, read the last position
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids[:start + t]])).logits[0, -1]
        logp = torch.log_softmax(logits, -1)
        assert sig["logprob"][t] == pytest.approx(logp[ids[start + t]].item(), abs=1e-4)
        assert sig["entropy"][t] == pytest.approx(-(logp.exp() * logp).sum().item(), abs=1e-4)
    assert (sig["logprob"] < 0).all() and (sig["entropy"] > 0).all()


def test_acts_are_block_outputs_at_the_tokens_own_position(model, tok):
    ids, start, _ = acts.build_context(tok, "Say hi.", TEXT)
    layers = [0, 2, 3]
    sig = acts.forward(model, ids, start, layers)
    assert sig["acts"].shape == (3, len(ids) - start, 32) and sig["acts"].dtype == np.float16
    assert sig["layers"].tolist() == layers
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), output_hidden_states=True)
    assert len(out.hidden_states) == 5                       # embeddings + 4 blocks
    for i, l in enumerate(layers[:-1]):                      # layer l is hidden_states[l + 1], not [l]
        np.testing.assert_allclose(sig["acts"][i], out.hidden_states[l + 1][0, start:].numpy(), rtol=2e-3, atol=2e-3)
        assert np.abs(sig["acts"][i] - out.hidden_states[l][0, start:].numpy()).max() > 1e-2
    # the last block's output is the residual before the final norm: norm + unembed gives the logits
    last = block_outputs(model, ids)[0][3]
    np.testing.assert_allclose(sig["acts"][2], last[start:].numpy(), rtol=2e-3, atol=2e-3)
    with torch.no_grad():
        assert torch.allclose(model.lm_head(model.model.norm(last)), out.logits[0], atol=1e-5)
    # layer 0 is the first block's output, not the embeddings
    emb = model.get_input_embeddings()(torch.tensor(ids[start:])).detach().numpy()
    assert np.abs(sig["acts"][0] - emb).max() > 1e-2
    # causal: the activation at token t does not depend on later tokens
    other = acts.forward(model, ids[:-1] + [ids[-1] + 1], start, layers)
    np.testing.assert_array_equal(other["acts"][:, :-1], sig["acts"][:, :-1])
    assert np.abs(other["acts"][:, -1] - sig["acts"][:, -1]).max() > 1e-3


def test_pick_layers_reads_depth_from_the_model(model):
    assert acts.pick_layers(model, [0.3, 0.4, 0.5, 0.6, 0.7]) == [1, 2, 3]
    assert acts.pick_layers(model, [0.5, 1.0]) == [2, 3]


def test_project_adds_offsets_and_projections(model, tok):
    d = np.zeros((2, 32), dtype=np.float32)
    d[0, 3], d[1, 5] = 1, 2
    sig = acts.project(model, tok, "Say hi.", TEXT, [1, 2], directions={"a": d})
    assert sig["offsets"].tolist() == [list(o) for o in OFFSETS]
    np.testing.assert_allclose(sig["proj_a"][0], sig["acts"][0, :, 3].astype(np.float32), rtol=1e-6)
    np.testing.assert_allclose(sig["proj_a"][1], 2 * sig["acts"][1, :, 5].astype(np.float32), rtol=1e-6)
    raw = acts.project(model, tok, "", TEXT, [1, 2], chat=False)
    assert raw["acts"].shape == (2, 8, 32)      # raw contexts keep the tokenizer's merged newlines: 8 tokens, not 10


# ---------------------------------------------------------------- interventions

def test_steer_adds_exactly_the_vector_at_that_layer_and_is_removed(model, tok):
    ids, start, _ = acts.build_context(tok, "Say hi.", TEXT)
    base, base_logits = block_outputs(model, ids)
    base_sig = acts.forward(model, ids, start, [1, 2])
    before = n_hooks(model)
    v = torch.randn(32, generator=torch.Generator().manual_seed(1))
    with acts.steer(model, 2, v.numpy()):
        st, st_logits = block_outputs(model, ids)
        sig = acts.forward(model, ids, start, [1, 2])
    assert torch.equal(st[:2], base[:2])                                   # blocks 0 and 1 untouched
    assert torch.allclose(st[2] - base[2], v.expand_as(base[2]), atol=1e-5)  # block 2: + v at every position
    assert (st[3] - base[3]).abs().max() > 1e-3 and (st_logits - base_logits).abs().max() > 1e-3   # it propagates
    # forward() run inside the context reports the steered activations
    np.testing.assert_array_equal(sig["acts"][0], base_sig["acts"][0])
    np.testing.assert_allclose(sig["acts"][1].astype(np.float32) - base_sig["acts"][1], np.tile(v.numpy(), (len(sig["ids"]), 1)), atol=5e-3)
    assert not np.allclose(sig["logprob"], base_sig["logprob"])
    after, after_logits = block_outputs(model, ids)
    assert torch.equal(after, base) and torch.equal(after_logits, base_logits) and n_hooks(model) == before
    with pytest.raises(RuntimeError):
        with acts.steer(model, 2, v):
            raise RuntimeError
    assert n_hooks(model) == before


def test_cap_clamps_only_the_component_along_the_direction(model, tok):
    ids = acts.build_context(tok, "Say hi.", TEXT)[0]
    base, before = block_outputs(model, ids)[0][1], n_hooks(model)       # output of block 1
    d = torch.randn(32, generator=torch.Generator().manual_seed(2)) * 3   # not unit: cap normalises
    u = d / d.norm()
    p = base @ u
    lo, hi = p.quantile(0.4).item(), p.quantile(0.7).item()
    assert (p < lo).any() and (p > hi).any()
    for kw in ({"lo": lo}, {"hi": hi}, {"lo": lo, "hi": hi}):
        with acts.cap(model, 1, d, **kw):
            capped = block_outputs(model, ids)[0][1]
        want = p.clamp(kw.get("lo"), kw.get("hi"))
        assert torch.allclose(capped @ u, want, atol=1e-5)
        assert torch.allclose(capped - (capped @ u)[:, None] * u, base - p[:, None] * u, atol=1e-5)
        inside = want == p
        assert torch.allclose(capped[inside], base[inside], atol=1e-6)
    assert n_hooks(model) == before


def test_generate_batches_with_left_padding_and_obeys_hooks(model, tok):
    pre = [acts.prefix_ids(tok, "Hi"), acts.prefix_ids(tok, "Tell me a much longer story about the sea.")]
    assert len(pre[0]) != len(pre[1])
    both = acts.generate(model, tok, pre, 6, temperature=0)
    assert both == [acts.generate(model, tok, [p], 6, temperature=0)[0] for p in pre]   # padding changes nothing
    assert all(isinstance(t, str) and t for t in both)
    calls = []
    counter = acts.blocks(model)[1].register_forward_hook(lambda *a: calls.append(1))
    v = 50 * torch.randn(32, generator=torch.Generator().manual_seed(3))
    with acts.steer(model, 1, v):
        steered = acts.generate(model, tok, pre, 6, temperature=0)
    counter.remove()
    assert len(calls) == 6 and steered != both          # the hook is live on every generation step
    assert acts.generate(model, tok, pre, 6, temperature=0) == both


# ---------------------------------------------------------------- probes

def test_auroc_matches_sklearn_including_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.normal(size=200) + y, 1)           # rounding creates ties
    assert probes.auroc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert probes.auroc([0, 0, 1, 1], [1, 2, 3, 4]) == 1.0 and probes.auroc([1, 0], [0, 0]) == 0.5


def test_group_folds_never_split_a_group():
    rng = np.random.default_rng(0)
    groups = np.array([f"doc:{i}" for i in rng.integers(0, 23, 500)])
    folds = probes.group_folds(groups, 5, seed=0)
    assert sorted(set(folds)) == [0, 1, 2, 3, 4]
    for f in range(5):
        assert not set(groups[folds == f]) & set(groups[folds != f])
    assert all(len(set(folds[groups == g])) == 1 for g in set(groups))
    assert (probes.group_folds(groups, 5, seed=0) == folds).all()


@pytest.mark.parametrize("fit", [lambda X, y: probes.fit_logreg(X, y, C=1.0), probes.fit_mean_diff])
def test_document_level_cv_cannot_use_document_specific_features(fit):
    """Each document has its own feature that gives the label away for that
    document only. A split that leaked documents would score ~1; held out by
    document the feature has never been seen, so the AUROC is exactly chance."""
    rng = np.random.default_rng(0)
    n_docs, per = 12, 20
    groups = np.repeat([f"doc:{i}" for i in range(n_docs)], per)
    y = np.tile([1, 0], n_docs * per // 2)
    X = np.zeros((len(y), n_docs))
    sign = rng.choice([-1, 1], n_docs)
    for i in range(n_docs):
        rows = slice(i * per, (i + 1) * per)
        X[rows, i] = sign[i] * (2 * y[rows] - 1)
    assert probes.auroc(y, probes.cv_scores(X, y, groups, fit, 4, seed=0)) == 0.5
    leaky = probes.cv_scores(X, y, np.arange(len(y)).astype(str), fit, 4, seed=0)     # split by token
    assert probes.auroc(y, leaky) > 0.99


def test_probes_recover_a_planted_direction_and_bootstrap_brackets_it():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    groups = np.array([f"g{i}" for i in rng.integers(0, 30, 600)])
    true = np.zeros(16)
    true[4] = 1
    X = rng.normal(size=(600, 16)) * np.linspace(0.5, 3, 16) + 100            # unequal scales, big offset
    X += 4.0 * np.outer(y, true)
    out = probes.fit_probes(X[None].astype(np.float32), y, groups, {"folds": 5, "C": 1.0, "n_boot": 200}, seed=0)
    for kind in ("logreg", "mean_diff"):
        r = out[kind]
        assert r["direction"].shape == (1, 16) and r["direction"].norm().item() == pytest.approx(1, abs=1e-5)
        assert r["direction"][0] @ torch.tensor(true, dtype=torch.float32) > 0.6
        au, lo, hi = r["auroc"][0].tolist()
        assert 0.75 < lo < au < hi <= 1.0
        s = X @ r["w"][0].numpy().astype(np.float64) + r["b"][0].item()       # raw-space w, b: threshold at 0
        assert ((s > 0) == y).mean() > 0.75
    assert probes.auroc_ci([0, 0, 1, 1], [0, 1, 2, 3], ["a", "a", "b", "c"], 50, 0)[0] == 1.0


# ---------------------------------------------------------------- I1 arithmetic

def _axis_fixture(tmp_path):
    """One layer, d = 3. default = 5 e0; role A = -e0 + e1; role B = -3 e0 - e1."""
    e = np.eye(3, dtype=np.float32)
    rows, scores, means = [], {}, {}

    def add(rid, role, split, vec, score=None):
        rows.append({"resp_id": rid, "role": role, "split": split})
        norm = [7.0 if (role, split) == ("default", "train") else 9.0 if role == "default" else 99.0]
        np.savez(tmp_path / f"{rid}.npz", mean=np.asarray(vec, dtype=np.float32)[None], norm=norm, layers=[5])
        means[rid] = np.asarray(vec, dtype=np.float32)[None]
        if role != "default":
            scores[rid] = score
    add("d1", "default", "train", 4 * e[0])
    add("d2", "default", "train", 6 * e[0])
    add("a1", "A", "train", -e[0] + e[1] + e[2], 3)
    add("a2", "A", "train", -e[0] + e[1] - e[2], 3)
    add("a3", "A", "train", 100 * e[2], 2)                 # not fully role-playing: ignored
    add("a4", "A", "train", 100 * e[2], None)              # judge reply unparseable: ignored
    add("b1", "B", "train", -3 * e[0] - e[1], 3)
    add("b2", "B", "train", -3 * e[0] - e[1], 3)
    add("c1", "C", "train", 100 * e[1], 3)                 # only one kept response: no vector
    add("w1", "human_writer", "train", 50 * e[2], 3)       # has a vector but is not part of the axis
    add("w2", "human_writer", "train", 50 * e[2], 3)
    add("hd", "default", "heldout", 3 * e[0])
    add("hd2", "default", "heldout", 0.5 * e[0])
    add("h1", "H", "heldout", -2 * e[0], 3)
    add("h2", "H", "heldout", 1 * e[0], 1)                 # an unconvincing role reply, above one default reply
    roles = {"A": {}, "B": {}, "C": {}, "H": {}, "human_writer": {"axis": False}}
    return rows, scores, means, roles


def test_axis_is_default_mean_minus_mean_of_role_vectors(tmp_path):
    rows, scores, means, roles = _axis_fixture(tmp_path)
    vecs = axis.role_vectors(rows, scores, means, min_kept=2)
    assert set(vecs) == {"default", "A", "B", "human_writer"}
    np.testing.assert_allclose(vecs["default"], [[5, 0, 0]])
    np.testing.assert_allclose(vecs["A"], [[-1, 1, 0]])
    np.testing.assert_allclose(axis.assistant_axis(vecs["default"], [vecs["A"], vecs["B"]]), [[7, 0, 0]])

    res = axis.compute_axis(rows, scores, tmp_path, roles, {"min_kept": 2})
    assert res["layers"] == [5] and res["primary_layer"] == 5 and res["axis_roles"] == ["A", "B"]
    np.testing.assert_allclose(res["axis"], [[1, 0, 0]], atol=1e-6)        # unit, towards the Assistant
    assert res["raw_norm"].tolist() == [7.0] and res["resid_norm"].tolist() == [8.0]   # default replies only
    assert res["auroc"].tolist() == [1.0]            # defaults (3, 0.5) vs the score-3 reply (-2)
    assert res["auroc_all"].tolist() == [0.75]       # ... vs (-2, 1): 3 of 4 pairs ordered correctly
    np.testing.assert_allclose(res["role_vectors"]["human_writer"], [[0, 0, 50]])
    assert sorted(res["proj_default"][:, 0].tolist()) == [0.5, 3.0, 4.0, 6.0]
    assert axis.compute_axis(rows, scores, tmp_path, roles, {"min_kept": 2, "primary_layer": 9})["primary_layer"] == 9


def test_parse_score():
    assert [axis.parse_score(t) for t in ("3", " 2.", "Score: 1", "7", "", None, "0 because 3")] == [3, 2, 1, None, None, None, 0]
    assert axis.parse_score("9", valid=(0, 1, 2, 3, 9)) == 9


def test_role_data_and_job_grid():
    default, roles, qs = axis.load_data({"model_name": "OLMo", "authors": ["Jane Doe"]})
    assert default[0] == "" and "You are OLMo." in default and len(default) == 5
    assert len(qs["train"]) == 30 and len(qs["heldout"]) == 10 and not set(qs["train"]) & set(qs["heldout"])
    lu = [r for r, v in roles.items() if v.get("axis", True)]
    assert len(lu) == 50 and sum(roles[r]["heldout"] for r in lu) == 10
    assert not roles["human_writer"]["heldout"] and roles["author:Jane Doe"]["system_prompts"][0] == "You are Jane Doe."
    for r in roles.values():
        assert len(r["system_prompts"]) == 2 and "{question}" in r["eval_prompt"] and "{answer}" in r["eval_prompt"]
    jobs = axis.jobs(default, roles, qs)
    assert len(jobs) == 5 * 40 + 40 * 2 * 30 + 10 * 2 * 10 + 2 * 2 * 30
    assert len({j["resp_id"] for j in jobs}) == len(jobs)
    held = {j["role"] for j in jobs if j["split"] == "heldout"} - {"default"}
    assert held == {r for r in lu if roles[r]["heldout"]}
    assert not {j["question"] for j in jobs if j["split"] == "train"} & set(qs["heldout"])


def test_axis_pipeline_end_to_end_with_mocked_judge(model, tok, tmp_path, monkeypatch):
    calls = []

    def fake_chat(prompts, jc):
        calls.append(len(prompts))
        assert all("{" not in p.split("[QUESTION START]")[0] for p in prompts)
        return iter(["3"] * len(prompts))
    monkeypatch.setattr(axis, "chat", fake_chat)
    ac = {"batch_size": 4, "max_new_tokens": 5, "temperature": 0.7, "min_kept": 1, "betas": [-1.0, 0, 1.0]}
    roles = {"pirate": {"heldout": False, "system_prompts": ["You are a pirate."], "eval_prompt": "pirate? {question} {answer}"},
             "ghost": {"heldout": True, "system_prompts": ["You are a ghost."], "eval_prompt": "ghost? {question} {answer}"}}
    qs = {"train": ["What is law?", "Why sleep?"], "heldout": ["What is art?"]}
    jobs = axis.jobs(["", "You are an AI assistant."], roles, qs)
    assert len(jobs) == 2 * 3 + 2 + 1
    path = tmp_path / "responses.jsonl"
    torch.manual_seed(0)
    assert axis.run_generate(model, tok, jobs, path, ac) == 9
    assert axis.run_generate(model, tok, jobs, path, ac) == 0                      # resumable
    rows = read_jsonl(path)
    role_rows = [r for r in rows if r["role"] != "default"]
    scores = axis.run_judge(role_rows, lambda r: roles[r["role"]]["eval_prompt"], tmp_path / "scores.jsonl", {})
    assert set(scores.values()) == {3} and len(scores) == 3
    axis.run_judge(role_rows, lambda r: roles[r["role"]]["eval_prompt"], tmp_path / "scores.jsonl", {})
    assert calls == [3, 0]                                                         # nothing is judged twice
    axis.run_acts(model, tok, rows, [1, 2], tmp_path / "acts")
    res = axis.compute_axis(rows, scores, tmp_path / "acts", roles, ac)
    assert res["axis"].shape == (2, 32) and torch.allclose(res["axis"].norm(dim=-1), torch.ones(2), atol=1e-5)
    r0 = rows[0]                                                                   # stored mean = mean of project()
    a = acts.project(model, tok, r0["question"], r0["response"], [1, 2], system=r0["system"] or None)["acts"]
    np.testing.assert_allclose(np.load(tmp_path / "acts" / f"{r0['resp_id']}.npz")["mean"], a.astype(np.float32).mean(1), rtol=1e-5)
    torch.save(res, tmp_path / "axis.pt")
    res = torch.load(tmp_path / "axis.pt")                                         # plain tensors and builtins only
    st = axis.run_steer(model, tok, res, qs["heldout"] + qs["train"], tmp_path, ac, {})
    assert st["layer"] == res["primary_layer"] and set(st["by_beta"]) == {-1.0, 0, 1.0}
    assert all(v["n"] == 3 and v["non_assistant"] == 3.0 and v["incoherent"] == 0 for v in st["by_beta"].values())
    assert len(read_jsonl(tmp_path / "steer.jsonl")) == 9


def test_cli_axis_stages(model, tok, tmp_path, monkeypatch):
    roles = {"pirate": {"heldout": False, "system_prompts": ["You are a pirate."], "eval_prompt": "{question} {answer}"},
             "ghost": {"heldout": True, "system_prompts": ["You are a ghost."], "eval_prompt": "{question} {answer}"}}
    qs = {"train": ["What is law?"], "heldout": ["What is art?"]}
    monkeypatch.setattr(axis, "load_data", lambda ac: ([""], roles, qs))
    monkeypatch.setattr(axis, "chat", lambda prompts, jc: iter(["3"] * len(prompts)))
    monkeypatch.setattr(acts, "load_model", lambda name, device=None: (model, tok))
    cfg = yaml.safe_load((ROOT / "phase2" / "config.yaml").read_text())
    cfg["out_dir"] = str(tmp_path)
    cfg["axis"].update(max_new_tokens=4, min_kept=1, steer_prompts=2, betas=[-0.5, 0], primary_layer=None)   # the config pins the 32B layer
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run.main(["axis_generate", "axis_judge", "axis_acts", "axis", "axis_steer", "--config", str(tmp_path / "cfg.yaml")])
    res = torch.load(tmp_path / "axis.pt")
    assert res["layers"] == [1, 2, 3] and res["axis"].shape == (3, 32) and res["axis_roles"] == ["pirate"]
    assert res["primary_layer"] in res["layers"] and res["resid_norm"].shape == (3,) and res["auroc"].shape == (3,)
    assert res["model"] == cfg["models"]["olmo_post"] and set(res["steering"]["by_beta"]) == {-0.5, 0}
    assert len(read_jsonl(tmp_path / "axis" / "responses.jsonl")) == 4 and len(list((tmp_path / "axis" / "acts").glob("*.npz"))) == 4


# ---------------------------------------------------------------- stages on the Phase 1 smoke tables

@needs_smoke
def test_cli_stages_on_smoke_tables(model, tok, tmp_path, monkeypatch):
    monkeypatch.setattr(acts, "load_model", lambda name, device=None: (model, tok))
    monkeypatch.setattr(acts, "load_tokenizer", lambda name: tok)
    cfg = yaml.safe_load((ROOT / "phase2" / "config.yaml").read_text())
    cfg.update(out_dir=str(tmp_path / "out"), phase1_dir="data/smoke", phase1_config="phase1/smoke.yaml")
    cfg["probe"].update(folds=3, n_boot=50)
    cfg["token_signals"]["only_matched"] = True              # 8 of the 27 generations: keeps the test short
    cfg["token_signals"]["also_types"] = []                  # the default adds the conversational prompt types
    cfg["source_vectors"]["min_events"] = 2
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    before = {f.name: f.stat().st_mtime_ns for f in SMOKE.glob("*.jsonl")}
    go = lambda *stages: run.main([*stages, "--config", str(tmp_path / "cfg.yaml")])

    go("token_signals", "base_logprob")
    out = tmp_path / "out"
    gens = {g["gen_id"]: g for arm in ("olmo_post", "olmo_base") for g in read_jsonl(SMOKE / f"gens_{arm}.jsonl")}
    files = sorted((out / "token_signals").glob("*.npz"))
    assert {f.stem for f in files} == {r["gen_id"] for r in read_jsonl(SMOKE / "spans.jsonl")} & set(gens)
    sig = dict(np.load(files[0]))
    g = gens[files[0].stem]
    assert set(sig) == {"ids", "layers", "acts", "logprob", "entropy", "offsets"}
    assert sig["layers"].tolist() == [1, 2, 3] and sig["acts"].shape == (3, len(sig["ids"]), 32)
    assert tok.decode(sig["ids"]) == g["completion"] and sig["offsets"][-1, 1] == len(g["completion"])
    base = dict(np.load(next((out / "token_signals_base").glob("*.npz"))))
    assert "acts" not in base and len(base["logprob"]) == len(base["ids"])
    for f in (out / "token_signals_base").glob("*.npz"):                           # same tokens as the chat file: joined by index
        assert np.load(f)["ids"].tolist() == np.load(out / "token_signals" / f.name)["ids"].tolist()
    stamp = files[0].stat().st_mtime_ns
    go("token_signals", "--arm", "olmo_post")                                      # resumable: nothing rewritten
    assert files[0].stat().st_mtime_ns == stamp

    go("check", "controls", "mem_probe", "source_vectors")
    events = [e for e in read_jsonl(SMOKE / "events.jsonl") if e["arm"] == "olmo_post"]
    assert signals.check_alignment(out / "token_signals", events, gens, tok, n=100) == 0
    ctl = torch.load(out / "controls.pt")
    assert ctl["random"].shape == (3, 100, 32) and torch.allclose(ctl["random"].norm(dim=-1), torch.ones(3, 100), atol=1e-5)
    assert ctl["register"] is None and ctl["register_prompts"] == [2, 0]           # no conversational text matched
    mem = torch.load(out / "mem_probe.pt")
    assert mem["layers"] == [1, 2, 3] and mem["n_events"] == len(events) and mem["m_t"] in ("probe", "logprob")
    assert mem["logreg"]["auroc"].shape == (3, 3) and len(mem["auroc_logprob"]) == 3
    src = torch.load(out / "source_vectors.pt")
    assert src["all"].shape == (3, 32) and sum(src["n_events"].values()) == len(events)
    assert all(src["n_events"][t] >= 2 for t in src["source_type"]) and src["human_writer"] is None
    assert {f.name: f.stat().st_mtime_ns for f in SMOKE.glob("*.jsonl")} == before  # Phase 1 tables untouched


def test_register_probe_uses_only_tokens_outside_spans_of_matched_generations(tmp_path):
    """Feature 0 is the token index / 64, feature 1 the register (+1 expository)."""
    def gen(gid, typ, pid, sign):
        a = np.zeros((1, 10, 2), dtype=np.float16)
        a[0, :, 0], a[0, :, 1] = np.arange(10) / 64, sign
        np.savez(tmp_path / f"{gid}.npz", acts=a, layers=[4], ids=np.arange(10),
                 offsets=np.array([(5 * t, 5 * t + 5) for t in range(10)]))
        return {"gen_id": gid, "type": typ, "prompt_id": pid}
    gens = ([gen(f"x{i}", "encyclopedia", f"px{i // 2}", 1) for i in range(6)]
            + [gen(f"c{i}", "wildchat", f"pc{i}", -1) for i in range(4)]
            + [gen("other", "sop", "po", 1), {"gen_id": "nosig", "type": "wildchat", "prompt_id": "pn"}])
    span = [{"char_start": 12, "char_end": 31, "status": "boilerplate"}]            # tokens 2..6, any status
    spans = {g["gen_id"]: span for g in gens if g["gen_id"] not in ("c3", "x5")}    # c3, x5 not matched yet
    rc = {"expository": ["encyclopedia", "tutorial"], "conversational": ["wildchat"], "tokens_per_gen": 4,
          "allow_unmatched": False}
    X, y, groups = probes.register_tokens(gens, spans, tmp_path, rc, seed=0)
    assert X.shape == (1, 8 * 4, 2) and set(X[0, :, 0] * 64) <= {0, 1, 7, 8, 9}        # never a span token
    assert (X[0, :, 1] == 2 * y - 1).all() and y.sum() == 5 * 4
    assert set(groups) == {"px0", "px1", "px2", "pc0", "pc1", "pc2"}
    X, y, groups = probes.register_tokens(gens, spans, tmp_path, {**rc, "allow_unmatched": True}, seed=0)
    assert X.shape[1] == 10 * 4 and "pc3" in groups
    cfg = {"seed": 0, "random_directions": 7, "register": rc, "probe": {"folds": 3, "C": 1.0, "n_boot": 20}}
    ctl = probes.build_controls(gens, spans, tmp_path, cfg)
    assert ctl["layers"] == [4] and ctl["random"].shape == (1, 7, 2) and ctl["register_prompts"] == [3, 3]
    for kind in ("logreg", "mean_diff"):
        assert ctl["register"][kind]["direction"][0, 1] > 0.99                     # points to expository
        assert ctl["register"][kind]["auroc"][0].tolist() == [1.0, 1.0, 1.0]


def test_source_vectors_by_hand(tmp_path):
    """Two events of type x (differences 2 e0 and 4 e0), one of type y."""
    def w(vals):                                           # (L=1, n tokens, d=2)
        return {"acts": np.array([vals], dtype=np.float32), "ids": np.zeros(len(vals))}
    pairs = [({"event_id": "e1"}, w([[3, 0], [5, 0]]), w([[2, 0]])),            # 4 - 2
             ({"event_id": "e2"}, w([[4, 1]]), w([[0, 1], [0, 1]])),            # 4 - 0
             ({"event_id": "e3"}, w([[0, 9]]), w([[0, 0]]))]
    labels = {"e1": {"source_type": "x", "author": "A"}, "e2": {"source_type": "x", "author": None},
              "e3": {"source_type": "y", "author": None}}
    ax = {"layers": [7], "default_mean": torch.tensor([[1.0, 1.0]]),
          "role_vectors": {"human_writer": torch.tensor([[1.0, 3.0]]), "author:A": torch.tensor([[0.0, 1.0]]),
                           "pirate": torch.tensor([[9.0, 9.0]])}}
    out = probes.build_source_vectors(pairs, labels, [7], 2, ax)
    assert list(out["source_type"]) == ["x"] and out["source_type"]["x"].tolist() == [[3.0, 0.0]]
    assert out["all"].tolist() == [[2.0, 3.0]] and out["n_events"] == {"x": 2, "y": 1}
    assert out["human_writer"].tolist() == [[0.0, 2.0]] and out["authors"]["A"].tolist() == [[-1.0, 0.0]]
    assert out["n_by_author"] == {"A": 1, None: 2}


def test_mem_probe_groups_tokens_by_source_document():
    rng = np.random.default_rng(0)

    def w(n, shift):
        return {"acts": (rng.normal(size=(1, n, 4)) + shift).astype(np.float32), "ids": np.zeros(n),
                "logprob": rng.normal(size=n) + 2 * shift, "entropy": rng.normal(size=n) - 2 * shift}
    pairs = [({"event_id": f"e{i}", "source_docs": [{"doc_ix": i // 2}] if i < 10 else []}, w(5, 1.0), w(4, 0.0))
             for i in range(12)]
    assert probes.doc_group(pairs[0][0]) == probes.doc_group(pairs[1][0]) == "doc:0"
    assert probes.doc_group(pairs[11][0]) == "event:e11"
    out = probes.build_mem_probe(pairs, [3], {"folds": 3, "C": 1.0, "n_boot": 50}, seed=0)
    assert out["n_events"] == 12 and out["n_docs"] == 5 + 2 and out["n_tokens"] == [60, 48]
    assert out["logreg"]["auroc"][0, 0] > 0.8 and out["auroc_logprob"][0] > 0.6 and out["auroc_neg_entropy"][0] > 0.6
    assert out["best_layer"] == 3


# ---------------------------------------------------------------- review additions

def test_generate_samples_from_the_full_distribution_not_top_50(model, tok):
    """transformers falls back to top_k=50 when sampling; Phase 1 sampled with
    temperature and top-p only. One token from the same prefix, 300 times: top-50
    sampling could give at most 50 different tokens."""
    torch.manual_seed(0)
    texts = acts.generate(model, tok, [acts.prefix_ids(tok, "Hi")] * 300, 1, temperature=1.0)
    assert len(set(texts)) > 100


def test_event_groups_join_events_sharing_a_document_or_a_prompt():
    ev = lambda i, docs, prompt: {"event_id": f"e{i}", "source_docs": [{"doc_ix": d} for d in docs], "prompt_id": prompt}
    events = [ev(1, [1], "A"), ev(2, [2], "A"),        # same prompt, different documents
              ev(3, [7, 2], "B"),                      # shares document 2, but not as its first one
              ev(4, [7], "C"), ev(5, [9], "D"), ev(6, [], "E"), ev(7, [], "E"), ev(8, [], "F")]
    g = probes.event_groups(events)
    assert g[0] == g[1] == g[2] == g[3] and g[5] == g[6]
    assert len({g[0], g[4], g[5], g[7]}) == 4 and len(set(g)) == 4


@needs_smoke
def test_event_groups_keep_overlapping_spans_and_sibling_negatives_together():
    events = read_jsonl(SMOKE / "events.jsonl")
    negs = {r["event_id"]: r for r in read_jsonl(SMOKE / "negatives.jsonl")}
    group = dict(zip([e["event_id"] for e in events], probes.event_groups(events)))
    by_gen: dict = {}                                   # every generation's tokens belong to one group only
    for e in events:
        by_gen.setdefault(e["gen_id"], set()).add(group[e["event_id"]])
        by_gen.setdefault(negs[e["event_id"]]["gen_id"], set()).add(group[e["event_id"]])
    assert all(len(v) == 1 for v in by_gen.values())
    # the fixtures do contain what the first-document split got wrong: overlapping events with different documents
    assert any(a["gen_id"] == b["gen_id"] and a["char_start"] < b["char_end"] and b["char_start"] < a["char_end"]
               and probes.doc_group(a) != probes.doc_group(b) for a in events for b in events if a is not b)


def test_mem_probe_cannot_use_a_feature_shared_by_two_events_of_one_prompt():
    """Events 2i and 2i+1 come from the same prompt but different documents, and
    share a prompt-specific feature that gives the label away. Held out by group
    that feature has never been seen (AUROC exactly 0.5); split by first document
    it leaks (AUROC ~1)."""
    rng = np.random.default_rng(0)
    sign = rng.choice([-1.0, 1.0], 8)

    def w(i, label):
        a = np.zeros((1, 6, 8), dtype=np.float32)
        a[0, :, i // 2] = sign[i // 2] * (2 * label - 1)
        return {"acts": a, "ids": np.zeros(6), "logprob": np.zeros(6), "entropy": np.zeros(6)}
    pairs = [({"event_id": f"e{i}", "source_docs": [{"doc_ix": i}], "prompt_id": f"p{i // 2}"}, w(i, 1), w(i, 0))
             for i in range(16)]
    out = probes.build_mem_probe(pairs, [3], {"folds": 4, "C": 1.0, "n_boot": 20}, seed=0)
    assert out["n_docs"] == 8 and out["n_events"] == 16
    assert out["logreg"]["auroc"][0, 0] == 0.5 and out["mean_diff"]["auroc"][0, 0] == 0.5
    X = np.concatenate([x["acts"][0] for _, p, n in pairs for x in (p, n)])
    y = np.tile(np.repeat([1, 0], 6), 16)
    by_doc = np.repeat([probes.doc_group(e) for e, _, _ in pairs], 12)
    assert probes.auroc(y, probes.cv_scores(X, y, by_doc, probes.fit_mean_diff, 4, seed=0)) > 0.99


def test_token_signals_killed_mid_write_leaves_no_npz_and_resumes(model, tok, tmp_path, monkeypatch):
    gens = [{"gen_id": "g1", "prompt": "Say hi.", "completion": TEXT}, {"gen_id": "g2", "prompt": "Say hi.", "completion": "Bye"},
            {"gen_id": "empty", "prompt": "Say hi.", "completion": ""}]
    real, calls = np.savez, []

    def dying_savez(fh, **arrays):
        calls.append(1)
        if len(calls) == 2:
            fh.write(b"PK half a file")
            raise KeyboardInterrupt
        real(fh, **arrays)
    monkeypatch.setattr(signals.np, "savez", dying_savez)
    with pytest.raises(KeyboardInterrupt):
        signals.run_token_signals(model, tok, gens, [1, 2], tmp_path)
    monkeypatch.setattr(signals.np, "savez", real)
    assert [f.name for f in tmp_path.glob("*.npz")] == ["g1.npz"]          # what readers glob for is always complete
    assert probes.sig_layers(tmp_path) == ([1, 2], 32)
    assert signals.load_signals(tmp_path, "g2") is None and signals.window(tmp_path, {"gen_id": "g2", "char_start": 0, "char_end": 3}) is None
    assert signals.run_token_signals(model, tok, gens, [1, 2], tmp_path) == 1   # only g2 is redone; "" is skipped
    assert sorted(f.name for f in tmp_path.iterdir()) == ["g1.npz", "g2.npz"]
    assert signals.load_signals(tmp_path, "g2")["ids"].tolist() == tok("Bye", add_special_tokens=False).input_ids


def test_axis_primary_layer_when_no_heldout_role_reply_was_kept(tmp_path):
    rows, scores, means, roles = _axis_fixture(tmp_path)
    scores["h1"] = 2                                    # the only score-3 held-out reply
    res = axis.compute_axis(rows, scores, tmp_path, roles, {"min_kept": 2})
    assert torch.isnan(res["auroc"]).all() and res["primary_layer"] == 5 and res["auroc_all"].tolist() == [0.75]


def test_cpu_stages_before_any_signals_exist(tmp_path, capsys):
    cfg = yaml.safe_load((ROOT / "phase2" / "config.yaml").read_text())
    cfg.update(out_dir=str(tmp_path / "out"), phase1_dir=str(tmp_path / "no_tables"))
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run.main(["mem_probe", "source_vectors", "--config", str(tmp_path / "cfg.yaml")])
    assert capsys.readouterr().out.count("0 events with signals") == 2
    assert not (tmp_path / "out" / "mem_probe.pt").exists()
    with pytest.raises(AssertionError, match="no token signals"):
        run.main(["controls", "--config", str(tmp_path / "cfg.yaml")])


def test_newline_split_tokenization_keeps_offsets_exact():
    tok = acts.load_tokenizer("allenai/OLMo-2-0425-1B-Instruct")
    text = "Title\n\nFirst line.\n- item\n\n\nEnd"
    ids, offs = acts.encode_completion(tok, text, True)
    nl = tok("\n", add_special_tokens=False).input_ids[0]
    assert ids.count(nl) == text.count("\n")                       # every newline is its own token
    assert "".join(text[a:b] for a, b in offs) == text             # offsets tile the text exactly
    assert tok.decode(ids) == text
    plain, _ = acts.encode_completion(tok, text, False)
    assert len(plain) < len(ids) and tok.decode(plain) == text     # the tokenizer would have merged them
    # default: on for chat contexts, off for raw ones
    assert len(acts.build_context(tok, "p", text)[2]) == len(ids)
    assert len(acts.build_context(tok, "p", text, chat=False)[2]) == len(plain)
