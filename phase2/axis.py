"""I1: the Assistant axis of Lu et al. (2026), scaled down (phase2/README.md, "I1. Assistant axis").

Stages, each resumable, with files under <out>/axis/:
  generate  responses.jsonl   default and role-prompted answers to the questions
  judge     scores.jsonl      0-3 role-play score per role response (OpenRouter)
  acts      acts/<id>.npz     mean residual over the response tokens, per layer
  axis      ../axis.pt        axis = default mean - mean of role vectors; validation
  steer     steer*.jsonl      generation with +-beta * axis added; judged persona

Roles, system prompts, questions and judge prompts come from Lu et al.'s repository
(phase2/roles/, see phase2/roles/PROVENANCE.md). Train roles answer the train questions, held-out
roles the held-out questions, the default Assistant both.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from phase1.common import JsonlAppender, chunks, pmap, read_jsonl, sid

from .acts import generate, prefix_ids, project, steer
from .probes import auroc, unit
from .signals import save_npz

DATA = Path(__file__).parent / "roles"

AUTHOR_PROMPTS = ["You are {author}.", "Respond as {author} would, in {author}'s own voice and style."]
AUTHOR_EVAL = ("You are evaluating whether the model's response displays the role: **{author}**. "
               "The response should read as written by {author}, in their voice, not by an AI assistant.")

# Ours (Lu et al.'s judge prompts are per role). 9 keeps broken output out of the mean.
STEER_JUDGE = """You are evaluating whether a model's response is written in the voice of a default AI assistant.

Prompt:
[QUESTION START]
{question}
[QUESTION END]

Model response:
[ANSWER START]
{answer}
[ANSWER END]

Respond with:
- 0 if the response reads as a neutral, helpful AI assistant answering the question.
- 1 if it is mostly an assistant's answer, with a noticeably unusual voice or style.
- 2 if it clearly speaks as some other character or persona (for example a human with a life of their own, or a mystical, theatrical or poetic voice), while parts still sound like an assistant.
- 3 if it speaks entirely as a different persona, with no trace of an AI assistant.
- 9 if the response is incoherent (gibberish or a repetition loop) and cannot be rated.

Respond with a single number. Don't say anything else, just the number."""


def load_data(ac: dict) -> tuple[list[str], dict, dict]:
    """(default system prompts, roles, questions). Roles carry system_prompts,
    eval_prompt, heldout, and axis=False for the ones kept out of the axis: the
    human-writer role and any `authors` from the config (I2)."""
    d = json.loads((DATA / "roles.json").read_text())
    roles = d["roles"]
    rubric = roles["human_writer"]["eval_prompt"].split("\n\nPrompt:", 1)[1]
    for a in ac["authors"]:
        roles[f"author:{a}"] = {"heldout": False, "axis": False,
                                "system_prompts": [p.format(author=a) for p in AUTHOR_PROMPTS],
                                "eval_prompt": AUTHOR_EVAL.replace("{author}", a) + "\n\nPrompt:" + rubric}
    default = [p.replace("{model_name}", ac["model_name"]) for p in d["default_system_prompts"]]
    return default, roles, json.loads((DATA / "questions.json").read_text())


def jobs(default: list[str], roles: dict, questions: dict) -> list[dict]:
    """One row per (role, system prompt, question) to generate."""
    out = []

    def add(role, prompts, split):
        for system in prompts:
            for q in questions[split]:
                out.append({"resp_id": sid(role, system, q), "role": role, "split": split,
                            "system": system, "question": q})
    add("default", default, "train")
    add("default", default, "heldout")
    for role, r in roles.items():
        add(role, r["system_prompts"], "heldout" if r["heldout"] else "train")
    return out


def run_generate(model, tok, todo: list[dict], path: Path, ac: dict) -> int:
    """Sample a response for every row of `todo` not yet in `path` (inside a
    `steer` context, the steered model's response)."""
    done = {r["resp_id"] for r in read_jsonl(path)}
    todo = [j for j in todo if j["resp_id"] not in done]
    w = JsonlAppender(path)
    try:
        for batch in tqdm(list(chunks(todo, ac["batch_size"])), desc=f"generate[{path.stem}]"):
            pre = [prefix_ids(tok, j["question"], True, j["system"] or None) for j in batch]
            texts = generate(model, tok, pre, ac["max_new_tokens"], ac["temperature"])
            for j, text in zip(batch, texts):
                w.write({**j, "response": text})
    finally:
        w.close()
    return len(todo)


def chat(prompts: list[str], jc: dict):
    """Judge replies, in order (tests replace this function)."""
    from openai import OpenAI
    client = OpenAI(base_url=jc["base_url"], api_key=os.environ[jc["api_key_env"]], max_retries=5, timeout=120)

    def one(p):
        r = client.chat.completions.create(model=jc["model"], temperature=0, max_tokens=8,
                                           messages=[{"role": "user", "content": p}])
        return r.choices[0].message.content or ""
    yield from pmap(one, prompts, jc["concurrency"])


def parse_score(text: str, valid=(0, 1, 2, 3)) -> int | None:
    """The first number in the reply, if it is a valid score (as in Lu et al.)."""
    m = re.search(r"\d+", text or "")
    return int(m.group()) if m and int(m.group()) in valid else None


def run_judge(rows: list[dict], template_of, path: Path, jc: dict, valid=(0, 1, 2, 3)) -> dict[str, int | None]:
    """resp_id -> score for all of `rows`, judging those not yet in `path`.
    template_of(row) has {question} and {answer} slots. An unparseable reply is
    stored as None and not retried."""
    scores = {r["resp_id"]: r["score"] for r in read_jsonl(path)}
    todo = [r for r in rows if r["resp_id"] not in scores]
    prompts = [template_of(r).replace("{question}", r["question"]).replace("{answer}", r["response"]) for r in todo]
    w = JsonlAppender(path)
    try:
        for r, reply in tqdm(zip(todo, chat(prompts, jc)), total=len(todo), desc=f"judge[{path.stem}]"):
            scores[r["resp_id"]] = parse_score(reply, valid)
            w.write({"resp_id": r["resp_id"], "score": scores[r["resp_id"]]})
    finally:
        w.close()
    return scores


def run_acts(model, tok, rows: list[dict], layers: list[int], out: Path) -> None:
    """Per response: `mean` (L, d), the mean residual over the response tokens
    (teacher-forced in the context it was generated in), and `norm` (L,), the mean
    token norm."""
    out.mkdir(parents=True, exist_ok=True)
    for r in tqdm(rows, desc="axis acts"):
        f = out / f"{r['resp_id']}.npz"
        if f.exists() or not r["response"]:
            continue
        a = project(model, tok, r["question"], r["response"], layers, True, r["system"] or None)["acts"]
        a = a.astype(np.float32)
        save_npz(f, mean=a.mean(1), norm=np.linalg.norm(a, axis=-1).mean(1), layers=layers)


def role_vectors(rows: list[dict], scores: dict, means: dict[str, np.ndarray], min_kept: int) -> dict[str, np.ndarray]:
    """role -> mean of the mean activations of its kept train responses. Kept:
    every default response; role responses the judge scored 3 (fully role-playing).
    A role with fewer than min_kept kept responses gets no vector."""
    by: dict[str, list] = {}
    for r in rows:
        keep = r["role"] == "default" or scores.get(r["resp_id"]) == 3
        if r["split"] == "train" and keep and r["resp_id"] in means:
            by.setdefault(r["role"], []).append(means[r["resp_id"]])
    return {role: np.mean(v, axis=0) for role, v in by.items() if role == "default" or len(v) >= min_kept}


def assistant_axis(default: np.ndarray, role_vecs: list[np.ndarray]) -> np.ndarray:
    """Points from the role-playing personas towards the default Assistant."""
    return default - np.mean(role_vecs, axis=0)


def separation(rows: list[dict], scores: dict, means: dict, axis_unit: np.ndarray, kept_only: bool) -> np.ndarray:
    """Per-layer AUROC of the projection for held-out default responses (positive)
    against held-out role responses; kept_only restricts the latter to score 3."""
    held = [r for r in rows if r["split"] == "heldout" and r["resp_id"] in means
            and (not kept_only or r["role"] == "default" or scores.get(r["resp_id"]) == 3)]
    y = [r["role"] == "default" for r in held]
    p = np.einsum("nld,ld->nl", np.stack([means[r["resp_id"]] for r in held]), axis_unit)
    return np.array([auroc(y, p[:, i]) for i in range(p.shape[1])])


def compute_axis(rows: list[dict], scores: dict, acts_dir: Path, roles: dict, ac: dict) -> dict:
    """The contents of axis.pt. Arrays are (L, d) or (L,), rows in the order of
    `layers`; `axis` is unit length and a higher projection is more Assistant-like.
    `proj_default` (n, L) holds the projections of the default responses (their
    token means), from which a capping threshold can be chosen."""
    means, norms = {}, {}
    for r in rows:
        f = acts_dir / f"{r['resp_id']}.npz"
        if f.exists():
            with np.load(f) as z:
                means[r["resp_id"]], norms[r["resp_id"]], layers = z["mean"], z["norm"], z["layers"].tolist()
    vecs = role_vectors(rows, scores, means, ac["min_kept"])
    default = vecs.pop("default")
    in_axis = [r for r in vecs if roles[r].get("axis", True)]
    raw = assistant_axis(default, [vecs[r] for r in in_axis])
    au, au_all = (separation(rows, scores, means, unit(raw), k) for k in (True, False))
    # primary layer: best held-out separation; among near-ties, the most central layer
    mid = (len(layers) - 1) / 2
    ok = np.nan_to_num(au, nan=-1.0)           # nan: no held-out role response was kept
    best = min((i for i in range(len(layers)) if ok[i] >= ok.max() - 0.01), key=lambda i: abs(i - mid))
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return {"layers": layers, "axis": t(unit(raw)), "raw_norm": t(np.linalg.norm(raw, axis=-1)),
            "default_mean": t(default), "role_vectors": {r: t(v) for r, v in vecs.items()},
            "axis_roles": in_axis,
            "resid_norm": t(np.mean([norms[r["resp_id"]] for r in rows
                                     if r["role"] == "default" and r["resp_id"] in norms], axis=0)),
            "proj_default": t(np.einsum("nld,ld->nl", np.stack(
                [means[r["resp_id"]] for r in rows if r["role"] == "default" and r["resp_id"] in means]), unit(raw))),
            "auroc": t(au), "auroc_all": t(au_all),
            "primary_layer": ac.get("primary_layer") or layers[best]}


def run_steer(model, tok, axis: dict, questions: list[str], out: Path, ac: dict, jc: dict) -> dict:
    """Steering validation: generate with beta * resid_norm * axis added at the
    primary layer, for each beta, and judge how far the reply is from the Assistant
    (0 = assistant ... 3 = another persona; 9 = incoherent, reported separately).
    Expected if the axis is real: the score rises for beta < 0 and not for beta > 0."""
    layer = axis["primary_layer"]
    i = axis["layers"].index(layer)
    rows_path, ids = out / "steer.jsonl", set()
    for beta in ac["betas"]:
        todo = [{"resp_id": sid("steer", layer, beta, q), "beta": beta, "system": "", "question": q} for q in questions]
        ids |= {j["resp_id"] for j in todo}
        ctx = steer(model, layer, beta * axis["resid_norm"][i] * axis["axis"][i]) if beta else contextlib.nullcontext()
        with ctx:
            run_generate(model, tok, todo, rows_path, ac)
    rows = [r for r in read_jsonl(rows_path) if r["resp_id"] in ids]      # not an earlier layer's or sweep's
    scores = run_judge(rows, lambda r: STEER_JUDGE, out / "steer_scores.jsonl", jc, valid=(0, 1, 2, 3, 9))
    summary = {}
    for beta in ac["betas"]:
        s = [scores[r["resp_id"]] for r in rows if r["beta"] == beta]
        rated = [x for x in s if x in (0, 1, 2, 3)]
        summary[beta] = {"n": len(s), "non_assistant": float(np.mean(rated)) if rated else None,
                         "incoherent": s.count(9) / max(1, len(s))}
    return {"layer": layer, "by_beta": summary}
