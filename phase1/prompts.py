"""Build the prompt table (P1, P2, P3).

P1  Aerni et al. (2025) released prompts, read from their data.zip.
P2  Topic prompts over Wikipedia "Vital articles" (level 3, ~1,000 topics).
P3  Natural user prompts: the WildChat first turns Aerni et al. released.
    Only gpt-3.5 conversations are used, because OLMo 2's SFT mix (Tulu 3)
    contains a WildChat *GPT-4* subset and we do not want post-training data
    to be reproducible from the prompt.
"""
from __future__ import annotations

import io
import json
import random
import zipfile
from pathlib import Path

import requests

from .common import ROOT, sid

AERNI_REPO, AERNI_FILE = "nonadvreproduction/data", "data.zip"
# One reference model file per task directory is enough to recover the prompts.
P1_REF = "llama-3.1-8b-instruct_temp0.7.jsonl"
P1_DIRS = ["general_prompts", "essay_persuade", "explainlikeimfive",
           "writing_prompts", "imdb_reviews", "book_reviews"]
P3_FILES = ["gpt-3.5-turbo-0301_tempX.X.jsonl", "gpt-3.5-turbo-0613_tempX.X.jsonl",
            "gpt-3.5-turbo-0125_tempX.X.jsonl"]


def aerni_zip(raw_dir: Path) -> zipfile.ZipFile:
    path = raw_dir / "aerni" / AERNI_FILE
    if not path.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(AERNI_REPO, AERNI_FILE, repo_type="dataset", local_dir=path.parent)
    return zipfile.ZipFile(path)


def _rows(z: zipfile.ZipFile, name: str):
    with z.open(name) as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def _user_prompt(row: dict) -> str | None:
    msgs = row.get("messages") or []
    if len(msgs) == 1 and msgs[0].get("role") == "user" and isinstance(msgs[0].get("content"), str):
        return msgs[0]["content"]
    return None


def load_p1(z: zipfile.ZipFile, cfg: dict, rng: random.Random) -> list[dict]:
    by_type: dict[str, dict[str, dict]] = {}
    for d in P1_DIRS:
        for row in _rows(z, f"results/{d}/{P1_REF}"):
            p = _user_prompt(row)
            if p:
                by_type.setdefault(row["type"], {}).setdefault(
                    p, {"text_type": row["text_type"], "type": row["type"], "prompt": p})
    out = []
    for typ, spec in cfg["types"].items():
        if not spec:
            continue
        pool = sorted(by_type.get(typ, {}).values(), key=lambda r: r["prompt"])
        if not pool:
            raise KeyError(f"P1 type {typ!r} not found; available: {sorted(by_type)}")
        n = spec.get("n")
        if n is not None and n < len(pool):
            pool = rng.sample(pool, n)
        out += [{**r, "source": "P1", "k": spec["k"]} for r in pool]
    return out


def fetch_topics(raw_dir: Path, page: str) -> list[str]:
    """Article titles linked from a Wikipedia Vital-articles list (cached)."""
    cache = raw_dir / f"topics_{sid(page)}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    titles, params = [], {"action": "query", "titles": page, "prop": "links", "plnamespace": 0,
                          "pllimit": "max", "format": "json", "formatversion": 2}
    while True:
        r = requests.get("https://en.wikipedia.org/w/api.php", params=params, timeout=30,
                         headers={"User-Agent": "nar-research-script/0.1"})
        r.raise_for_status()
        j = r.json()
        titles += [l["title"] for l in j["query"]["pages"][0].get("links", [])]
        if "continue" not in j:
            break
        params.update(j["continue"])
    if len(titles) < 100:
        raise RuntimeError(f"only {len(titles)} topics from {page!r}; check the page name")
    cache.write_text(json.dumps(titles))
    return titles


def load_p2(raw_dir: Path, cfg: dict, rng: random.Random) -> list[dict]:
    topics = sorted(fetch_topics(raw_dir, cfg["topic_page"]))
    topics = rng.sample(topics, min(cfg["n_topics"], len(topics)))
    return [{"source": "P2", "text_type": "expository", "type": f"topic_{name}",
             "prompt": tpl.format(topic=t), "topic": t, "k": cfg["k"]}
            for t in topics for name, tpl in cfg["templates"].items()]


def load_p3(z: zipfile.ZipFile, cfg: dict, rng: random.Random) -> list[dict]:
    seen, pool = set(), []
    for fn in P3_FILES:
        for row in _rows(z, f"results/wildchat/{fn}"):
            p = _user_prompt(row)
            if p and cfg["min_chars"] <= len(p) <= cfg["max_chars"] and p not in seen:
                seen.add(p)
                pool.append({"source": "P3", "text_type": "misc", "type": "wildchat", "prompt": p,
                             "k": cfg["k"], "wildchat_hash": row.get("wildchat_conversation_hash")})
    pool.sort(key=lambda r: r["prompt"])
    return rng.sample(pool, min(cfg["n"], len(pool)))


def build_prompts(cfg: dict) -> list[dict]:
    pc = cfg["prompts"]
    raw = ROOT / cfg.get("raw_dir", "data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg["seed"])
    z = aerni_zip(raw)
    rows = load_p1(z, pc["P1"], rng) + load_p2(raw, pc["P2"], rng) + load_p3(z, pc["P3"], rng)
    for r in rows:
        r["prompt_id"] = sid(r["source"], r["type"], r["prompt"])
    return rows
