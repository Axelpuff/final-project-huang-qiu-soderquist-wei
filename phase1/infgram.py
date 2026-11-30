"""Corpus backends for exact-match lookup in D.

Two interchangeable backends expose the same three calls on Llama-2 token ids:
  count(ids)        -> occurrences of the exact token sequence in D
  suffix_len(ids)   -> length of the longest suffix of ids that occurs in D
  docs(ids, k)      -> up to k source documents containing ids

ApiCorpus   public infini-gram API (free; throttled; <=500 tokens per query).
LocalCorpus the `infini-gram` pip engine over a downloaded/self-built index.

All ApiCorpus results are cached in SQLite, so reruns and resumes cost nothing.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import requests

API_URL = "https://api.infini-gram.io/"
MAX_QUERY_TOKENS = 500


class CorpusBlocked(RuntimeError):
    """The API returned 403 repeatedly. Stop; do not hammer or route around it."""


class _Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
        self.lock = threading.Lock()

    def get(self, k: str):
        with self.lock:
            row = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k: str, v) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (k, json.dumps(v)))
            self.db.commit()


def _api_doc(d: dict) -> dict:
    """get_doc_by_rank returns the displayed document text as `spans`: a list of
    [text, clause] pieces where clause is None outside the match. (`token_ids` in
    the response is only an echo of the query.)"""
    spans = d.get("spans") or []
    text, match_start = "", None
    for piece, clause in spans:
        # pieces are decoded separately, which drops the space at each boundary
        if text and piece and not text[-1].isspace() and (piece[0].isalnum() or piece[0] in "([\"'"):
            text += " "
        if clause is not None and match_start is None:
            match_start = len(text)
        text += piece
    return {"doc_ix": d.get("doc_ix"), "doc_len": d.get("doc_len"), "metadata": d.get("metadata", ""),
            "text": text, "match_start": len(text) if match_start is None else match_start}


class ApiCorpus:
    def __init__(self, index: str, cache_path: Path, max_qps: float = 0.25,
                 max_retries: int = 8, timeout: float = 30.0):
        self.index = index
        self.cache = _Cache(Path(cache_path))
        self.min_interval = 1.0 / max_qps
        self.max_retries = max_retries
        self.timeout = timeout
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self.session = requests.Session()
        self.n_requests = 0
        self.n_cache_hits = 0
        self.n_throttled = 0

    # -- transport ---------------------------------------------------------
    def _wait_slot(self) -> None:
        """Global token-spacing limiter shared by all worker threads."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval
        time.sleep(max(0.0, slot - now))

    def _post(self, payload: dict) -> dict:
        payload = {"index": self.index, **payload}
        forbidden = 0
        for attempt in range(self.max_retries):
            self._wait_slot()
            try:
                r = self.session.post(API_URL, json=payload, timeout=self.timeout)
            except requests.RequestException:
                time.sleep(min(60, 2 ** attempt))
                continue
            self.n_requests += 1
            if r.status_code == 200:
                out = r.json()
                if "error" in out:
                    raise ValueError(f"infini-gram error: {out['error']}")
                return out
            self.n_throttled += 1
            if r.status_code == 403:
                # Observed twice: a few hundred requests inside ~5 minutes earn the IP
                # a temporary 403 (it cleared within ~10 minutes). Requests sent while
                # blocked still count, so go fully quiet before retrying.
                forbidden += 1
                print(f"[infgram] 403 (block #{forbidden}); pausing all queries for 10 min", flush=True)
                if forbidden >= 3:
                    raise CorpusBlocked("3 consecutive 403s from infini-gram; lower match.max_qps")
                with self._lock:
                    self._next_slot = max(self._next_slot, time.monotonic() + 600)
            else:  # 429 / 5xx
                with self._lock:  # push everyone back, not just this thread
                    self._next_slot = max(self._next_slot, time.monotonic() + min(60, 2 ** attempt))
        raise RuntimeError(f"infini-gram: giving up after {self.max_retries} attempts")

    def _cached(self, kind: str, ids: list[int], extra: str, fn):
        key = f"{self.index}|{kind}|{extra}|{','.join(map(str, ids))}"
        hit = self.cache.get(key)
        if hit is not None:
            self.n_cache_hits += 1
            return hit
        val = fn()
        self.cache.put(key, val)
        return val

    # -- queries -----------------------------------------------------------
    def count(self, ids: list[int]) -> int:
        if not ids:
            raise ValueError("empty query")  # the API 403s on empty queries
        if len(ids) > MAX_QUERY_TOKENS:
            # A longer sequence can only occur if its 500-token head occurs; report
            # the head's count (upper bound). Spans this long are vanishingly rare.
            ids = ids[:MAX_QUERY_TOKENS]
        return self._cached("count", ids, "", lambda: self._post(
            {"query_type": "count", "query_ids": ids})["count"])

    def suffix_len(self, ids: list[int]) -> int:
        """Longest suffix of `ids` present in D. Uses infgram_prob, which conditions
        on everything but the last token, so a throwaway token is appended."""
        ids = ids[-(MAX_QUERY_TOKENS - 1):]
        return self._cached("suffix", ids, "", lambda: self._post(
            {"query_type": "infgram_prob", "query_ids": ids + [ids[-1]]})["suffix_len"])

    def docs(self, ids: list[int], k: int = 3, disp_len: int = 400) -> list[dict]:
        ids = ids[:MAX_QUERY_TOKENS]

        def fetch():
            found = self._post({"query_type": "find", "query_ids": ids})
            out = []
            for shard, (lo, hi) in enumerate(found.get("segment_by_shard", [])):
                for rank in range(lo, hi):
                    if len(out) >= k:
                        return out
                    d = self._post({"query_type": "get_doc_by_rank", "query_ids": ids,
                                    "s": shard, "rank": rank, "max_disp_len": disp_len})
                    out.append(_api_doc(d))
            return out

        return self._cached("docs3", ids, f"{k}:{disp_len}", fetch)

    def sample_docs(self, ids: list[int], ranks_u: list[float], disp_len: int = 400) -> list[dict]:
        """Documents containing `ids`, at occurrence positions given as fractions
        in [0,1) of all occurrences (so the caller controls the randomness)."""
        def fetch():
            segs = self._post({"query_type": "find", "query_ids": ids}).get("segment_by_shard", [])
            total = sum(hi - lo for lo, hi in segs)
            out = []
            for u in ranks_u:
                if total == 0:
                    break
                j = int(u * total)
                for shard, (lo, hi) in enumerate(segs):
                    if j < hi - lo:
                        d = self._post({"query_type": "get_doc_by_rank", "query_ids": ids, "s": shard,
                                        "rank": lo + j, "max_disp_len": disp_len})
                        out.append(_api_doc(d))
                        break
                    j -= hi - lo
            return out

        return self._cached("sample3", ids, f"{disp_len}:{','.join(f'{u:.6f}' for u in ranks_u)}", fetch)

    def stats(self) -> dict:
        return {"requests": self.n_requests, "cache_hits": self.n_cache_hits,
                "throttled": self.n_throttled}


class LocalCorpus:
    """Fallback D: a local infini-gram index (pip install infini-gram).

    Use when the public API is unavailable or too slow, e.g. an index self-built
    over the Wikipedia part of olmo-mix-1124 (free to download from HF).
    NOTE: written against the package documentation; not exercised by the smoke test.
    """

    def __init__(self, index_dir: str, tokenizer_name: str, eos_token_id: int = 2):
        from infini_gram.engine import InfiniGramEngine  # type: ignore
        from .match import load_tokenizer
        self.engine = InfiniGramEngine(index_dir=index_dir, eos_token_id=eos_token_id)
        self.tok = load_tokenizer(tokenizer_name)

    def count(self, ids: list[int]) -> int:
        return self.engine.count(input_ids=ids)["count"]

    def suffix_len(self, ids: list[int]) -> int:
        return self.engine.infgram_prob(prompt_ids=ids, cont_id=ids[-1])["suffix_len"]

    def _doc(self, shard: int, rank: int, n_query: int, disp_len: int) -> dict:
        d = self.engine.get_doc_by_rank(s=shard, rank=rank, max_disp_len=disp_len)
        off = d.get("needle_offset", 0)
        return {"doc_ix": d["doc_ix"], "doc_len": d["doc_len"], "metadata": d.get("metadata", ""),
                "text": self.tok.decode(d["token_ids"]),
                "match_start": len(self.tok.decode(d["token_ids"][:off]))}

    def docs(self, ids: list[int], k: int = 3, disp_len: int = 400) -> list[dict]:
        out = []
        for shard, (lo, hi) in enumerate(self.engine.find(input_ids=ids)["segment_by_shard"]):
            for rank in range(lo, hi):
                if len(out) >= k:
                    return out
                out.append(self._doc(shard, rank, len(ids), disp_len))
        return out

    def sample_docs(self, ids: list[int], ranks_u: list[float], disp_len: int = 400) -> list[dict]:
        segs = self.engine.find(input_ids=ids)["segment_by_shard"]
        total, out = sum(hi - lo for lo, hi in segs), []
        for u in ranks_u if total else []:
            j = int(u * total)
            for shard, (lo, hi) in enumerate(segs):
                if j < hi - lo:
                    out.append(self._doc(shard, lo + j, len(ids), disp_len))
                    break
                j -= hi - lo
        return out

    def stats(self) -> dict:
        return {}


def make_corpus(cfg: dict, cache_dir: Path):
    m = cfg["match"]
    if m.get("backend", "api") == "local":
        return LocalCorpus(m["index_dir"], m["tokenizer"])
    return ApiCorpus(m["index"], Path(cache_dir) / f"infgram_{m['index']}.sqlite",
                     max_qps=m.get("max_qps", 0.25))
