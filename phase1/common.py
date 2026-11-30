"""Shared helpers: config loading, JSONL I/O, stable ids."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | os.PathLike) -> dict:
    """Load a YAML config. `inherit: other.yaml` deep-merges over another file;
    a key set to null in the child removes it (used to drop arms in the smoke)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    cfg["models"] = {k: v for k, v in cfg.get("models", {}).items() if v}
    return cfg


def out_dir(cfg: dict) -> Path:
    p = ROOT / cfg["out_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as f:
        lines = [line for line in f if line.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            # a final line cut short by a kill mid-write: that row is simply redone
    return rows


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> int:
    tmp = Path(str(path) + ".tmp")
    n = 0
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


class JsonlAppender:
    """Append-only writer so long stages are resumable after interruption."""

    def __init__(self, path: str | os.PathLike):
        path = Path(path)
        if path.exists():                       # drop a final line cut short by a kill mid-write
            data = path.read_bytes()
            if data and not data.endswith(b"\n"):
                with path.open("r+b") as f:
                    f.truncate(data.rfind(b"\n") + 1)
        self.f = open(path, "a")

    def write(self, row: dict) -> None:
        self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def pmap(fn, items: list, threads: int) -> Iterator:
    """Ordered thread map that a Ctrl-C can stop: queued work is cancelled instead
    of being run to completion, which is what `with ThreadPoolExecutor` would do."""
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(threads)
    try:
        yield from ex.map(fn, items)
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown()


def sid(*parts: Any, n: int = 12) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:n]


def chunks(xs: list, n: int) -> Iterator[list]:
    for i in range(0, len(xs), n):
        yield xs[i : i + n]
