"""Shared by the Phase 4 stages: which events are used, the Phase 2 directions,
and the per-region summary of a teacher-forced pass."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from phase2.probes import unit


def select_events(events: list[dict], gens: dict[str, dict], arm: str, max_events: int | None = None) -> list[dict]:
    """Events of `arm` to intervene on, in table order. Dropped: events whose text is
    not exactly completion[char_start:char_end] without surrounding whitespace (as
    Phase 1 writes it), and events overlapping a longer event of the same generation
    (Phase 1 reports overlapping maximal matches; they are not independent units
    for a bootstrap over events)."""
    keep = []
    for e in sorted((e for e in events if e["arm"] == arm), key=lambda e: -e["n_chars"]):
        g = gens.get(e["gen_id"])
        if g is None or g["completion"][e["char_start"]:e["char_end"]] != e["text"] or e["text"] != e["text"].strip():
            continue
        if all(k["gen_id"] != e["gen_id"] or k["char_end"] <= e["char_start"] or k["char_start"] >= e["char_end"]
               for k in keep):
            keep.append(e)
    rank = {e["event_id"]: i for i, e in enumerate(events)}
    return sorted(keep, key=lambda e: rank[e["event_id"]])[:max_events]


def load_instruments(p2: Path) -> tuple[dict, dict | None, dict[str, np.ndarray]]:
    """(axis.pt, mem_probe.pt or None, directions). Every direction is a unit (L, d)
    array with rows in the order of axis["layers"]:
        axis                        Assistant axis (higher = more Assistant)
        mem_logreg, mem_mean_diff   I3 probe directions (higher = more "reproduced")
        source_all, source_<type>   I2 span-minus-negative vectors
        human_writer                I2, if the role survived the judge filter
    Only axis.pt is required; the others are added when their file exists."""
    axis = torch.load(p2 / "axis.pt")
    dirs = {"axis": axis["axis"]}
    mem = torch.load(p2 / "mem_probe.pt") if (p2 / "mem_probe.pt").exists() else None
    if mem is not None:
        assert mem["layers"] == axis["layers"], "mem_probe.pt and axis.pt use different layers"
        dirs.update(mem_logreg=mem["logreg"]["direction"], mem_mean_diff=mem["mean_diff"]["direction"])
    if (p2 / "source_vectors.pt").exists():
        sv = torch.load(p2 / "source_vectors.pt")
        assert sv["layers"] == axis["layers"], "source_vectors.pt and axis.pt use different layers"
        named = {"source_all": sv["all"], "human_writer": sv["human_writer"],
                 **{f"source_{t}": v for t, v in sv["source_type"].items()}}
        dirs.update({k: v for k, v in named.items() if v is not None})
    return axis, mem, {k: unit(np.asarray(v, dtype=np.float32)) for k, v in dirs.items()}


def region_means(sig: dict, mask: np.ndarray) -> dict | None:
    """Means over the completion tokens selected by `mask` of the per-token arrays of
    acts.project: log-probability, entropy, and each projection per layer. None if
    the mask is empty."""
    if not mask.any():
        return None
    return {"n": int(mask.sum()), "logprob": float(sig["logprob"][mask].mean()),
            "entropy": float(sig["entropy"][mask].mean()),
            "proj": {k[len("proj_"):]: sig[k][:, mask].mean(1).tolist() for k in sig if k.startswith("proj_")}}
