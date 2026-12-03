"""Register checks with Phase 2's mean-difference register direction, for p and human_writer.

`p_noreg` in Phase 3 removes the logistic register direction (controls.pt register.logreg)
from the Assistant axis. That direction has cosine ~0.19 with the axis at layer 38, so
removing it can change little. The mean-difference direction (register.mean_diff:
expository minus conversational class means) has cosine ~0.46. This script adds

    register_md    projection on the mean-difference register direction
    p_noreg_md     the axis with its mean_diff component removed, renormalised
    p_noreg_both   the axis with the span of both register directions removed, renormalised
    hw_noreg_md    the human-writer vector (source_vectors.pt human_writer) with its
                   mean_diff register component removed, renormalised
    hw_noreg_both  the human-writer vector with the span of both register directions
                   removed, renormalised

so that both measurements, p and human_writer, are checked against register the same
way. (Phase 3's `human_writer` has no register correction at all.)

and recomputes the span-mean contrasts E - E-minus with phase3.locked.contrasts (same
group bootstrap, random-direction null and config as `locked`). It needs only
events.npz (acts_E / acts_N: each event's mean activation over its span and over its
matched negative window); the contrast of a fixed unit direction is linear in those.

    python scripts/axis_controls_check.py [path/to/events.npz]   -> data/phase3/contrasts_axis_controls.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phase1.common import load_config  # noqa: E402
from phase3 import locked  # noqa: E402
from phase3.run import write_csv  # noqa: E402

NEW = ("register_md", "p_noreg_md", "p_noreg_both", "hw_noreg_md", "hw_noreg_both")
SHOW = ("p", "p_noreg", "register", "register_md", "p_noreg_md", "p_noreg_both", "human_writer", "hw_noreg_md", "hw_noreg_both")


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def remove(a: np.ndarray, *vs: np.ndarray) -> np.ndarray:
    """a (L, d) with the span of the directions vs (each (L, d)) projected out at every
    layer, renormalised."""
    out = np.empty_like(a)
    for l in range(len(a)):
        q, _ = np.linalg.qr(np.stack([v[l] for v in vs], axis=1))
        out[l] = a[l] - q @ (q.T @ a[l])
    return unit(out)


def directions(axis: dict, controls: dict, source: dict | None) -> dict[str, np.ndarray]:
    """The new unit directions (L, d); the hw_ ones only with a human-writer vector."""
    a = axis["axis"].float().numpy()
    lr = unit(controls["register"]["logreg"]["direction"].float().numpy())
    md = unit(controls["register"]["mean_diff"]["direction"].float().numpy())
    out = {"register_md": md, "p_noreg_md": remove(a, md), "p_noreg_both": remove(a, lr, md)}
    if source is not None and source.get("human_writer") is not None:
        hw = unit(source["human_writer"].float().numpy())
        out.update(hw_noreg_md=remove(hw, md), hw_noreg_both=remove(hw, lr, md))
    return out


def add_signals(D: dict, dirs: dict[str, np.ndarray]) -> dict:
    """D with mean_E / mean_N extended by the projections of acts_E / acts_N on `dirs`,
    one signal per direction and layer, named like collect's ("name@layer")."""
    layers = D["layers"].tolist()
    names, cols_E, cols_N = D["names"].tolist(), [], []
    for k, v in dirs.items():
        for l, layer in enumerate(layers):
            names.append(f"{k}@{layer}")
            cols_E.append(D["acts_E"][:, l] @ v[l])
            cols_N.append(D["acts_N"][:, l] @ v[l])
    return {**D, "names": np.array(names), "mean_E": np.column_stack([D["mean_E"], *cols_E]),
            "mean_N": np.column_stack([D["mean_N"], *cols_N])}


def check_linear(D: dict, axis: dict) -> float:
    """Largest |stored mean_E for p - projection of acts_E on the axis|: shows that acts_E
    is the mean over exactly the tokens collect averaged p over."""
    a, names, worst = axis["axis"].float().numpy(), D["names"].tolist(), 0.0
    for l, layer in enumerate(D["layers"].tolist()):
        if f"p@{layer}" in names:
            s = names.index(f"p@{layer}")
            for c in ("E", "N"):
                ok = np.isfinite(D[f"mean_{c}"][:, s])
                worst = max(worst, float(np.abs(D[f"mean_{c}"][ok, s] - D[f"acts_{c}"][ok, l] @ a[l]).max()))
    return worst


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cfg = load_config(ROOT / "phase3" / "config.yaml")
    p2cfg = load_config(ROOT / cfg["phase2_config"])
    out, p2 = ROOT / cfg["out_dir"], ROOT / p2cfg["out_dir"]
    path = Path(argv[0]) if argv else out / "events.npz"
    with np.load(path) as z:
        D = dict(z)
    meta = json.loads(str(D.pop("meta")))
    axis, controls = torch.load(p2 / "axis.pt"), torch.load(p2 / "controls.pt")
    source = torch.load(p2 / "source_vectors.pt") if (p2 / "source_vectors.pt").exists() else None
    assert controls["layers"] == axis["layers"] == D["layers"].tolist(), "events.npz, axis.pt and controls.pt use different layers"
    print(f"{len(meta)} events from {path}")
    print(f"linearity check: max |mean_E(p) - acts_E @ axis| = {check_linear(D, axis):.2e} (should be ~1e-5 or less)")

    dirs = directions(axis, controls, source)
    if "hw_noreg_md" not in dirs:
        print("note: no human-writer vector in source_vectors.pt: no hw_noreg_md / hw_noreg_both rows")
    a = axis["axis"].float().numpy()
    lr = unit(controls["register"]["logreg"]["direction"].float().numpy())
    for l, layer in enumerate(D["layers"].tolist()):
        md = dirs["register_md"][l]
        line = (f"layer {layer}: cos(axis, logreg) {a[l] @ lr[l]:+.3f}, cos(axis, mean_diff) {a[l] @ md:+.3f}; kept of the axis: "
                + ", ".join(f"{k} {a[l] @ dirs[k][l]:.3f}" for k in ("p_noreg_md", "p_noreg_both")))
        if "hw_noreg_md" in dirs:
            h = unit(source["human_writer"].float().numpy())[l]
            line += (f" | cos(human_writer, logreg) {h @ lr[l]:+.3f}, cos(human_writer, mean_diff) {h @ md:+.3f}; kept of it: "
                     + ", ".join(f"{k} {h @ dirs[k][l]:.3f}" for k in ("hw_noreg_md", "hw_noreg_both")))
        print(line)

    unit_before = locked.UNIT
    locked.UNIT = tuple(unit_before) + NEW                   # so the new rows get the random-direction null too
    try:
        rows = locked.contrasts(add_signals(D, dirs), meta, axis["primary_layer"], cfg)
    finally:
        locked.UNIT = unit_before
    write_csv(out / "contrasts_axis_controls.csv", rows)
    print(f"-> {out / 'contrasts_axis_controls.csv'} ({len(rows)} rows; p_holm covers more rows than contrasts.csv)\n")
    by = {(r["group"], r["signal"], r["layer"]): r for r in rows}
    if ("post", "p", axis["primary_layer"]) in by:
        pl, est = axis["primary_layer"], lambda k: by[("post", k, axis["primary_layer"])]["est"]
        print(f"summary, post, layer {pl}: p {est('p'):+.3f}; " + "; ".join(
            f"{k} {est(k):+.3f}" for k in ("p_noreg", "p_noreg_md", "p_noreg_both") if ("post", k, pl) in by)
              + (f" | human_writer {est('human_writer'):+.3f}; " + "; ".join(
                  f"{k} {est(k):+.3f}" for k in ("hw_noreg_md", "hw_noreg_both") if ("post", k, pl) in by)
                 if ("post", "human_writer", pl) in by else "") + "\n")
    for g in ("post", "post:specific", "post:generic", "base"):
        for layer in D["layers"].tolist():
            for r in rows:
                if r["group"] == g and r["layer"] == layer and r["signal"] in SHOW:
                    print(f"{g:14s} {r['signal']:13s} L{layer}  n={r['n']:4d}  {r['est']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
                          f"  random null [{r['null_lo']:+.3f}, {r['null_hi']:+.3f}] p={r['null_p']:.3f}")
        print()


if __name__ == "__main__":
    main()
