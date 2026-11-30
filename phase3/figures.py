"""Figures. Two series at most per panel (events blue and solid, matched negatives
orange and dashed, so they differ in more than hue); every figure's numbers are
also written as JSON / CSV by run.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
LABELS = {"p": "Assistant projection p", "p_noreg": "p, register removed", "register": "register projection",
          "human_writer": "human-writer projection", "mem_probe": "memorization probe (held out)",
          "type_true": "own source-type score (held out)", "logprob": "log-probability (own model)",
          "logprob_base": "log-probability under M_base", "entropy": "entropy"}


def label(name: str) -> str:
    signal, _, layer = name.partition("@")
    return LABELS.get(signal, signal) + (f"\nlayer {layer}" if layer else "")


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150)
    plt.close(fig)


def trajectories(traj: dict, group: str, names: list[str], path: Path) -> None:
    """One row per signal; left column locked to span onset, right to span offset."""
    res = traj["groups"][group]
    names = [n for n in names if n in res["onset"]]
    x = np.array(traj["offsets"])
    fig, axes = plt.subplots(len(names), 2, figsize=(9, 2.2 * len(names) + 0.8), sharex=True, sharey="row", squeeze=False,
                             layout="constrained")
    for i, name in enumerate(names):
        for j, (lock, zero) in enumerate((("onset", "first span token"), ("offset", "first token after span"))):
            ax = axes[i, j]
            for cond, colour, style, lab in (("E", BLUE, "-", "reproduction events"), ("N", ORANGE, "--", "matched negatives")):
                s = {k: np.array(v, dtype=float) for k, v in res[lock][name][cond].items()}
                ax.fill_between(x, s["lo"], s["hi"], color=colour, alpha=0.2, linewidth=0)
                ax.plot(x, s["mean"], style, color=colour, linewidth=2, label=lab)
            ax.axvline(0, color=GREY, linewidth=1)
            ax.grid(color="#e6e6e6", linewidth=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(f"locked to span {lock} (0 = {zero})", fontsize=10)
            if j == 0:
                ax.set_ylabel(label(name), fontsize=9)
            if i == len(names) - 1:
                ax.set_xlabel("tokens")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"{group}: {res['n_events']} events, mean and 95% bootstrap interval", fontsize=11)
    _save(fig, path)


def forest(panels: list[tuple[str, list[dict]]], path: Path, xlabel: str) -> None:
    """One panel per (title, rows); a row has label, est, lo, hi and optionally
    null_lo, null_hi, drawn as a grey bar behind the estimate."""
    panels = [(t, rows) for t, rows in panels if rows]
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, sum(0.9 + 0.35 * len(r) for _, r in panels) + 0.6), squeeze=False,
                             gridspec_kw={"height_ratios": [2 + len(r) for _, r in panels]}, layout="constrained")
    for ax, (title, rows) in zip(axes[:, 0], panels):
        y = np.arange(len(rows))[::-1]
        for yi, r in zip(y, rows):
            if r.get("null_lo") is not None:
                ax.plot([r["null_lo"], r["null_hi"]], [yi, yi], color=GREY, alpha=0.5, linewidth=8, solid_capstyle="butt",
                        label="random directions, 95% range")
            ax.plot([r["lo"], r["hi"]], [yi, yi], color=BLUE, linewidth=2)
            ax.plot(r["est"], yi, "o", color=BLUE, markersize=7, label="estimate, 95% interval")
        ax.axvline(0, color=GREY, linewidth=1)
        ax.set_yticks(y, [r["label"] for r in rows], fontsize=9)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
    handles = {lab: h for ax in axes[:, 0] for h, lab in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), frameon=False, fontsize=8, loc="outside upper right", ncols=2)
    axes[-1, 0].set_xlabel(xlabel)
    _save(fig, path)
