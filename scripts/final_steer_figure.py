"""Figure for the revised report: reproduction rate against entropy for every steering arm.

Reads data/finalruns/summary.json (scripts/final_summary.py) and writes figures/steer_arms.pdf.
Each arm is 48 generations (24 prompts x 2). The gray band spans the six random-direction arms.
The two black points are the two independent unsteered draws (steer_none, steer_none_r2).
Run:  .venv/bin/python scripts/final_steer_figure.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ARMS = {k: v for k, v in json.loads((ROOT / "data/finalruns/summary.json").read_text())["steering"].items()
        if "entropy" in v}            # drops steer_none_pooled, which is a rate only

# family -> (colour, marker, legend label); colours validated with the dataviz palette checker
FAMILY = {
    "none": ("#1f1f1f", "o", "unsteered"),
    "axis": ("#f47230", "o", "Assistant axis"),
    "cap": ("#f47230", "D", "activation capping"),
    "mem": ("#6a4ce2", "s", "memorization probe"),
    "regmd": ("#00b894", "^", "register (mean diff.)"),
    "rand": ("#9a9a9a", "o", "random (3 directions)"),
}


def family(name: str) -> str:
    for f in ("axis", "cap", "mem", "regmd", "rand"):
        if f in name:
            return f
    return "none"


def label(name: str) -> str:
    if name == "steer_none":
        return "none"
    if name == "steer_none_r2":
        return "none (2nd)"
    n = name.removeprefix("steer_")
    if n == "cap_q25":
        return "cap"
    base, dose = n.rsplit("_", 1)
    sign = "+" if dose[0] == "p" else "−"
    return f"{sign}{dose[1:]}" if base == "axis" else f"{ {'mem': 'mem', 'regmd': 'reg'}[base]} {sign}"


# label offsets (points) where the default would collide
OFFSET = {"steer_axis_p0.25": (-24, -2), "steer_cap_q25": (-6, -11), "steer_none": (5, 2),
          "steer_mem_p0.50": (-7, 5), "steer_axis_p0.50": (-6, -11)}


def main():
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    rand = [v["overlap_rate"] * 100 for k, v in ARMS.items() if family(k) == "rand"]
    ax.axhspan(min(rand), max(rand), color="#e6e6e6", lw=0, zorder=0)
    ax.text(1.35, min(rand) + 0.3, "range of the 6 random arms", ha="right", va="bottom", fontsize=6.5,
            color="#6b6b6b")
    seen = set()
    for k, v in ARMS.items():
        f = family(k)
        col, mk, lab = FAMILY[f]
        x, y = v["entropy"], v["overlap_rate"] * 100
        ax.scatter(x, y, s=26, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=3,
                   label=None if f in seen else lab)
        seen.add(f)
        if f != "rand":
            ax.annotate(label(k), (x, y), xytext=OFFSET.get(k, (4, 2)), textcoords="offset points", fontsize=6.5,
                        color="#3a3a3a")
    ax.set_xlabel("mean token entropy of the steered text (nats)", fontsize=7.5)
    ax.set_ylabel("characters in corpus matches (%)", fontsize=7.5)
    ax.tick_params(labelsize=7, length=2, color="#9a9a9a")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9a9a9a")
        ax.spines[s].set_linewidth(0.6)
    ax.set_ylim(-0.8, 16.5)
    ax.set_xlim(0.33, 1.4)
    ax.legend(fontsize=6.3, frameon=False, loc="lower left", handletextpad=0.2, borderaxespad=0.3)
    fig.tight_layout(pad=0.3)
    out = ROOT / "figures/steer_arms.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
