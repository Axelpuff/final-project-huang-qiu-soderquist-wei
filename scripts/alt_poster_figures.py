"""Figures for poster_alt.tex, the "alternate universe" poster.

Every number is computed here from files committed under data/ (no GPU, no API):

  fig_lede.pdf       share of characters inside events, by character position in the answer
  fig_quilt.pdf      the Marie Curie run: four overlapping events stitched over 344 characters
  fig_rarity.pdf     events by corpus count, and how often greedy decoding re-enters them
  fig_memory.pdf     memorization test by duplication: passages quoted vs. not quoted
  fig_summit.pdf     steering arms: token entropy vs. share of characters reproduced
  fig_perturb.pdf    greedy re-entry of a span after the context before it is changed
  fig_firstedit.pdf  one rewritten phrase: drop on the later verbatim tokens, spans vs. negatives
  fig_gradual.pdf    memorization probe and Assistant projection as a span is paraphrased

Run:  .venv/bin/python scripts/alt_poster_figures.py                  # sepia theme -> figures/alt/
      .venv/bin/python scripts/alt_poster_figures.py --theme gray     # hybrid poster -> figures/hybrid/
      .venv/bin/python scripts/alt_poster_figures.py --theme crimson  # poster_combined -> figures/crimson/
Prints the numbers the posters quote.
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
THEME = sys.argv[sys.argv.index("--theme") + 1] if "--theme" in sys.argv else "sepia"
OUT = ROOT / "figures" / {"gray": "hybrid", "crimson": "crimson"}.get(THEME, "alt")
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style
TL = Path("/usr/local/texlive/2025/texmf-dist/fonts/truetype")
for f in list((TL / "catharsis/cormorantgaramond").glob("*.ttf")) + list((TL / "ndiscovered/cinzel").glob("*.ttf")):
    font_manager.fontManager.addfont(str(f))

if THEME == "crimson":
    # the palette of poster.tex: blue = copied text, orange = uncopied text (matched
    # negatives), crimson = the emphasised bar, white paper, Fira Sans
    PAPER = "#FFFFFF"
    INK = "#1E1E1E"
    MUTED = "#585C62"
    HAIR = "#DCE1E2"
    VERM = "#257DE0"   # copied text
    COBALT = "#F47230" # uncopied text
    GOLD = "#257DE0"   # steering toward the Assistant
    PLUM = "#A51C30"   # steering away from it
elif THEME == "gray":
    # grayscale, with one red thread for copied text; grays are told apart by lightness
    # and every series is labelled directly or in a legend
    PAPER = "#F3F2EF"
    INK = "#1A1A1A"
    MUTED = "#6B6B6B"
    HAIR = "#D7D6D2"
    VERM = "#B3261E"   # copied text
    COBALT = "#5C5C5C"
    GOLD = "#2E2E2E"
    PLUM = "#8E8E8E"
else:
    PAPER = "#F5EFE2"
    INK = "#1C1B33"
    MUTED = "#6E6A7C"
    HAIR = "#D9CFBC"
    VERM = "#C23B22"   # copied text
    COBALT = "#2D5BA6"
    GOLD = "#A0731F"
    PLUM = "#7A3F8E"   # (palette validated: scripts in the dataviz skill, light mode on PAPER)
# emphasised bar vs. the rest (lede, rarity, gate), and the capping arm of the summit
EMPH, BASE, CAP = ("#A51C30", "#257DE0", "#585C62") if THEME == "crimson" else (VERM, COBALT, COBALT)
FIRA = Path("/usr/local/texlive/2025/texmf-dist/fonts/opentype/public/fira")
if THEME == "crimson":
    for f in ("FiraSans-Book.otf", "FiraSans-Bold.otf", "FiraSans-BookItalic.otf", "FiraSans-BoldItalic.otf"):
        font_manager.fontManager.addfont(str(FIRA / f))

plt.rcParams.update({
    "font.family": ["Fira Sans", "DejaVu Sans"] if THEME == "crimson" else ["Cormorant Garamond", "DejaVu Serif"],
    "font.weight": "normal" if THEME == "crimson" else "semibold",
    "font.size": 26,
    "axes.facecolor": PAPER,
    "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.labelweight": "semibold",
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.linewidth": 1.4,
    "xtick.major.width": 1.4,
    "ytick.major.width": 1.4,
    "xtick.major.size": 7,
    "ytick.major.size": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 3 if THEME == "crimson" else 42,  # Fira is CFF: Type 42 would embed it wrongly
})


def L(p):
    return [json.loads(l) for l in open(ROOT / p)]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=HAIR, linewidth=1.2)
    ax.set_axisbelow(True)


events = L("data/phase1/events.jsonl")
post = [e for e in events if e["arm"] == "olmo_post"]
gens = {g["gen_id"]: g for g in L("data/phase1/gens_olmo_post.jsonl")}
spans = [s for s in L("data/phase1/spans.jsonl") if s["gen_id"] in gens]

# ---------------------------------------------------------------- I. the lede
B, W = 12, 100
cov = [0] * B
tot = [0] * B
all_cov = all_tot = 0
for s in spans:
    c = [False] * s["n_chars"]
    for sp in s["spans"]:
        if sp.get("status") == "event":
            for i in range(sp["char_start"], min(sp["char_end"], s["n_chars"])):
                c[i] = True
    all_cov += sum(c)
    all_tot += len(c)
    for b in range(B):
        seg = c[b * W:(b + 1) * W]
        if len(seg) == W:
            cov[b] += sum(seg)
            tot[b] += W
share = [100 * cov[b] / tot[b] for b in range(B)]
overall = 100 * all_cov / all_tot
print(f"[lede] overall {overall:.2f}%  by 100 chars: " + " ".join(f"{x:.1f}" for x in share)
      + f"  gens per bin {[t // W for t in tot]}")

fig, ax = plt.subplots(figsize=(10.6, 5.6))
xs = range(B)
cols = [EMPH if b < 2 else BASE for b in xs]
ax.bar(xs, share, width=0.82, color=cols, edgecolor=PAPER, linewidth=2)
ax.axhline(overall, color=INK, linewidth=1.6, linestyle=(0, (5, 4)))
ax.text(B - 0.5, overall + 0.6, f"all text: {overall:.1f}%", ha="right", va="bottom", fontsize=24, color=INK)
for b in (0, 1):
    ax.text(b, share[b] + 0.5, f"{share[b]:.0f}%", ha="center", va="bottom", fontsize=26, fontweight="bold")
ax.set_xticks([-0.5, 1.5, 3.5, 5.5, 7.5, 9.5, 11.5])
ax.set_xticklabels(["0", "200", "400", "600", "800", "1000", "1200"])
ax.set_xlim(-0.6, B - 0.4)
ax.set_ylim(0, 25)
ax.set_yticks([0, 5, 10, 15, 20, 25])
ax.set_yticklabels([f"{v}%" for v in [0, 5, 10, 15, 20, 25]])
ax.set_xlabel("character position in the answer")
ax.set_ylabel("characters copied")
grid(ax)
fig.tight_layout()
fig.savefig(OUT / "fig_lede.pdf")
plt.close(fig)

# ---------------------------------------------------------------- II. the quilt
by = collections.defaultdict(list)
for e in post:
    by[e["gen_id"]].append(e)
runs = []
for es in by.values():
    es.sort(key=lambda e: e["char_start"])
    cur, end = [es[0]], es[0]["char_end"]
    for e in es[1:]:
        if e["char_start"] < end:
            cur.append(e)
            end = max(end, e["char_end"])
        else:
            runs.append(cur)
            cur, end = [e], e["char_end"]
    runs.append(cur)
multi = [r for r in runs if len(r) > 1]
run_len = lambda r: max(e["char_end"] for e in r) - r[0]["char_start"]
longest = max(runs, key=run_len)
hosts = {e["source_docs"][0]["host"] for e in post if e["source_docs"]}
first_sub = collections.Counter(e["source_docs"][0]["subset"] for e in post if e["source_docs"])
first_wiki = sum(1 for e in post if e["source_docs"] and e["source_docs"][0]["host"] == "en.wikipedia.org")
print(f"[quilt] runs {len(runs)}, stitched runs {len(multi)} holding {sum(len(r) for r in multi)} events; "
      f"longest {run_len(longest)} chars from {len(longest)} events ({gens[longest[0]['gen_id']]['prompt']})")
print(f"[mirrors] distinct first-source hosts {len(hosts)} for {len(post)} events; first subset {dict(first_sub)}; "
      f"en.wikipedia.org first {first_wiki}")

g = gens[longest[0]["gen_id"]]["completion"]
a0 = g.index("**Marie Curie**")
a1 = g.index("(Physics and Chemistry).") + len("(Physics and Chemistry).")
text = g[a0:a1]
threads = [(e["char_start"] - a0, e["char_end"] - a0, e["source_docs"][0]["host"], e["count"]) for e in longest]
for t in threads:
    print("   thread", t)
tcols = ([VERM, "#1A1A1A", "#6E6E6E", "#ABABAB"] if THEME == "gray"
         else ["#257DE0", "#A51C30", "#1E1E1E", "#9AA0A6"] if THEME == "crimson"
         else [VERM, COBALT, GOLD, PLUM])

# crop to the run: from "(born" to the end of the word where the last thread stops
c0 = text.index("(born")
c1 = text.find(" ", max(t[1] for t in threads))
c1 = len(text) if c1 < 0 else c1
text = text[c0:c1]
threads = [(s0 - c0, s1 - c0, host, cnt) for s0, s1, host, cnt in threads]

# wrap into lines by words
FS = 26
maxw = 55
lines, cur, line_start = [], "", 0
for w in text.split(" "):
    cand = (cur + " " + w) if cur else w
    if len(cand) > maxw and cur:
        lines.append((line_start, cur))
        line_start += len(cur) + 1
        cur = w
    else:
        cur = cand
lines.append((line_start, cur))

# layout in inches
FW = 10.6
LINE = 0.40            # text line
TG, TH = 0.075, 0.048  # thread spacing and thickness
ROW = LINE + 4 * TG + 0.16
LEG = 0.95
FH = 0.15 + len(lines) * ROW + LEG
fig = plt.figure(figsize=(FW, FH))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FW)
ax.set_ylim(0, FH)
ax.axis("off")
fig.canvas.draw()
r = fig.canvas.get_renderer()
inv = ax.transData.inverted()
x0 = 0.12


def xat(y, s, k):
    if k <= 0:
        return x0
    t = ax.text(x0, y, s[:k], fontsize=FS, va="baseline", ha="left")
    bb = t.get_window_extent(renderer=r)
    t.remove()
    return inv.transform((bb.x1, bb.y0))[0]


for li, (ls, ltxt) in enumerate(lines):
    y = FH - 0.15 - LINE + 0.08 - li * ROW
    ax.text(x0, y, ltxt, fontsize=FS, va="baseline", ha="left", color=INK)
    for ti, (s0, s1, host, cnt) in enumerate(threads):
        a_, b_ = max(s0, ls), min(s1, ls + len(ltxt))
        if a_ >= b_:
            continue
        xa, xb = xat(y, ltxt, a_ - ls), xat(y, ltxt, b_ - ls)
        yy = y - 0.17 - ti * TG
        ax.add_patch(plt.Rectangle((xa, yy - TH / 2), xb - xa, TH, color=tcols[ti], linewidth=0))
# legend: one swatch per thread, first source host and corpus count
ly = LEG - 0.3
for ti, (s0, s1, host, cnt) in enumerate(threads):
    xx = x0 + (ti % 2) * 5.2
    yy = ly - (ti // 2) * 0.42
    ax.add_patch(plt.Rectangle((xx, yy - 0.04), 0.5, 0.08, color=tcols[ti], linewidth=0))
    ax.text(xx + 0.65, yy, f"{host}  ×{cnt}", fontsize=22, va="center", ha="left", color=INK)
fig.savefig(OUT / "fig_quilt.pdf")
plt.close(fig)

# ---------------------------------------------------------------- III. rarity
perturb = collections.defaultdict(dict)
for row in L("data/phase4/perturb.jsonl"):
    perturb[row["event_id"]][row["perturbation"]] = row
ev_by_id = {e["event_id"]: e for e in post}
bins = [(1, 1, "1"), (2, 10, "2–10"), (11, 100, "11–100"), (101, 10**9, ">100")]
n_ev = [sum(1 for e in post if lo <= e["count"] <= hi) for lo, hi, _ in bins]
re_k, re_n = [], []
for lo, hi, _ in bins:
    ids = [i for i in perturb if "none" in perturb[i] and lo <= ev_by_id[i]["count"] <= hi]
    re_n.append(len(ids))
    re_k.append(sum(perturb[i]["none"]["reproduced"] for i in ids))
counts = sorted(e["count"] for e in post)
print(f"[rarity] events per count bin {n_ev}; greedy re-entry {list(zip(re_k, re_n))}; "
      f"median count {counts[len(counts) // 2]}, max {counts[-1]}")

fig, (a1x, a2x) = plt.subplots(1, 2, figsize=(10.6, 4.7 if THEME in ("gray", "crimson") else 5.4), gridspec_kw={"wspace": 0.42})
xs = range(len(bins))
a1x.bar(xs, n_ev, width=0.72, color=[EMPH, BASE, BASE, BASE], edgecolor=PAPER, linewidth=2)
for x, v in zip(xs, n_ev):
    a1x.text(x, v + 4, str(v), ha="center", va="bottom", fontsize=24)
a1x.set_ylim(0, 210)
a1x.set_title("events", fontsize=26, loc="left", fontweight="bold")
rates = [100 * k / n for k, n in zip(re_k, re_n)]
lo_hi = [wilson(k, n) for k, n in zip(re_k, re_n)]
for x, rt, (lo, hi) in zip(xs, rates, lo_hi):
    c = EMPH if x == 0 else BASE
    a2x.plot([x, x], [100 * lo, 100 * hi], color=c, linewidth=3.2, solid_capstyle="round")
    a2x.plot([x], [rt], "o", color=c, markersize=15, markeredgecolor=PAPER, markeredgewidth=2)
a2x.set_ylim(0, 100)
a2x.set_yticks([0, 25, 50, 75, 100])
a2x.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
a2x.set_xlim(-0.5, len(bins) - 0.5)
a2x.set_title("written again, greedily", fontsize=26, loc="left", fontweight="bold")
for ax in (a1x, a2x):
    ax.set_xticks(list(xs))
    ax.set_xticklabels([b[2] for b in bins], fontsize=22, rotation=0)
    ax.set_xlabel("copies in the corpus", fontsize=24)
    grid(ax)
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.2, top=0.88)
fig.savefig(OUT / "fig_rarity.pdf")
plt.close(fig)

# ---------------------------------------------------------------- IV. memory
mem = [r for r in L("data/phase1/memtest.jsonl") if r["format"] == "raw"]
mbins = [(0, 1, "0–1"), (2, 10, "2–10"), (11, 100, "11–100"), (101, 10**9, ">100")]
res = {}
for em in (True, False):
    res[em] = []
    for lo, hi, _ in mbins:
        x = [r for r in mem if r["emitted"] == em and lo <= r["dup_count"] <= hi]
        res[em].append((sum(bool(r["memorized"]) for r in x), len(x)))
tot_q = (sum(k for k, _ in res[True]), sum(n for _, n in res[True]))
tot_u = (sum(k for k, _ in res[False]), sum(n for _, n in res[False]))
print(f"[memory] quoted {res[True]} total {tot_q}; not quoted {res[False]} total {tot_u}")

fig, ax = plt.subplots(figsize=(10.6, 4.9 if THEME in ("gray", "crimson") else 5.6))
w = 0.36
for j, (em, col, lab) in enumerate([(True, VERM, "passages the Assistant quoted"),
                                    (False, COBALT, "same topics, never quoted")]):
    for i, (k, n) in enumerate(res[em]):
        x = i + (j - 0.5) * w
        v = 100 * k / n
        ax.bar(x, v, width=w * 0.92, color=col, edgecolor=PAPER, linewidth=2, label=lab if i == 0 else None)
        ax.text(x, v + 2, f"{k}/{n}", ha="center", va="bottom", fontsize=21)
ax.set_xticks(range(len(mbins)))
ax.set_xticklabels([b[2] for b in mbins])
ax.set_xlabel("corpus copies of the passage's opening")
ax.set_ylabel("recalled from its\nown prefix" if THEME == "crimson" else "recalled from its own prefix")
ax.set_ylim(0, 80)
ax.set_yticks([0, 20, 40, 60, 80])
ax.set_yticklabels(["0", "20%", "40%", "60%", "80%"])
ax.legend(frameon=False, loc="upper left", fontsize=23, handlelength=1.2)
grid(ax)
fig.tight_layout()
fig.savefig(OUT / "fig_memory.pdf")
plt.close(fig)

# ---------------------------------------------------------------- V. the summit
S = json.load(open(ROOT / "data/phase4/steer/summary.json"))
arms = [("steer_axis_p0.50", "+0.5"), ("steer_axis_p0.25", "+0.25"), ("steer_none", "unsteered"),
        ("steer_axis_m0.25", "−0.25"), ("steer_axis_m0.50", "−0.5")]
pts = [(S[a]["entropy"], 100 * S[a]["matched"]["overlap_rate"], lab) for a, lab in arms]
cap = (S["steer_cap_q25"]["entropy"], 100 * S["steer_cap_q25"]["matched"]["overlap_rate"])
for (h, r_, lab) in pts:
    print(f"[summit] {lab:>9}: entropy {h:.3f}  reproduced {r_:.1f}%")
print(f"[summit] capping: entropy {cap[0]:.3f} reproduced {cap[1]:.1f}%")
for a in ("steer_mem_p0.50", "steer_mem_m0.50"):
    print(f"[summit] {a}: entropy {S[a]['entropy']:.3f}, logprob {S[a]['logprob']:.3f} (not corpus-matched)")

fig, ax = plt.subplots(figsize=(10.6, 5.3 if THEME in ("gray", "crimson") else 6.2))
ax.plot([p[0] for p in pts], [p[1] for p in pts], color=MUTED, linewidth=2, zorder=1)
for h, r_, lab in pts:
    toward = lab.startswith("+")
    c = INK if lab == "unsteered" else (GOLD if toward else PLUM)
    ax.plot([h], [r_], "o", color=c, markersize=17, markeredgecolor=PAPER, markeredgewidth=2.5, zorder=3)
off = {"+0.5": (-0.035, -0.6, "right"), "+0.25": (-0.035, -0.6, "right"), "unsteered": (0.035, 0.1, "left"),
       "−0.25": (0.035, 0.3, "left"), "−0.5": (0.0, 1.0, "center")}
for h, r_, lab in pts:
    dx, dy, ha = off[lab]
    txt = lab
    ax.text(h + dx, r_ + dy, txt, ha=ha, va="bottom", fontsize=24, fontweight="bold" if lab == "unsteered" else "semibold")
ax.plot([cap[0]], [cap[1]], "D", color=CAP, markersize=13, markeredgecolor=PAPER, markeredgewidth=2, zorder=3)
ax.text(cap[0] + 0.035, cap[1] - 0.9, "capping", ha="left", va="top", fontsize=22, color=INK)
ax.text(0.33, 17.3, "toward the Assistant", color=GOLD, fontsize=23, ha="left", fontstyle="italic", fontweight="bold")
ax.text(1.36, 4.2, "away from it", color=PLUM, fontsize=23, ha="right", fontstyle="italic", fontweight="bold")
ax.set_xlim(0.3, 1.4)
ax.set_ylim(0, 19)
ax.set_yticks([0, 5, 10, 15])
ax.set_yticklabels(["0", "5%", "10%", "15%"])
ax.set_xlabel("mean token entropy of the steered text (nats)")
ax.set_ylabel("characters copied")
grid(ax, "both")
fig.tight_layout()
fig.savefig(OUT / "fig_summit.pdf")
plt.close(fig)
# ---------------------------------------------------------------- VI. the gate (prefix perturbation)
rows = [("near_1", "1 token just before"), ("near_4", "4 tokens just before"),
        ("far_1", "1 token, 16+ earlier"), ("far_4", "4 tokens, 16+ earlier"),
        ("prompt_swap", "another span's prompt"), ("truncate_32", "last 32 tokens, no chat"),
        ("truncate_8", "last 8 tokens, no chat")]
base_ids = [i for i in perturb if perturb[i].get("none", {}).get("reproduced")]
gate = []
for key, lab in rows:
    xs_ = [perturb[i][key] for i in base_ids if key in perturb[i]]
    k, n = sum(x["reproduced"] for x in xs_), len(xs_)
    gate.append((lab, k, n))
    print(f"[gate] {lab:>26}: {k}/{n}")
print(f"[gate] untouched context re-enters {len(base_ids)} of {sum(1 for i in perturb if 'none' in perturb[i])}")
fig, ax = plt.subplots(figsize=(10.6, 5.4))
for j, (lab, k, n) in enumerate(gate):
    y = len(gate) - 1 - j
    v = 100 * k / n
    lo, hi = wilson(k, n)
    c = EMPH if j < 2 else BASE
    ax.barh(y, v, height=0.68, color=c, edgecolor=PAPER, linewidth=2)
    ax.plot([100 * lo, 100 * hi], [y, y], color=INK, linewidth=2)
    ax.text(max(v, 100 * hi) + 2, y, f"{k}/{n}", va="center", ha="left", fontsize=22)
ax.set_yticks(range(len(gate)))
ax.set_yticklabels([g[0] for g in gate][::-1], fontsize=23)
ax.set_xlim(0, 112)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
ax.set_xlabel("spans written out again in full, greedily")
grid(ax, "x")
fig.tight_layout()
fig.savefig(OUT / "fig_perturb.pdf")
plt.close(fig)

# ---------------------------------------------------------------- VII. the first edit
fe = json.load(open(ROOT / "data/phase4/first_edit_olmo_post.json"))
print(f"[first edit] pairs {fe['n_pairs']} (groups {fe['n_groups']}), probe layer {fe['probe_layer']}")
fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.9 if THEME in ("gray", "crimson") else 4.4), sharey=True, gridspec_kw={"wspace": 0.12})
for ax, (meas, title) in zip(axs, [("probe_logit", "memorization probe"), ("logprob", "log-probability")]):
    for y, (grp, lab, c) in enumerate([("negative", "uncopied text", COBALT), ("positive", "copied span", VERM)]):
        d = fe["measures"][meas][grp]
        ax.plot([d["lo"], d["hi"]], [y, y], color=c, linewidth=3.5, solid_capstyle="round")
        ax.plot([d["est"]], [y], "o", color=c, markersize=17, markeredgecolor=PAPER, markeredgewidth=2.5)
        ax.text(d["est"], y + 0.3, f"{d['est']:.2f}", ha="center", va="bottom", fontsize=23)
        print(f"[first edit] {meas} {grp}: {d['est']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]")
    ax.set_title(title, fontsize=25, fontweight="bold", loc="left")
    ax.set_xlim(-0.02, 0.72)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6"])
    ax.set_ylim(-0.6, 1.9)
    grid(ax, "x")
axs[0].set_yticks([0, 1])
axs[0].set_yticklabels(["uncopied", "copied"])
fig.supxlabel("drop on the later, unchanged tokens after one rewritten phrase", fontsize=23, y=0.015)
fig.subplots_adjust(left=0.17, right=0.98, top=0.87, bottom=0.3 if THEME in ("gray", "crimson") else 0.24)
fig.savefig(OUT / "fig_firstedit.pdf")
plt.close(fig)

# ---------------------------------------------------------------- VIII. not a switch
cv = json.load(open(ROOT / "data/phase4/curves_olmo_post.json"))
fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"wspace": 0.38})
for ax, (key, title) in zip(axs, [("span.mem_logreg", "memorization probe"), ("span.axis", "Assistant projection")]):
    mc = cv[key]["mean_curve"]
    a, d = mc["alpha"], mc["delta"]
    end = d[-1]
    ax.step([0, 0.1, 1.0], [0, end, end], where="post", color=MUTED, linewidth=2, linestyle=(0, (5, 4)))
    ax.plot(a, d, color=VERM, linewidth=3.2)
    ax.plot(a, d, "o", color=VERM, markersize=8)
    ax.set_title(title, fontsize=25, fontweight="bold", loc="left")
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["none", "half", "all"], fontsize=22)
    ax.axhline(0, color=HAIR, linewidth=1.2)
    grid(ax)
    print(f"[gradual] {key}: change at full paraphrase {end:+.2f} ({cv[key]['n_events']} spans, "
          f"{cv[key]['n_families']} families)")
axs[0].text(0.14, cv["span.mem_logreg"]["mean_curve"]["delta"][-1] * 0.6, "if it were\na switch", color=MUTED,
            fontsize=21, fontstyle="italic", va="top", linespacing=0.9)
axs[0].set_ylabel("change over the span", fontsize=23)
fig.supxlabel("share of phrases rewritten", fontsize=23, y=0.02)
fig.subplots_adjust(left=0.14, right=0.98, top=0.88, bottom=0.24)
fig.savefig(OUT / "fig_gradual.pdf")
plt.close(fig)

# ---------------------------------------------------------------- the GPTZero post, cropped
if THEME in ("gray", "crimson"):
    from PIL import Image
    tw = ROOT / "assets/gptzero_tweet.png"
    if tw.exists():
        im = Image.open(tw)
        im.crop((0, 0, im.width, 1795)).save(OUT / "tweet_crop.png")  # drop the reply/like row

print("wrote", sorted(p.name for p in OUT.iterdir()))
