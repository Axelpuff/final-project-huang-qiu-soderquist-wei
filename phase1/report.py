"""Phase 1 summary: reproduction rates, event counts, RQ5 matched pairs, and the
exit-criterion check."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

TIERS = [50, 100, 250, 1000]


def overlap_stats(gens: dict[str, dict], span_rows: list[dict], l_chars: int) -> dict:
    """Aerni et al.'s overlap rate (share of characters inside matches of >= L
    chars, prompt copies removed, boilerplate *included*) per arm."""
    acc = defaultdict(lambda: {"gens": 0, "chars": 0, "covered": 0, **{f"gens_ge{t}": 0 for t in TIERS}})
    for row in span_rows:
        a = acc[gens[row["gen_id"]]["arm"]]
        a["gens"] += 1
        a["chars"] += row["n_chars"]
        keep = [s for s in row["spans"] if s["n_chars"] >= l_chars and s["n_chars"] - s["prompt_lcs"] >= l_chars]
        covered = set()
        for s in keep:
            covered.update(range(s["char_start"], s["char_end"]))
        a["covered"] += len(covered)
        longest = max((s["n_chars"] for s in keep), default=0)
        for t in TIERS:
            a[f"gens_ge{t}"] += longest >= t
    return {arm: {**a, "overlap_rate": round(a["covered"] / max(1, a["chars"]), 4)} for arm, a in acc.items()}


def matched_pairs(mem_rows: list[dict], fmt: str) -> list[tuple[dict, dict]]:
    """Greedy 1:1 matching of emitted to non-emitted memorized documents on
    corpus subset, duplication-count decade and document-length octave."""
    def key(r):
        return (r["subset"], int(math.log10(max(1, r["dup_count"]))), int(math.log2(max(1, r["doc_len"] or 1))))
    mem = [r for r in mem_rows if r["format"] == fmt and r["memorized"]]
    pool = defaultdict(list)
    for r in mem:
        if not r["emitted"]:
            pool[key(r)].append(r)
    pairs = []
    for r in mem:
        if r["emitted"] and pool[key(r)]:
            pairs.append((r, pool[key(r)].pop()))
    return pairs


def build_report(cfg: dict, gens: dict[str, dict], span_rows: list[dict], events: list[dict],
                 negatives: list[dict], labels: list[dict], mem_rows: list[dict], corpus_stats: dict) -> dict:
    ec, l_chars = cfg["exit"], cfg["match"]["L_chars"]
    lab = {l["event_id"]: l for l in labels}
    by_arm = Counter(e["arm"] for e in events)
    tiers = {arm: {f"ge{t}": sum(1 for e in events if e["arm"] == arm and e["n_chars"] >= t) for t in TIERS}
             for arm in by_arm}
    by_type = Counter(lab[e["event_id"]]["source_type"] for e in events if e["event_id"] in lab)
    statuses = Counter(s.get("status", "unclassified") for r in span_rows for s in r["spans"])
    mem = {}
    for fmt in sorted({r["format"] for r in mem_rows}):
        rs = [r for r in mem_rows if r["format"] == fmt]
        mem[fmt] = {"tested": len(rs), "emitted_tested": sum(r["emitted"] for r in rs),
                    "D_mem": sum(r["memorized"] for r in rs),
                    "D_mem_and_emit": sum(r["memorized"] and r["emitted"] for r in rs),
                    "D_mem_not_emit": sum(r["memorized"] and not r["emitted"] for r in rs),
                    "matched_pairs": len(matched_pairs(mem_rows, fmt))}
    post = [e for e in events if e.get("role") != "base"]        # the criterion is defined on M_post (spec 5.1)
    n_long = sum(1 for e in post if e["n_chars"] >= ec["long_chars"])
    post_types = Counter(lab[e["event_id"]]["source_type"] for e in post if e["event_id"] in lab)
    types_ok = [t for t, c in post_types.items() if c >= ec["min_per_type"]]
    best_pairs = max((m["matched_pairs"] for m in mem.values()), default=0)
    checks = {
        f"events >= {ec['n_min']}": len(post) >= ec["n_min"],
        f"events >= {ec['long_chars']} chars >= {ec['n_min_long']}": n_long >= ec["n_min_long"],
        f">= {ec['min_types']} source types with >= {ec['min_per_type']} events": len(types_ok) >= ec["min_types"],
        f"RQ5 matched pairs >= {ec['min_pairs']}": best_pairs >= ec["min_pairs"],
    }
    total_tokens = sum(r["n_tokens"] for r in span_rows)
    return {
        "generations": dict(Counter(g["arm"] for g in gens.values())),
        "matched_generations": len(span_rows),
        "overlap": overlap_stats(gens, span_rows, l_chars),
        "span_status": dict(statuses),
        "events": {"total": len(events), "by_arm": dict(by_arm), "by_length_tier": tiers,
                   "by_source_type": dict(by_type), "labelled": len([e for e in events if e["event_id"] in lab])},
        "negatives": {"total": len(negatives), "from_sibling": sum(not n["same_generation"] for n in negatives)},
        "memtest": mem,
        "corpus_queries": {**corpus_stats, "output_tokens_matched": total_tokens},
        "exit_criterion": {"checks": checks, "met": all(checks.values())},
    }
