"""Write a sheet of events that have no hand label for generic phrasing yet.

    python scripts/generic_sheet.py [--phase1 data/trackb]

Reads events.jsonl and the generations from --phase1, skips every event_id that already
has a y/n in a phase3/label_check_*.csv or phase3/generic_labels_*.csv, and writes the
rest to phase3/generic_labels_<timestamp>.csv. Run it again after the freeze: only the
events added since then appear. Instructions for the labeller: phase3/README.md, P3-3b.
"""
import argparse
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COL = "YOUR_generic_phrasing (y/n)"


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default="data/trackb")
    p1 = ROOT / ap.parse_args().phase1
    done = set()
    for f in sorted((ROOT / "phase3").glob("label_check_*.csv")) + sorted((ROOT / "phase3").glob("generic_labels_*.csv")):
        done |= {r["event_id"] for r in csv.DictReader(open(f, newline="")) if r.get(COL, "").strip()}
    gens = {g["gen_id"]: g["completion"] for f in sorted(p1.glob("gens_*.jsonl")) for g in rows(f)}
    todo = [e for e in rows(p1 / "events.jsonl") if e["event_id"] not in done]
    todo.sort(key=lambda e: (e["arm"] != "olmo_post", e["prompt"], e["char_start"]))     # M_post first, a prompt's events together
    out = ROOT / "phase3" / f"generic_labels_{time.strftime('%Y%m%d-%H%M')}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["event_id", "arm", "prompt", "span", "span_in_output", "corpus_count", "source_host", "source_snippet", COL, "YOUR_notes"])
        for e in todo:
            y, a, b = gens[e["gen_id"]], e["char_start"], e["char_end"]
            ctx = ("..." if a > 120 else "") + y[max(0, a - 120):a] + "[[" + y[a:b] + "]]" + y[b:b + 120] + ("..." if b + 120 < len(y) else "")
            doc = (e.get("source_docs") or [{}])[0]
            w.writerow([e["event_id"], e["arm"], e["prompt"], e["text"], ctx, e["count"], doc.get("host") or doc.get("subset") or "",
                        doc.get("snippet") or "", "", ""])
    print(f"{len(todo)} events without a label ({len(done)} already labelled) -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
