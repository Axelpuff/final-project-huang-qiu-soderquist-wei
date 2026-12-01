#!/usr/bin/env bash
# Copy the Phase 1 tables from data/trackb (gitignored) to phase1/snapshot (tracked), so
# groupmates get them with `git pull`. Safe to run while the matching loop is running.
# usage: scripts/snapshot_phase1.sh
set -euo pipefail
cd "$(dirname "$0")/.."
src=data/trackb dst=phase1/snapshot
mkdir -p "$dst"
# The loop rewrites events, labels and the report one after the other; refuse to copy a mix.
n=$(python3 - "$src" <<'PY'
import json, sys
src = sys.argv[1]
rows = lambda f: [json.loads(l) for l in open(f"{src}/{f}") if l.strip().endswith("}")]
n = json.load(open(f"{src}/report.json"))["matched_generations"]
spans, events = rows("spans.jsonl")[:n], rows("events.jsonl")
ok = ({e["gen_id"] for e in events} <= {r["gen_id"] for r in spans}
      and all("status" in s for r in spans for s in r["spans"])
      and sum(s["status"] == "event" for r in spans for s in r["spans"]) == len(events))
sys.exit("tables are mid-update (events, spans and report disagree); run again in a few minutes") if not ok else print(n)
PY
)
cp "$src"/{prompts,gens_olmo_post,gens_olmo_base,events,negatives,labels}.jsonl "$src/report.json" "$dst/"
[ -f "$src/memtest.jsonl" ] && cp "$src/memtest.jsonl" "$dst/"
# spans.jsonl grows one row per generation between table rewrites; keep the rows the tables cover
head -n "$n" "$src/spans.jsonl" > "$dst/spans.jsonl"
cat > "$dst/README.md" <<EOF
# Phase 1 tables, snapshot of $(date '+%a %Y-%m-%d %H:%M %Z')

$n generations matched, $(wc -l < "$dst/events.jsonl") events. Not final until the header says FROZEN
(planned Tue 2026-12-01 10:30); later snapshots only add rows, and \`event_id\`s do not change.

To use, from the repo root:

    mkdir -p data/trackb && cp phase1/snapshot/*.json* data/trackb/

Written by \`scripts/snapshot_phase1.sh\`. Schemas: phase2/README.md section 6.
EOF
echo "snapshot: $n generations, $(wc -l < "$dst/events.jsonl") events -> $dst"
