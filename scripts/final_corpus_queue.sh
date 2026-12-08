#!/usr/bin/env bash
# The corpus-matching queue of docs/final-runs-todo.md (items 1, 2, 3), one process at a time:
# the infini-gram API allows one corpus-querying process per IP.
#   1. the 95 unmatched M_base generations          -> data/finalruns/base_match/spans.jsonl
#   2. the 96 steer_mem_* generations of Phase 4c   -> data/phase4/steer/spans.jsonl (appended)
#   3. the random-direction steering arms           -> data/finalruns/steer_rand/spans.jsonl
#      (waits until the GPU stage has written data/finalruns/steer_rand/match.yaml)
# Every step skips generations already matched, so the script can simply be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
echo "[$(date)] 1. base"
$PY -m phase1.run match --config data/finalruns/base_match/match.yaml
echo "[$(date)] 2. steer_mem"
n=$(wc -l < data/phase4/steer/spans.jsonl)
left=$((384 - n))
if [ "$left" -gt 0 ]; then
  $PY -m phase1.run match --config data/phase4/steer/match.yaml --limit "$left"
fi
echo "[$(date)] 3. random-direction steering (waiting for its match.yaml)"
until [ -f data/finalruns/steer_rand/match.yaml ]; do sleep 120; done
$PY -m phase1.run match --config data/finalruns/steer_rand/match.yaml
echo "[$(date)] queue done"
