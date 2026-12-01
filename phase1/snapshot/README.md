# Phase 1 tables, snapshot of Tue 2026-12-01 15:12 EST

386 generations matched, 484 events. Not final until the header says FROZEN
(planned Tue 2026-12-01 10:30); later snapshots only add rows, and `event_id`s do not change.

To use, from the repo root:

    mkdir -p data/trackb && cp phase1/snapshot/*.json* data/trackb/

Written by `scripts/snapshot_phase1.sh`. Schemas: phase2/README.md section 6.
