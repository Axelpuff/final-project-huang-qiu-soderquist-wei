# I3 memorization-probe dry-run results

Run completed on 2026-11-30 from the Phase 1 snapshot dated
2026-11-30 20:23 EST. The snapshot is **not FROZEN**, so this is the requested
dry run and must be repeated after the frozen snapshot is available.

The command used after generating the shared token-signal inputs was:

```bash
python -m phase2.run mem_probe --config phase2/config.yaml
```

## Inputs and result

- 137 events had signals for both the span and negative generations.
- The fit used 31 document/prompt groups and 2,827 positive plus 2,976
  negative tokens.
- Logistic-regression AUROC was highest at layer 38: 0.7481
  (bootstrap interval 0.7211--0.7760).
- Mean-difference AUROC was highest at layer 45: 0.7598
  (bootstrap interval 0.7323--0.7857).
- M_post token log-probability AUROC (the baseline the probe has to beat): 0.6579
  (0.6342--0.6815). The M_base log-probability was not evaluated in I3.
- Negative-entropy AUROC: 0.6649 (0.6413--0.6893).
- The selected memorization statistic is the probe at layer 38.

## Committed artifacts

- `data/phase2/mem_probe.pt`: fitted I3 probes and bootstrap statistics
- `data/phase2/i3.log`: complete I3 run log

SHA-256 for `data/phase2/mem_probe.pt`:
`eb24762efeda4e28c8347fbe3112fa4dd0aa8741cb33df681fb365d3ac1c3f80`
