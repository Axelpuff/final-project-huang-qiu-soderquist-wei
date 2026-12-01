# I4 control-vector dry-run results

> **Superseded pending rerun.** This artifact was produced while the deadline
> configuration incorrectly restricted `token_signals` to generations already
> matched in the interim Phase 1 snapshot. That snapshot contained 40 expository
> prompt groups and no conversational groups, so `controls.pt` has no register
> probe. The configuration now collects matched generations plus every
> conversational generation needed by I4. After copying the latest Phase 1
> snapshot, rerun the post-model token signals and then `controls` before using
> register-adjusted Phase 3 results.

Run completed on 2026-11-30 from the Phase 1 snapshot dated
2026-11-30 20:23 EST. The snapshot is **not FROZEN**, so this is the requested
dry run and must be repeated after the frozen snapshot is available.

The command used after generating the shared token-signal inputs was:

```bash
python -m phase2.run controls --config phase2/config.yaml
```

## Result

- Generated 100 random control directions for each configured layer
  (19, 26, 32, 38, and 45).
- Register-prompt counts were 40 expository and 0 conversational.
- The register probe was therefore not fitted in this snapshot; it requires
  both register classes. The random-direction controls are present and usable.

## Committed artifacts

- `data/phase2/controls.pt`: I4 random directions and available register data
- `data/phase2/i4.log`: complete I4 run log

SHA-256 for `data/phase2/controls.pt`:
`777fe2b6f6c9118f5cb91a70700b3bd4b07eb9d28812079352721b9450e79d10`
