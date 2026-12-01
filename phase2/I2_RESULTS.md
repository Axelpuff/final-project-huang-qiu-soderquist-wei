# I2 source-vector dry-run results

Run completed on 2026-11-30 from the Phase 1 snapshot dated
2026-11-30 20:23 EST. The snapshot is **not FROZEN**, so this is the requested
dry run and must be repeated after the frozen snapshot is available.

The commands used were:

```bash
mkdir -p data/trackb
cp phase1/snapshot/*.json* data/trackb/
python -m phase2.run token_signals base_logprob --config phase2/config.yaml
python -m phase2.run source_vectors --config phase2/config.yaml
```

## Inputs and result

- 119 matched `olmo_post` generations received token signals.
- 25 matched `olmo_base` generations received token signals.
- 119 `olmo_post` generations received base-model log probabilities.
- 137 events had signals for both the span and negative generations.
- Source-type counts: 108 multi-author reference, 18 single-author prose,
  9 code, and 2 other.
- The fitted vectors cover `multi-author reference`; `human_writer` is true and
  no author-specific vectors met the configured threshold in this snapshot.

## Committed artifacts

- `data/phase2/source_vectors.pt`: fitted I2 source vectors
- `data/phase2/i2.log`: complete I2 run log

SHA-256 for `data/phase2/source_vectors.pt`:
`2811361af30c049e09d921ae78baccf618badbf37bd57a352ad0cfe7945432b8`
