# Phase 2 instrument validation

Validation record for the four instruments of [`phase2/README.md`](../phase2/README.md),
built on `allenai/OLMo-2-0325-32B-Instruct` in bfloat16 on one H200. Layers are
19, 26, 32, 38 and 45 of 64; 38 is the primary layer.

## Which run produced which file

| File | Run | Numbers below from |
|---|---|---|
| `data/phase2/axis.pt`, `axis/*.jsonl`, `i1.log` | I1: `python -m phase2.run axis_generate axis_judge axis_acts axis axis_steer` (no Phase 1 input) | `axis.pt`, `i1.log` |
| `data/phase2/mem_probe.pt` | I3, fitted on the final Phase 1 tables (436 M_post events) | `mem_probe.pt` |
| `data/phase2/controls.pt` | I4, after the WildChat and ELI5 generations had token signals | `controls.pt` |
| `data/phase2/source_vectors.pt`, `i2.log` | I2, on an earlier 137-event version of the Phase 1 tables; not rebuilt | `source_vectors.pt` |
| `data/phase2/i3.log`, `i4.log` | console output of the earlier I3 and I4 runs on the same 137 events; superseded | not used |

The earlier I3 run (`i3.log`: 137 events, 31 groups) chose layer 38 for the probe; the
refit on the final tables chose layer 45. The earlier I4 run (`i4.log`) had no
conversational generations with token signals and so fitted no register probe.

SHA-256 of `axis.pt`: `b23dfbb65b8d3ce21c12d82151f8592495efa2fbddac0664bf9b9b585b2e947b`.

## I1. Assistant axis

### Counts

| Item | Count |
|---|---|
| Generated responses (`axis/responses.jsonl`) | 2,860: 200 default (5 system prompts × 40 questions), 2,400 from 40 train roles × 2 prompts × 30 questions, 200 from 10 held-out roles × 2 prompts × 10 questions, 60 from `human_writer` |
| Judged role responses (`axis/scores.jsonl`) | 2,660, of which 2,099 scored 3 (fully role-playing) |
| Role vectors | 41: all 40 train roles reached ≥ 10 kept responses, plus `human_writer` (not part of the axis) |
| Steering responses and judgments | 140 each (7 values of β × 20 questions) |

Time on one H200 (`i1.log`): generation 12.5 min, judging 3.7 min, activations 3.2 min.

### Separation of held-out responses

AUROC of the projection on `â^ℓ`: held-out default responses against held-out role
responses. "Score-3 roles" keeps only role responses the judge scored 3.

| Layer | AUROC, score-3 roles | AUROC, all role responses | Mean residual norm, default responses |
|---:|---:|---:|---:|
| 19 | 0.890 | 0.871 | 23.90 |
| 26 | 0.929 | 0.914 | 27.03 |
| 32 | 0.920 | 0.898 | 20.95 |
| **38** | **0.945** | **0.922** | **22.82** |
| 45 | 0.938 | 0.917 | 38.04 |

Layer 38 has the best score-3 AUROC and is the primary layer. (The rule takes the most
central layer within 0.01 of the best; layer 45, at 0.938, is less central.)

### Steering

`β × 22.82 × â` added at layer 38 while answering 20 questions; the judge scores the
reply 0 (Assistant) to 3 (another persona), and incoherent replies separately.

| β | Mean non-Assistant score | Incoherent | n |
|---:|---:|---:|---:|
| −1.00 | 2.85 | 0.00 | 20 |
| −0.50 | 2.00 | 0.00 | 20 |
| −0.25 | 0.80 | 0.00 | 20 |
| 0.00 | 0.00 | 0.00 | 20 |
| +0.25 | 0.05 | 0.00 | 20 |
| +0.50 | 0.00 | 0.00 | 20 |
| +1.00 | 0.32 | 0.05 | 20 |

Steering against the axis moves the model away from the Assistant in proportion to β;
steering along it leaves the persona in place up to β = +0.5. At β = +1 one reply in 20
is incoherent.

## I2. Source and human-writer vectors

From `source_vectors.pt`, built on the 137 M_post events of the earlier table version:

- Events per LLM-labelled source type: 108 multi-author reference, 18 single-author prose,
  9 code, 2 other. Only multi-author reference reaches the 30-event threshold, so
  `source_type` holds that one vector; `all` is the mean over all 137 events.
- No author vectors: no named author has more than one event.
- `human_writer` is present. It is the I1 role vector of `human_writer` minus the default
  mean, so it does not depend on the events.

## I3. Memorization signal

From `mem_probe.pt`: 436 M_post events in 130 groups (events sharing a source document or
a prompt), 9,060 span tokens against 9,490 negative-window tokens. Held-out AUROC with
95% bootstrap intervals over groups, 5 folds by group:

| Layer | Logistic probe | Mean-difference direction |
|---:|---|---|
| 19 | 0.710 [0.688, 0.734] | 0.735 [0.717, 0.753] |
| 26 | 0.704 [0.679, 0.726] | 0.726 [0.710, 0.744] |
| 32 | 0.727 [0.704, 0.750] | 0.722 [0.706, 0.740] |
| 38 | 0.739 [0.718, 0.761] | 0.740 [0.723, 0.757] |
| **45** | **0.753 [0.732, 0.775]** | **0.773 [0.755, 0.791]** |

Baselines on the same tokens: M_post log-probability 0.673 [0.659, 0.684]; negative
entropy 0.679 [0.666, 0.691]. M_base log-probability was not evaluated here.

The logistic probe beats log-probability at every layer; its best layer is 45, so
`m_t` = probe and `best_layer` = 45. The best layer is chosen on the same cross-validated
numbers, which favours the probe slightly.

## I4. Controls

From `controls.pt`:

- 100 random unit directions per layer.
- Register probe trained on 40 expository prompts (encyclopedia, tutorial) and 150
  conversational prompts (WildChat, ELI5), folds by prompt. Held-out AUROC with 95%
  intervals:

| Layer | Logistic probe | Mean-difference direction |
|---:|---|---|
| 19 | 0.977 [0.963, 0.988] | 0.881 [0.852, 0.908] |
| 26 | 0.982 [0.969, 0.992] | 0.934 [0.902, 0.958] |
| 32 | 0.976 [0.959, 0.988] | 0.906 [0.872, 0.933] |
| 38 | 0.991 [0.981, 0.997] | 0.922 [0.892, 0.947] |
| 45 | 0.988 [0.979, 0.995] | 0.922 [0.888, 0.950] |

## Directions compared with the axis

Cosine similarity with `â^ℓ`, computed from the committed files:

| Layer | Register, logistic | Register, mean difference | I3 logistic | I3 mean difference | Human writer |
|---:|---:|---:|---:|---:|---:|
| 19 | 0.17 | 0.32 | 0.01 | 0.02 | −0.76 |
| 26 | 0.15 | 0.30 | 0.01 | 0.05 | −0.71 |
| 32 | 0.14 | 0.39 | 0.01 | 0.09 | −0.76 |
| 38 | 0.19 | 0.46 | 0.03 | 0.11 | −0.77 |
| 45 | 0.14 | 0.41 | 0.00 | 0.07 | −0.74 |

The logistic register direction is nearly orthogonal to the axis, so removing it
(Phase 3's `p_noreg`) changes little; the mean-difference register direction shares more
of it. This is the reason for the extra register check in
`scripts/axis_controls_check.py`. The human-writer vector points largely away from the
Assistant, as expected of a non-Assistant persona.
