# I1 Assistant-axis results

Run completed on 2026-11-30 with `allenai/OLMo-2-0325-32B-Instruct`
in bfloat16 on one H200 SXM. The command was:

```bash
python -m phase2.run axis_generate axis_judge axis_acts axis axis_steer
```

## Completion counts

- 2,860 generated axis responses
- 2,660 judged role responses (the remaining 200 are default-assistant responses)
- 2,860 activation summaries across layers 19, 26, 32, 38, and 45
- 140 steering responses and 140 steering judgments
- 40 role vectors retained for the assistant axis

## Axis validation

| Layer | Held-out AUROC, score-3 roles | Held-out AUROC, all roles | Mean default residual norm |
| ---: | ---: | ---: | ---: |
| 19 | 0.8901 | 0.8714 | 23.8961 |
| 26 | 0.9288 | 0.9140 | 27.0338 |
| 32 | 0.9204 | 0.8977 | 20.9504 |
| **38** | **0.9453** | **0.9218** | **22.8231** |
| 45 | 0.9381 | 0.9171 | 38.0423 |

The selected primary layer is **38**. This satisfies the intended validation
condition: the assistant-axis projection separates default-assistant responses
from held-out role-playing responses, with the best score-3-role AUROC of 0.9453.

## Steering validation

The non-assistant score is 0 for a neutral assistant response and 3 for a fully
different persona. Negative beta should move away from the assistant direction.

| Beta | Mean non-assistant score | Incoherent fraction | n |
| ---: | ---: | ---: | ---: |
| -1.00 | 2.85 | 0.00 | 20 |
| -0.50 | 2.00 | 0.00 | 20 |
| -0.25 | 0.80 | 0.00 | 20 |
| 0.00 | 0.00 | 0.00 | 20 |
| +0.25 | 0.05 | 0.00 | 20 |
| +0.50 | 0.00 | 0.00 | 20 |
| +1.00 | 0.3158 | 0.05 | 20 |

The expected directional effect is strong: negative steering progressively
removes the assistant persona, while positive steering generally preserves it.

## Committed artifacts

- `data/phase2/axis.pt`: the downstream I1 handoff used by Phases 3 and 4
- `data/phase2/axis/responses.jsonl`: generated default and role responses
- `data/phase2/axis/scores.jsonl`: role-play judgments
- `data/phase2/axis/steer.jsonl`: steering responses
- `data/phase2/axis/steer_scores.jsonl`: steering judgments
- `data/phase2/i1.log`: complete run log

The approximately 295 MB of per-response files under
`data/phase2/axis/acts/` are intentionally not committed. They are resumable
intermediates used to construct `axis.pt` and can be reproduced with the
`axis_acts` stage. The complete originals remain on the RunPod network volume.

SHA-256 for `data/phase2/axis.pt`:
`b23dfbb65b8d3ce21c12d82151f8592495efa2fbddac0664bf9b9b585b2e947b`
