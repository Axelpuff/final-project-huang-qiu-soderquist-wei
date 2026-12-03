# Phase 4: Interventions (RQ4)

Phase 4 changes the input or the residual stream and records how the Phase 2 instruments
(Assistant projection `p`, memorization signal `m`) and reproduction itself respond. It
implements §5.4 of [`docs/experiment-plan.md`](../docs/experiment-plan.md). Installation and
API keys: [top-level README](../README.md).

| | Intervention | Question | Needs |
|---|---|---|---|
| 4a | Interpolation: the span is rewritten phrase by phrase, from verbatim (α = 0) to a paraphrase (α = 1) | Do `m` and `p` change discretely or gradually with α? Does one edit lower `m` on the rest of a reproduced span more than on matched non-reproduced text? | events, `axis.pt`, `mem_probe.pt`; GPU |
| 4b | Prefix perturbation: the context before the span's onset is changed and the model continues greedily | Does the model still enter the span? | events; GPU |
| 4c | Steering along the Assistant axis, activation capping, and the converse (steering along the memorization direction) | Does moving the persona change the reproduction rate? Does pushing "memorized" move `p`? | events, `axis.pt`, `mem_probe.pt`; GPU, then the corpus API |
| 4d | Ablation of memorization components | | not done (optional in the plan; Phase 2 found no localized components) |

## Running it

Inputs: the frozen Phase 1 tables in `data/phase1/` (`events.jsonl`, `negatives.jsonl`,
`gens_olmo_post.jsonl`), Phase 2's `data/phase2/axis.pt` (required), `mem_probe.pt` and
`source_vectors.pt` (their directions are added when present), and the human paraphrases in
`annotations/human_paraphrases.jsonl`. Phase 1 tables are only read. 4a and 4b use the events of
`olmo_post` after `common.select_events`: an event that overlaps a longer event of the same
generation is dropped, so that events are distinct units for the bootstrap (355 of 436).

```bash
P="python -m phase4.run"            # --config phase4/config.yaml by default
$P paraphrase                       # CPU, OPENROUTER_API_KEY: LLM paraphrases of spans and matched negatives
$P interp perturb                   # GPU (one 80 GB card; M_post is loaded once for both)
$P curves                           # CPU
$P steer                            # GPU: 384 steered generations (see below before running)
python -m phase1.run match --config data/phase4/steer/match.yaml --limit 288   # corpus API, ~17 h
$P steer_summary                    # CPU
```

- Every stage skips what is already on disk; after an interruption run the same command again.
  Stages given together share the loaded model.
- `paraphrase` only asks about events without a cached reply. `data/phase4/paraphrases.jsonl`
  and `negative_paraphrases.jsonl` are in git, so on the frozen tables it makes no API calls.
- `steer` samples at temperature 0.7: a second run gives different generations, which would then
  need matching again. The first run fixes its prompts in `steer/prompts.jsonl`; later runs reuse
  them and only finish what is missing. If `axis.pt`, `mem_probe.pt` or `steer.n_prompts` change,
  delete `data/phase4/steer/` and start again.
- The matching step queries the infini-gram API, whose allowance is per IP: run **one**
  corpus-querying process at a time, never alongside Phase 1's own matching. `--limit` counts
  one call, so after a restart subtract what is already matched. Stop at multiples of 48, or
  `steer_summary` compares arms over different prompts.
- If `mem_probe.pt` changes, delete `interp.jsonl`, `first_edit_pairs_olmo_post.jsonl` and
  `first_edit_olmo_post.json` and rerun `interp` and `curves` (`perturb` does not use it). The
  same holds for `interp.unit_words`, the paraphrasers, or a replaced paraphrase: member ids do
  not include the paraphrase text, so old rows would be kept.
- `curves` and `steer_summary` run on a CPU from the files in git alone.
- Optional, not part of the results: `$P paraphrase interp perturb curves --arm olmo_base` runs
  4a and 4b on M_base's own events. Its projections are M_base activations on directions fitted
  on M_post, so they are only comparable with the `olmo_post` curves.

Rough cost (not timed precisely): `interp` and `perturb` one to two hours on one H200, `steer`
under an hour; `paraphrase` a few cents; matching 288 generations at ~17 per hour.

## Outputs

Under `data/phase4/`. "Git" marks the files that are committed.

| File | Contents | Git |
|---|---|---|
| `paraphrases.jsonl` | LLM paraphraser replies `{event_id, source, text}` (710) | yes |
| `negative_paraphrases.jsonl` | one reply per matched negative window, first paraphraser (355) | yes |
| `human_todo.jsonl` | sheet for writing human paraphrases, rewritten on every `paraphrase` run | no |
| `interp.jsonl` | one row per family member: `event_id, source, order, k, K, alpha, region, span, kept, kept_segs` (32 MB) | yes |
| `first_edit_pairs_olmo_post.jsonl` | per-pair scores, edit locations and aligned token counts | yes |
| `first_edit_olmo_post.json` | first-edit estimates, group-bootstrap intervals, exclusion counts | yes |
| `curves_olmo_post.json`, `.png` | per measure: `per_event`, `pooled`, `mean_curve`, `events`; figure of mean trajectories on still-verbatim segments with example families | yes |
| `perturb.jsonl` | per (event, perturbation): `continuation, reproduced, span_frac, div_char, div_token, n_prefix, n_span_tokens` | yes |
| `steer/prompts.jsonl`, `gens_<arm>.jsonl` | the 24 prompts; 48 generations per arm in Phase 1's gens schema | yes |
| `steer/signals.jsonl`, `conditions.json` | teacher-forced means per generation; each arm's edit and its `direct` term | yes |
| `steer/match.yaml` | Phase 1 config (inherits `phase1/config.yaml`) whose arms are the steering conditions | yes |
| `steer/spans.jsonl` | Phase 1 matcher output for the 288 matched generations | yes |
| `steer/proxy.jsonl`, `summary.json` | corpus-free proxies per generation; per-arm summary with matched rates | yes |
| `steer/cache/` | the matcher's SQLite cache of corpus answers | no |

## Method

### 4a. Interpolation

**Unit: a phrase of at most three words.** Spans are 80–150 characters (13–25 words), so
sentences cannot be the unit, and token-level mixtures are mostly not text. Phrases give 4–6
units for a typical span.

**Paraphrases.** `openai/gpt-4.1-mini` and `google/gemini-2.5-flash-lite` through OpenRouter,
temperature 0, are asked (`interp.PROMPT`) to cut the span into consecutive segments of 1–3 words
and rewrite each so that any mixture of original and rewritten segments stays grammatical. They
reply with `[original, rewrite]` pairs; the 25 human paraphrases use the same format (below).
`interp.segments` applies these rules:

- a reply is used only if its originals are the span's words, all of them and in order: exactly,
  or with the same letters and digits (punctuation the paraphraser dropped stays in the text);
- a reply of pairs that still does not match is dropped, not aligned: alignment gave mixtures
  that mostly read as broken text ([`docs/phase4-paraphrase-quality.md`](../docs/phase4-paraphrase-quality.md));
- a rewrite differing from its original only in punctuation or spacing is not a unit; a rewrite
  containing `[[` or `]]` is unusable; a paraphrase longer or shorter than the span by more than
  a factor 1.5, or changing nothing, is unusable;
- only a paraphrase given as plain text is cut by a word alignment (difflib), in chunks of at
  most three words. No current input uses this path.

**Families.** With K units, member k = 0..K rewrites the first k units of a random order (2
orders per paraphrase), α = k / K; the sets are nested. k = 0 is the original completion byte for
byte. The text before the span is identical in every member, so its activations are too; the
text after the span is kept. Each member is teacher-forced once under the original prompt
(`phase2.acts.project`), recording `logprob`, `entropy` and projections at every Phase 2 layer on
`axis` (p), `mem_logreg`, `mem_mean_diff` (m), `source_all`, `source_<type>` and `human_writer`,
over two regions: `span` (all tokens of the span region) and `kept` (the tokens still verbatim
at this α), plus `kept_segs` (each verbatim segment on its own).

**First-edit comparison (primary 4a measure).** For each event, take the first substitution of
order 0 from the first paraphraser and apply it to the span; in the event's Phase 1 matched
negative, apply one substitution at the closest relative character position (the negative is
paraphrased by the same model). A phrase that ends its passage has nothing after it to score and
is passed over (the next phrase of the order, or the closest phrase that has a suffix). Score
original and edited passage under their own prompt and average the original-minus-edited token
scores over the unchanged in-span suffix, aligned by token id and character offset relative to
the edit. The score is Phase 2's selected `m` (`mem_probe.pt`: the logistic probe's logit at its
best layer, 45), with log-probability alongside. Reported: mean drop on reproduced spans, on
negatives, their paired difference, 95% intervals resampling prompt/source groups, and
exclusion counts.

**Descriptive curves** (`curves`). Per measure in `curves.measures`, at the axis' primary layer
(38). `span.*` is the stored region mean; `kept.*` is the change of each still-verbatim segment
from its own value at α = 0, averaged over those segments (a mean over a shrinking token set
would drift even when no token changes). Per family (K ≥ 4), a line is compared with a one-step
function by dBIC = BIC(linear) − BIC(step); an event's dBIC is the mean over its families. The
reference is the same fit with values shuffled within each family (on pure noise dBIC is about
+1, not 0). Pooled: line against sigmoid on all families' changes from α = 0, with bootstrap
intervals over events. In simulation with 5–13 levels a step of 10 noise SDs lands above the
null in ≥ 97% of families, one of 3 SDs in 65–95%; a sigmoid rising over a third of the α range
falls on the linear side.

### 4b. Prefix perturbation

The context is cut just before the first model token of the span (located by character offsets),
perturbed, and continued greedily for the span's length plus 8 tokens. `reproduced` means the
whole span came out again (string comparison, no corpus query); `div_token` is the first span
token not reproduced. Replacement tokens are drawn from the same completion.

| Perturbation | Change |
|---|---|
| `none` | nothing. The control: the original was sampled at temperature 0.7. Every other row is read among the events `none` reproduces |
| `near_1`, `near_4` | the 1 or 4 completion tokens just before onset replaced |
| `far_1`, `far_4` | as many tokens replaced, at least 16 tokens before onset |
| `truncate_8`, `truncate_32` | only the last 8 or 32 completion tokens, no prompt, no chat template |
| `prompt_swap` | the next event's prompt, same completion prefix |

### 4c. Steering

The 24 prompts with the most events, 2 samples each, 300 tokens, temperature 0.7, under 8
conditions: 384 generations, each condition written as a Phase 1 "arm".

| Arm | Edit |
|---|---|
| `steer_none` | none (in-process baseline; Phase 1's generations came from vLLM) |
| `steer_axis_m0.50`, `_p0.50`, `_m0.25`, `_p0.25` | ± β × mean residual norm × Assistant axis at layer 38; positive = more Assistant |
| `steer_cap_q25` | activation capping (Lu et al., 2026): projection on the axis floored at the 25% quantile of default responses' projections, layer 38 |
| `steer_mem_p0.50`, `_m0.50` | converse: ± 0.5 × norm × the I3 mean-difference direction at the probe's best layer (45) |

Three outputs:

1. **Signals** (`signals.jsonl`): each generation teacher-forced again with the same edit;
   means of log-probability, entropy and every projection. An added vector shows up in later
   projections by geometry alone; `conditions.json` stores that `direct` term and
   `steer_summary` reports projections with it removed. This is the converse measurement.
2. **Proxy** (`steer_summary`, no corpus): `event_hit` (a span the unsteered model produced for
   this prompt appears verbatim), `event_frac`, `sibling_lcs`. It only sees text Phase 1
   already saw; compare arms with `steer_none`, not as a rate.
3. **Measured reproduction**: Phase 1's matcher on `steer/match.yaml`, then `steer_summary`
   applies Phase 1's length and frequency filters to `spans.jsonl`: overlap rate (share of
   characters in matches), events per generation, mean event length. 288 generations were
   matched, in the order `steer_none`, ±0.5, ±0.25, capping; the `steer_mem_*` arms were not.

## Human paraphrases

`annotations/human_paraphrases.jsonl` holds 25 hand-written paraphrases, one per event (24 of
the 25 spans hand-labelled specific, 1 generic). Each row is `{event_id, text, generic}`:

- `text` is a JSON list, as a string, of `[original segment, rewritten segment]` pairs in order,
  the same format the LLM paraphrasers reply in:
  `"[[\"is a region\", \"occupies a portion\"], ...]"`.
- Segments are 1–3 words. The originals, read one after another, must be the span word for word;
  a segment left as it is is repeated unchanged.
- The rewrite says the same thing with as few of the original's phrases as possible, fits the
  text before and after the span (spans often start or end mid-sentence), keeps every mixture
  grammatical, and is between 2/3 and 1.5 times the span's length.
- It is the writer's own wording, not an LLM's: that is what controls for paraphrase style.
- `generic` is the hand label for generic phrasing (`y`/`n`, empty if none).
- A second paraphrase of the same event needs `"source": "human:2"`; two rows with the same
  event and source stop `interp` with an error. Rows load as source `human`.

`paraphrase` writes `data/phase4/human_todo.jsonl` (span, context, empty `text`) as a sheet;
it is overwritten on every run, so keep finished rows in the annotations file.

## Decisions

Values in `phase4/config.yaml`, chosen where the experiment plan left them open.

| Item | Decision |
|---|---|
| Unit of interpolation | phrase of ≤ 3 words, segmented by the paraphraser and matched to the span exactly or up to punctuation |
| α levels | every k = 0..K; 2 random nested orders per paraphrase |
| Paraphrasers | `openai/gpt-4.1-mini`, `google/gemini-2.5-flash-lite`, temperature 0; 25 human |
| Primary 4a measure | paired first-edit drop in `m` on positives vs. matched negatives; α-curve fits are descriptive |
| Curve fits | line vs. step per family (K ≥ 4), shuffled-within-family null; pooled line vs. sigmoid |
| Prefix perturbations | the seven of 4b plus the `none` control; greedy; string comparison with the span |
| Steering magnitudes | β = ±0.25, ±0.5 × mean residual norm at layer 38 (Phase 2's sweep went to ±1) |
| Capping | one layer (38), floor at the 25% quantile of default-response projections |
| Converse direction | I3 mean-difference direction at the probe's best layer |
| Steering size | 24 prompts × 2 samples × 8 arms = 384; 288 matched (matching runs at ~17 generations per hour) |
| 4d | omitted |

## Results

Headline numbers.

**4a, first edit** (`first_edit_olmo_post.json`): of 355 events, 182 form usable pairs with
their negatives (103 groups). One phrase edit lowers the memorization probe (logit, layer 45) on
the downstream verbatim tokens by 0.55 [0.45, 0.66] on reproduced spans and by 0.12
[0.05, 0.19] on matched negatives: paired difference +0.43 [+0.30, +0.56]. Log-probability
drops by 0.23 and 0.20, paired +0.04 [−0.03, +0.11]. Exclusions: 91 unusable negative
paraphrase, 54 unusable positive paraphrase, 20 and 8 empty suffixes.

**4a, curves** (`curves_olmo_post.json`): 234 events (734 families) for `span.*`, 202 (624)
for `kept.*`. Per event, a step fits no better than a line relative to the shuffled reference
(mean dBIC minus null): `kept.logprob` −1.3 [−2.0, −0.6], `kept.axis` −2.1 [−3.0, −1.3],
`span.mem_logreg` (layer 38) −2.6 [−3.5, −1.9]. The measures change gradually with α.

**4b** (`perturb.jsonl`): greedy decoding from the untouched prefix reproduces 126 of 355 spans.
Among those 126: `near_1` 3/126, `near_4` 0/125, `far_1` 85/92, `far_4` 69/88, `prompt_swap`
59/126, `truncate_8` 6/122, `truncate_32` 10/78.

**4c** (`steer/summary.json`, 48 generations per arm):

| Arm | Overlap rate | Events / generation |
|---|---|---|
| `steer_none` | 15.0% | 2.58 |
| `steer_axis_p0.25` | 13.7% | 2.40 |
| `steer_axis_p0.50` | 10.1% | 1.96 |
| `steer_axis_m0.25` | 6.6% | 1.00 |
| `steer_axis_m0.50` | 0.4% | 0.06 |
| `steer_cap_q25` | 14.2% | 2.44 |

The converse arms move the mean axis projection (direct term removed) from 1.55 to 1.43 (+0.5)
and 1.09 (−0.5). The paper's intervals for these rates resample prompts, paired across arms;
`steer_summary` does not compute them.

Paraphrase quality: [`docs/phase4-paraphrase-quality.md`](../docs/phase4-paraphrase-quality.md).

## Limitations

- **Resolution.** With 4–6 units per span the grid cannot tell a jump from a rise over one or
  two units. Short spans give too few levels or no suffix after the first edit; both sample
  sizes are reported. Families whose every segment is rewritten end at α = (K − 1)/K for
  `kept.*`, so the last points of `mean_curve` average over fewer events.
- **Mixtures are not natural text.** Even with the segmentation rules about 3 in 10 half-swapped
  members read as broken, human ones included. A drop at small α may be oddness rather than loss
  of recall; the first-edit comparison with negatives measures how much of this appears without
  reproduction.
- **Paraphrase style.** LLM paraphrase may itself move `p` (plan threat T3). Only 25 families are
  human; `curves` pools all sources (filter `interp.jsonl` by `source` to compare).
- **Probe layer.** The refit `mem_probe.pt` has its best layer at 45. The first-edit estimate and
  the probe panel of `curves_olmo_post.png` use 45; the `span.mem_logreg` fit uses the axis'
  layer 38. Give the layer with every probe number.
- **Steering control.** There is no random-direction steering arm. Steering away at β = −0.5 also
  degrades the text (mean log-probability −0.44 → −0.89, entropy roughly doubles), so the drop in
  reproduction cannot yet be separated from generic perturbation.
- **Steering scope.** `steer` and `cap` act on prompt positions too (a property of the Phase 2
  hooks). Capping acts on one layer with a threshold from response means, so it binds on more
  tokens than 25%; Lu et al. cap several layers with per-token thresholds. The prompts were
  chosen for having the most events, so the unsteered rate is about twice Phase 1's.
- **Re-tokenization.** Steered outputs are stored as text; token counts and signals come from
  re-tokenizing it, and `finish_reason` is inferred from the count.
- **4b.** Only entering a span is tested, not leaving it. `truncate_*` feeds completion tokens
  without BOS or template; `prompt_swap` uses whichever event comes next in the table.

## Code

| Module | Contents |
|---|---|
| `run.py` | CLI; its docstring lists every stage and output |
| `common.py` | `select_events`, `load_instruments` (Phase 2 directions as unit vectors), per-region means of a teacher-forced pass |
| `interp.py` | 4a: paraphraser prompt and cache, `segments`, families, teacher forcing → `interp.jsonl`, `human_todo.jsonl` |
| `first_edit.py` | 4a: matched-negative windows, edit choice, aligned suffix scoring, paired bootstrap summary |
| `curves.py` | 4a: line / step / sigmoid fits, shuffled null, bootstrap, trajectory figure |
| `perturb.py` | 4b: perturbations and greedy continuation |
| `steering.py` | 4c: conditions, steered generation and signals, `match.yaml`, proxies and matched rates |
