# Phase 3: Observational analysis (RQ2, RQ3, RQ5, RQ6)

Phase 3 implements §5.3 of the plan (`docs/experiment-plan.md`). It reads the Phase 1 tables
(`data/phase1/`) and the Phase 2 instruments (`data/phase2/`), and measures the residual stream
of OLMo 2 32B Instruct (M_post) during reproduction and on corpus passages. Almost all of it is
numpy on arrays that Phase 2 saved. One stage needs the model (`doc_signals`) and one needs an
OpenRouter key (`doc_prompts`). The predictions (`docs/predictions.csv`, plan §6) and every
analysis decision below were fixed before any Phase 3 output was seen.

| | Question | Analysis |
|---|---|---|
| RQ2 | Does the Assistant projection `p_t` inside reproduction spans differ from matched non-reproduced text? | event-locked trajectories; span-mean contrasts E − E⁻ |
| RQ3 | Is a property of the reproduced text linearly decodable from `h_t` during a span? | held-out probe on three binary splits (source type cannot be labelled: [below](#why-source-type-was-dropped)) |
| RQ5 | Among memorized passages, do emitted ones have a higher `p̄` than ones that were not emitted? | matched-pair difference of `p̄(d, c)` |
| RQ6 | Does `p̄` differ by provenance class once register and duplication are controlled? | regression of `p̄(d, c)` on corpus subset |

## Running it

Setup is in the [top-level README](../README.md). All commands use `--config phase3/config.yaml`
by default; directories come from `phase2/config.yaml`.

```bash
P="python -m phase3.run"
$P collect locked decode     # CPU. RQ2, RQ3
$P doc_prompts               # OpenRouter (OPENROUTER_API_KEY). RQ5 prompt pool; no requests if doc_prompts.jsonl is complete
$P doc_signals               # GPU, M_post (80 GB, bf16). 895 passages x (raw + 17 prompts); resumable
$P docs                      # CPU. RQ5, RQ6
python scripts/axis_controls_check.py   # CPU, post hoc register check (Results)
```

Stages that read caches recompute from scratch, so rerun them whenever the Phase 1 tables or
Phase 2 instruments change. `doc_signals` redoes a passage if the prompt pool has changed, and
`docs` refuses to mix pools. Inputs that are **not in git**:

- `data/phase2/token_signals/` (written by Phase 2 `token_signals`, about 15 MB per generation)
  and `token_signals_base/`. These are needed by `collect`.
- `data/phase3/events.npz` (written by `collect`). This is needed by `locked`, `decode` and the
  register check.
- `data/phase3/docs/` (written by `doc_signals`). This is needed by `docs`.

From a fresh clone, the RQ5 and RQ6 chain (`doc_prompts`, then `doc_signals`, then `docs`)
runs with one GPU, because `axis.pt`, `controls.pt` and `doc_prompts.jsonl` are tracked. RQ2
and RQ3 need Phase 2's token signals first, which also needs a GPU. The console output of
`collect`, `locked` and `decode` for the results below is in
`data/phase3/collect_locked_decode.log`.

## Outputs

Everything goes under `data/phase3/`. Every figure's numbers are in the CSV or JSON next to it.

| Stage | Writes |
|---|---|
| `collect` | `events.npz`: per-event windows, span means and mean activations (schema in `locked.collect`) |
| `locked` | `contrasts.csv`, `locked.json`, `fig_locked_<group>.png`, `fig_contrasts.png`, `fig_layers.png` |
| `decode` | `decode.json` |
| `doc_prompts` | `doc_prompts.jsonl`: the prompt pool, with one row per passage in a matched pair, plus the `extra` row |
| `doc_signals` | `docs/<cand_id>.npz`: mean activation of each passage as raw text, after each pool prompt, and averaged over the pool |
| `docs` | `rq5.csv`, `rq6.csv`, `fig_docs.png` |
| `scripts/axis_controls_check.py` | `contrasts_axis_controls.csv` |

## Conventions

- **t0, t1.** A span is the set of model tokens that overlap `[char_start, char_end)`. t0 is the
  first of them, and t1 is the first token after the last (`s = y[t0:t1]`). Phase 1's Llama-2
  token indices are never used.
- **Locking.** Onset-locked windows put t0 at 0. Offset-locked windows put t1 at 0, so −1 is
  the last span token. The window is ±30 tokens.
- **Which position is which.** Projections follow Phase 2: index t is the residual at the
  position whose *input* is token t. So the state that emitted the first reproduced token is
  onset index −1. `logprob` and `entropy` at t are about predicting token t, so onset index 0
  is the first reproduced token itself.
- **Missing positions.** A position is dropped for an event if it falls outside the generation,
  past the far end of the span (onset windows stop at t1 and offset windows start at t0), or
  inside another detected span with status `event`, `boilerplate` or `prompt_copy`. Each
  position averages the events that have it. `n` is in `locked.json`, and positions with fewer
  than 10 events are not reported. Matched negatives get the same treatment.
- **Groups.** `post` and `base` are the two arms. `post-base` is (E − E⁻ for M_post) −
  (E − E⁻ for M_base), on the base arm's prompt types. M_post events are also split three ways.
  A half is reported if it has at least 8 events:

  | Groups | Events |
  |---|---|
  | `post:code`, `post:prose` | `labels.jsonl` `source_type` is `code`, or any other label |
  | `post:dup_low`, `post:dup_high` | corpus `count` at or below the median of the M_post events, or above it |
  | `post:generic`, `post:specific` | hand label `y` or `n` ([Hand labels](#hand-labels)); unlabelled events are in neither |

  `post:<type>` rows for the LLM's other source types (≥ 15 events) are exploratory only.

## Analyses

**RQ2.** The contrast is paired by event: (mean of the signal over the span) − (mean over the
matched negative window), averaged over events. The signals at every Phase 2 layer are:

- `p`: the Assistant axis.
- `register`: the logistic register probe.
- `p_noreg`: the axis with its register component removed, then renormalised.
- `human_writer`: Phase 2's human-writer vector.
- `mem_probe`: the memorization probe.
- `type_true`: the event's own LLM source type, which is exploratory.

`logprob`, `entropy` and `logprob_base` (M_base scoring M_post's text) have no layer.
`mem_probe` and `type_true` are refitted in folds by `collect`, so that no event is scored by a
direction fitted on its own group. Every `p` result is reported next to two controls:

- The same contrast for Phase 2's 100 random unit directions: their 95% range (`null_lo`,
  `null_hi`) and the share at least as extreme (`null_p`). This asks whether the axis is
  special.
- The `register` contrast and `p_noreg`. If `p` moves and `p_noreg` does not, the effect is
  register (threat T2).

**RQ3.** Each split has one sample per event: the mean activation over the span. A logistic
probe with Phase 2's `C` is fitted on the other folds at every layer. The statistic is held-out
AUROC, counting only pairs within a fold. Balanced accuracy is stored but cannot be read: with
9 code events against 427 and d ≫ n, every held-out score falls on the majority side. There are
two baselines:

- **Shuffled labels**, 100 permutations at the primary layer, moved as blocks between event
  groups of the same size.
- **Matched negatives**, run through the same pipeline and labelled with their event's class.
  This measures what the prompt's topic alone gives away.

The claim "decodable during reproduction" rests on `span_minus_negative`.

**RQ5.** `doc_signals` teacher-forces each passage of `memtest.jsonl` (prefix + reference, about
100 tokens, first 4 tokens skipped) in two contexts: as raw text, and as the assistant's reply
to a user prompt (`chat`, averaged over the pool). `docs` compares emitted minus not emitted
among passages memorized under each memtest format. It does this over Phase 1's matched pairs
(same subset, duplication decade and length octave) and over all memorized passages. Chat rows
also give `prompt_min` and `prompt_max`: the same difference under one pool prompt at a time.

**RQ6.** An OLS of `p̄(d, c)` on corpus-subset dummies, with the largest class (`dclm`) as the
reference. It is fitted unadjusted and adjusted for `log10(1 + dup_count)` and the passage's
register projection, on classes with at least 10 passages. A second scheme using LLM source
type is written to `rq6.csv` but is not used, because those labels failed the hand check.

**Statistics.** Bootstrap units are event groups (`phase2.probes.event_groups`): events that
share a prompt or a source document are resampled together. RQ5 resamples pairs or documents,
and RQ6 resamples documents. Intervals are 95% percentile intervals from 2,000 resamples. A
p-value is est / (bootstrap SE), referred to a t distribution with (groups − 1) degrees of
freedom. Holm correction is applied within each output table, over the rows at the primary
layer (38) plus the layer-free signals. Other layers are a sensitivity check and are not
corrected.

### Why source type was dropped

The plan's RQ3 asks whether the source author or source type is decodable. A hand check of 50
events ([Hand labels](#hand-labels)) found that source type cannot be labelled reliably, by the
LLM or by hand. A typical event is one or two sentences of neutral expository text, about 80
characters long, and most spans occur in several corpus documents, so there is often no single
source. Code was the exception. Source type and the LLM's generic flag are therefore not used
for claims. They are replaced by variables that can be read off: code vs. prose (the one label
that held up), duplication count at the median (standing in for author), and generic vs.
specific by hand. Headline contrasts are also reported for the hand-labelled specific and
generic events. Authors are not decoded, because almost none recurs.

### RQ5's assistant-turn context

A single fixed user turn would let one wording decide the result. So the `chat` context is a
pool of prompts instead. `doc_prompts` asks `openai/gpt-6-luna` (temperature 0; the request is
`docs.prompts.request` in `config.yaml`) which everyday user message would most plausibly
produce each passage in an RQ5 matched pair. This gave 16 prompts. Every passage, paired or not,
is teacher-forced after every prompt of the pool, and `p̄(d, chat)` is the pool mean. One extra
prompt, "Write a short passage about a subject of your choice.", is stored as the row with
`"extra": true`. It was added after the pool had been read but before any `doc_signals` output
existed. It is reported as its own context, `chat_generic`, and is never averaged into `chat`.
A paired passage's own prompt is in the pool, so the matched comparison is symmetric, but the
unmatched (`all`) chat rows are not.

## Hand labels

The hand-label sheets are in `annotations/`. The code reads every `label_check_*.csv` and
`generic_labels_*.csv` in `label_dir`, using the column `YOUR_generic_phrasing (y/n)`. Values
are `y` or `n` in any case; a blank or any other value means unlabelled.

- `label_check_20261130-1639.csv` checks the LLM labels on 50 events. It holds all 24 events that
  were not labelled multi-author reference, plus 26 that were. The checker agreed with the LLM
  on source type for 35 of the 50. All 8 code labels held. Of 14 single-author prose labels, 6
  held. The checker judged 24 of the 50 to be generic phrasing; the LLM had flagged 2, neither of
  them among the 24.
- `generic_labels_20261130-2255.csv` labels 167 more events as generic or specific (56 `y`,
  111 `n`).

In all, 217 of the 484 events have a hand label, including 169 of the 436 M_post events (59
generic, 110 specific). **Rule:** `y` if the span is ordinary wording that any writer on the
topic might produce, so the match is probably coincidence; `n` if it reads as a specific text,
such as a distinctive sentence, a quotation, a definition copied word for word, or a list in a
fixed order. The corpus count helps: a span found once is unlikely to be generic.
`python scripts/generic_sheet.py` writes a new sheet of the events that have no label yet.

## Decisions

All of these are in `config.yaml`.

| Item | Value | Why |
|---|---|---|
| Window | ±30 tokens; other `event`, `boilerplate`, `prompt_copy` spans cut out | spans are ~20 tokens; a baseline should contain no reproduction |
| Headline rows | Δp (the `p` row of group `post`, layer 38) and the steering effect (Phase 4c) | plan §6; every other row is exploratory |
| Bootstrap unit | event groups (436 M_post events in 130 groups) | spans of one generation and sibling negatives are not independent |
| Multiple comparisons | Holm per table, primary layer | family-wise control without independence |
| Event splits | code / prose, duplication at the median, generic / specific | [Why source type was dropped](#why-source-type-was-dropped) |
| Minimum half size | 8 events (also per class in RQ3); 15 for an LLM type row | |
| RQ3 statistic | within-fold held-out AUROC; group-block label shuffle | accuracy is at chance by construction |
| RQ5 chat context | pool of 16 generated prompts, plus `chat_generic` | [RQ5's assistant-turn context](#rq5s-assistant-turn-context) |
| `p̄` tokens | all of prefix + reference except the first 4 | the first positions have atypical residuals |
| RQ6 sample, classes | the 895 passages Phase 1 tested; corpus subset; ≥ 10 passages | there are no corpus queries for a new sample |

## Results

All results are for M_post at layer 38, with 95% group-bootstrap intervals. Sanity checks on
these outputs (event counts, alignment, per-position counts) are recorded in
[`docs/phase3-analysis-checks.md`](../docs/phase3-analysis-checks.md).

- **Δp (headline), from `contrasts.csv`.** Δp = **+0.337 [+0.244, +0.435]**, n = 436, Holm
  p = 1.0e-08. The 100 random directions range over [−0.077, +0.076], and the axis exceeds all
  of them (`null_p` = 1/101). The predicted sign was negative (H1), and "negligible" under H2
  and H3. The other rows:
  - `p_noreg` = +0.347 [+0.254, +0.445].
  - `register` = −0.023 [−0.057, +0.011].
  - Specific events: +0.377 [+0.186, +0.581] (n = 110). Generic events: +0.074 [−0.150, +0.305]
    (n = 59).
  - By layer 19 / 26 / 32 / 38 / 45: +0.04, +0.17, +0.25, +0.34, +0.37.
  - `human_writer` = −0.441 [−0.536, −0.345].
- **Register check, post hoc (`contrasts_axis_controls.csv`).** This check was designed after
  the headline was seen. `scripts/axis_controls_check.py` removes Phase 2's mean-difference
  register direction instead of the logistic one.
  - Reproduced spans shift strongly along that direction: `register_md` = +0.722
    [+0.592, +0.854].
  - With it removed, `p_noreg_md` = +0.006 [−0.111, +0.126]. With both register directions
    removed, `p_noreg_both` = −0.013 [−0.130, +0.109].
  - Read it as a robustness check next to the headline: the rise in `p` is accounted for by the
    expository-register shift.
- **RQ3 (`decode.json`, span − negative AUROC).**
  - Duplication: +0.000 [−0.085, +0.088], so not decodable beyond topic.
  - Generic vs. specific: +0.161 [+0.068, +0.253] (40 groups).
  - Code vs. prose: not testable. Its 9 events are in 3 groups, and no fold holds both classes,
    so the AUROC is NaN.
- **RQ5 (`rq5.csv`, emitted − not emitted, `p`, matched pairs).** Descriptive only: this is
  underpowered.
  - Raw format, 7 pairs: raw context −0.226 [−0.834, +0.320]; chat −0.147 [−0.659, +0.377],
    single-prompt range [−0.270, −0.010].
  - Instruction format, 3 pairs: raw −0.384 [−2.099, +0.744]; chat −0.621 [−2.465, +0.549].
- **RQ6 (`rq6.csv`, subset scheme, adjusted, raw context).** The reference class is `dclm`
  (823 passages).
  - `pes2o`: +0.824 [+0.439, +1.224]. `markdown`: +0.339 [+0.023, +0.653]. Each has
    17 passages, n = 857.
  - The register projection's own coefficient is +1.047 [+0.848, +1.251].

## Limitations

- **Register.** Negatives are matched on prompt, length and position only. `p_noreg` removes one
  linear register direction. The mean-difference check shows that the result depends on which
  register direction is removed. That direction is a class-mean difference on Phase 2's
  expository vs. conversational data, and need not be pure register.
- **"Δp at onset" vs. span mean.** Plan §6 names Δp at onset, but `contrasts.csv` reports the
  span mean. In the trajectory, the paired difference is about zero at onset (−0.08 at −1,
  −0.09 at 0) and rises inside the span (+0.21 at +1, +0.47 at +10). Before onset the two
  curves of `fig_locked_post.png` average different event sets, so they should not be compared
  directly.
- **M_base.** Base activations are projected on an axis extracted from M_post, which assumes a
  shared residual basis. There are only 43 base events. `post-base` is uninformative
  (+0.052 [−0.286, +0.377]).
- **Small and partial splits.** `post:code` has 9 events in 3 groups. The generic and specific
  halves cover only the 169 hand-labelled M_post events. Code is confounded with tutorial
  prompts.
- **Holm family.** The family includes the split and exploratory groups, so `p_holm` for the
  headline row is conservative. p-values use a t approximation; with few groups, read the
  intervals instead.
- **RQ5** has 7 and 3 pairs. Its bootstrap intervals are too narrow by √((n − 1)/n). The `all`
  chat rows confound emission with whether a passage's own prompt is in the pool, so report the
  `matched` rows. The result depends on generated user turns, which `prompt_min` and
  `prompt_max` bound. `docs.doc_text` restores the space between prefix and reference by rule,
  and gets it wrong about once per hundred tokens.
- **RQ6** is not a stratified sample of the corpus: its passages were drawn through seed n-grams
  from the model's own output. A resample can lose a small class, which pulls its coefficient
  toward zero.
- **Caches.** The `docs/` cache is keyed on the prompt pool only. Delete `data/phase3/docs/`
  if `docs.skip_tokens` changes.
- **Figures.** Trajectory figures show the primary layer only. The other layers are in
  `locked.json` and `fig_layers.png`.

## Code

| Module | Contents |
|---|---|
| `run.py` | CLI. The stages `collect`, `locked`, `decode`, `doc_prompts`, `doc_signals`, `docs` (its docstring lists inputs and outputs) |
| `locked.py` | `collect` (token signals → per-event arrays, with the held-out refit of the probe readouts), event-locked windows, `contrasts`, `trajectories`, split membership (`subsets`), hand-label reader (`generic_labels`) |
| `decode.py` | RQ3: split definitions, cross-validated probe, within-fold AUROC, group-block shuffle, negative baseline |
| `docs.py` | RQ5 / RQ6: prompt pool (`run_doc_prompts`), passage teacher forcing and cache (`run_doc_signals`), `rq5`, `rq6` |
| `stats.py` | cluster bootstrap, Holm correction, random-direction null summary |
| `figures.py` | trajectory and forest plots |

Tests: `tests/test_phase3.py` (synthetic arrays with planted effects, a tiny random model, and
the real label sheets and Phase 1 tables).
