# Phase 4 (Interventions, RQ4): instructions

How to carry out §5.4 of `experiment-plan-regurgitation-persona.md` by the deadline
(all phases due end of Wednesday 2026-12-02). The code in this directory passes its
tests with a tiny random model and mocked paraphrasers (`tests/test_phase4.py`);
**nothing has been run on the 32B model**, and every time below is an estimate.

Phase 4 changes something and watches what the Phase 2 instruments do:

| | Intervention | What it tests | Needs | Corpus queries |
|---|---|---|---|---|
| 4a | Interpolation: the span is rewritten phrase by phrase, from verbatim (α = 0) to a paraphrase (α = 1) | RQ4: do `m`, `p` and the source projection move gradually with α, or jump? | events, `axis.pt`; GPU | none |
| 4b | Prefix perturbation: the context before the span's onset is changed and the model continues greedily | does the model still enter the span, and where does it leave the original text? | events; GPU | none |
| 4c | Steering along the Assistant axis, activation capping, and steering along the memorization direction | does moving the persona change reproduction, and does pushing "memorized" move `p_t`? | events, `axis.pt`, `mem_probe.pt`; GPU | **all of them**: see section 4 |
| 4d | Ablation of I3 components | | | not done: optional in the spec, and Phase 2 dropped the localized components it would need |

`\/\/\/ PHASE 4 PREPARATION \/\/\/`

## 0. Preparation: what to do before the GPU work starts

For whoever is preparing Phase 4. None of this needs a GPU, the Assistant axis, or
frozen Phase 1 tables, so all of it can be done now. Sections 1–7 below describe the
procedure these tasks feed into.

**Setup.** Pull the repository and install it (`uv venv && uv pip install -e '.[analysis,dev]'`).
The code reads Phase 1's tables from `data/trackb/`, which is not in git, so copies of
the two files preparation needs are tracked in this folder. Put them in place:

```bash
mkdir -p data/trackb
cp phase4/gens_olmo_post.jsonl data/trackb/
cp phase4/events_20261130-1639.jsonl data/trackb/events.jsonl
```

- `gens_olmo_post.jsonl` is final (all 990 generations).
- `events_20261130-1639.jsonl` is a snapshot: 109 events from the generations matched by
  16:39 on 2026-11-30. The table grows as matching continues and is frozen
  Tuesday 10:30; a newer snapshot will be added here as `events_<timestamp>.jsonl`.
  New events are added at the end and existing ones keep their `event_id` and order,
  so copy the newest snapshot over `data/trackb/events.jsonl` and rerun `paraphrase`:
  only the new events are sent to the paraphrasers.

P4-2 needs `OPENROUTER_API_KEY` in the environment and costs a few cents.

**Rule for everyone:** never send requests to `api.infini-gram.io`. The allowance is per
IP and Phase 1's matching uses all of it. Nothing below does.

### P4-1. Write human paraphrases (the one thing code cannot do)

The spec asks for human-written paraphrases alongside LLM ones, because LLM paraphrase
has its own style, which may move the Assistant projection by itself (threat T3).

1. Run `python -m phase4.run paraphrase`. Besides calling the LLM paraphrasers (P4-2),
   it writes `data/phase4/human_todo.jsonl`: one row per event with the span, its
   surrounding context and an empty `text`.
2. For each row you take on, fill in `text` with a rewrite of the span that:
   - says the same thing in different words, with as few of the original's phrases as possible;
   - can be dropped in the span's place, so it must fit the text before and after it
     (the span often starts or ends mid-sentence);
   - is between two thirds and one and a half times the span's length (others are discarded);
   - is your own wording: do not use an LLM, that is the point.
3. Save the rows you filled in, with their `event_id` and `text`, as
   `phase4/human_paraphrases.jsonl`. Leave out rows you did not do. For a second
   paraphrase of the same event add `"source": "human:2"`, or it is silently skipped.

Aim for 20–30 events. Prefer spans of 13 words or more: shorter ones give too few
levels to be used (section 2). `human_todo.jsonl` is rewritten on every `paraphrase`
run, so keep your work in the other file. Events that appear later keep their
`event_id`, so nothing you write is lost when the table grows.

### P4-2. Run the LLM paraphrasers and read what they produce

**Done Mon 30 Nov** on the 20:23 snapshot (114 events): the report is `P4-2_RESULTS.md`, and it
asks for a change to `interp.segments` before `interp` is first run. Rerun steps 1 and 4 after the
freeze (`python scripts/p42_paraphrase_quality.py numbers` prints the counts).

1. `python -m phase4.run paraphrase` (CPU, about a minute). It prints how many replies
   are usable; replies are cached in `data/phase4/paraphrases.jsonl`, so rerunning after
   a Phase 1 refresh only asks about new events.
2. Read 20 replies. For each, check that the rewrite really avoids the original wording
   and that it still means the same. Note how many are near-copies.
3. Build some mixtures by hand: take a reply's segments and swap in half of them. If
   most mixtures read as broken text ("ranks among the the most important"), say so
   now: a drop in log-probability at small α would then measure oddness, not loss of
   recall, and the unit or the prompt (`interp.PROMPT` in `interp.py`) needs changing
   before the GPU run, not after. Changing either later means deleting `interp.jsonl`.
4. Report: usable replies out of total, and the share of events with at least 4 units
   (the minimum for the discontinuity test). If fewer than about 30 events qualify,
   4a will be reported descriptively, with no verdict (section 7).

### P4-3. Settle the discontinuity criterion

Section 2 has a decision rule (per-family linear-versus-step fit against a shuffled
null, bootstrap over events). It was chosen by the code's authors and checked only on
simulated curves. Read it, and section 7's caveats, and decide:

- whether the group accepts it as the criterion, and writes it into the spec (§5.4,
  "Decision criterion `TBD`") **before** anyone sees real curves;
- how a result will be worded. With five to seven levels per family the test cannot
  tell a jump from a rise over one or two units, so `step` means "not linear,
  step-like at this resolution", not "discrete";
- which measure is the primary one. The suggestion is `kept.logprob` and `kept.axis`
  (tokens still verbatim at this α), since the whole-span means fall with α for the
  trivial reason that rewritten tokens are less predictable.

### P4-4. Choose what to match for steering (4c)

Steered generations have to be checked against the corpus, and that is rationed: about
17 generations per hour as measured, shared with nothing else from Tuesday ~14:30.
The default run is 480 generations (section 4), which is more than the time left.

Decide, and write into `phase4/config.yaml` under `steer:` before `steer` is first run
(it fixes its prompts on the first run):

- `n_prompts` and `k`. For example 20 prompts × 2 samples × 3 conditions = 120
  generations, about 7 hours of matching.
- which conditions matter. `steer_none` and the two ±0.5 axis arms are the main
  contrast and are matched first; the capping and memorization-direction arms can be
  generated and left unmatched (they still get the corpus-free proxy and the signals).
- check the magnitudes against Phase 2's steering validation
  (`data/phase2/axis.pt["steering"]`) once it exists: if ±0.5 gave incoherent text
  there, lower `steer.axis_betas`.

### What to hand back

- `phase4/human_paraphrases.jsonl`
- a short note on paraphrase quality from P4-2 (numbers, and whether the prompt or
  unit should change)
- the agreed criterion and wording from P4-3, written into the spec
- the `steer:` values from P4-4, committed

### Not part of preparation

`interp`, `perturb`, `steer` (GPU, need `axis.pt` from Phase 2) and `curves`,
`steer_summary`. Whoever has the pod runs those once the axis is frozen.

`/\/\/\ PHASE 4 PREPARATION /\/\/\`

## 1. Inputs and when they arrive

| Input | From | When (`phase1/README.md` §0.3, `phase2/README.md` §2) |
|---|---|---|
| `data/trackb/events.jsonl`, `gens_olmo_post.jsonl` (and `gens_olmo_base.jsonl`) | Phase 1 | first ~50 events Monday morning; frozen Tuesday 10:30 (interim snapshot in `phase1/snapshot/` at 08:00) |
| `data/phase2/axis.pt` | Phase 2 I1 | frozen Monday evening. Required by `interp`, `curves`, `steer`, `steer_summary` |
| `data/phase2/mem_probe.pt`, `source_vectors.pt` | Phase 2 I3, I2 | first version Monday, final Tuesday ~14:00. Optional: their projections and the `steer_mem_*` arms appear when the files exist |
| the corpus allowance (~480 generations per day) | Phase 1 | Tuesday ~14:30, after Phase 1's own matching and `memtest` |
| human paraphrases | us | whenever someone writes them (section 2) |

Phase 1 tables are only read. Events are used after two filters (`common.select_events`):
the arm (`olmo_post` unless `--arm olmo_base`), and overlap: Phase 1 reports overlapping
maximal matches as separate events, and of events that overlap in one generation only
the longest is kept, so that events are distinct units for the bootstrap.

`interp.jsonl` and `perturb.jsonl` grow as events arrive: rerun the same commands after
each Phase 1 refresh. Rows are keyed by event, so nothing is recomputed. If you change
`interp.unit_words`, the paraphrasers, or the Phase 2 files, delete `interp.jsonl`
first: old rows would otherwise be kept under the same ids.

## 2. 4a, interpolation

**Unit: a phrase of at most three words.** Spans are 80–150 characters (13–25 words), a
single sentence or less, so sentences cannot be the unit. Single tokens would give more
levels, but a paraphrase is not a token-for-token substitution, and mixtures at token
level are mostly not text. Phrases give 4–6 units for a typical span, and mixtures that
still read as sentences.

**Where the phrases come from.** Each paraphraser is asked to cut the span into
consecutive segments of 1–3 words and to rewrite each so that any mixture of original
and rewritten segments stays grammatical (`interp.PROMPT`). The reply is used only if
its originals are the span's words, all of them and in order. Otherwise, and for
paraphrases given as plain text (human ones), the segments come from a word-level
alignment (difflib) of span and paraphrase, each edit cut into chunks of at most three
words; those mixtures are rougher. In a check on the smoke events, both default models
returned exact segmentations for most spans (13 of 16 replies), with 4–6 units for
spans of 13 words or more and 1–4 for shorter ones and for lists of technical terms.

**The family.** With K units that differ, member k = 0..K rewrites the first k units
of a random order (`orders: 2` orders per paraphrase), α = k / K. The sets are nested.
k = 0 is the original completion, byte for byte; k = K has the whole paraphrase in the
span's place. The text before the span is identical in every member, so activations
there are too, and differences inside the span are attributable to the span; the text
after the span is kept.

**What is recorded** (`interp.jsonl`, one row per member, one teacher-forced pass under
the original prompt with `phase2.acts.project`). Two regions:

- `span`: means over all tokens of the span region;
- `kept`: means over the tokens of the region that are still verbatim at this α.
  This is the informative one. The span mean of log-probability falls with α simply
  because rewritten tokens are less predictable; whether the *remaining verbatim*
  tokens lose their signal at the first edit or only gradually is the question.

For each: `logprob`, `entropy`, and `proj[<direction>]` per Phase 2 layer for `axis`
(p), `mem_logreg`, `mem_mean_diff` (m), `source_all`, `source_<type>`, `human_writer`.
"Author decoding" is represented by the projections on the I2 vectors; a decoder
trained in Phase 3 is not wired in.

**Paraphrasers.** `openai/gpt-4.1-mini` and `google/gemini-2.5-flash-lite` through
OpenRouter, temperature 0, every reply cached in `paraphrases.jsonl` (200 calls for
100 events, a few cents). A reply whose rewrite is longer or shorter than the span by
more than a factor 1.5, or changes nothing, is not used; the stage prints how many are
usable. **Human paraphrases:** `paraphrase` writes `human_todo.jsonl` (event, the span
and its context, empty `text`). Fill in `text` with a paraphrase that can stand in the
span's place and save the rows as `phase4/human_paraphrases.jsonl`. They become
source `human`.

**Discontinuity test** (`curves`, CPU; `curves_<arm>.json`). For each measure in
`curves.measures`, at the axis' primary layer:

- *Per family:* a straight line (2 parameters) against a step (3, with the change
  point searched over the gaps between levels), compared by
  dBIC = BIC(linear) − BIC(step). An event's dBIC is the mean over its families.
  Families need at least 5 levels (K ≥ 4).
- *Null:* BIC does not charge enough for a searched change point, so on pure noise
  dBIC is about +1, not 0. The reference is therefore the same fit with the values
  shuffled within each family.
- *Decision rule (ours; the spec leaves it open):* `step` if the 95% bootstrap interval
  (over events) of the mean per-event dBIC − null lies above 0, `linear` if below,
  otherwise `undecided`. Also reported: the share of events above the null and the
  median change point.
- *Pooled:* a line against a sigmoid (location and width searched) on all families'
  changes from α = 0, with bootstrap intervals for dBIC, location and width, and the
  mean curve on a grid for the figure. If events jump at different α the pooled curve
  is smooth whatever happens per event, so this describes the average and does not
  test discreteness.

In simulation with 5–13 levels, a single family with a step of 10 noise standard
deviations lands above the null almost always (≥ 97%), one of 3 standard deviations in
65–95% of cases depending on K; a line of 10 standard deviations almost never does. A
sigmoid that takes about a third of the α range to rise falls on the linear side: with
K ≈ 5 the test cannot tell a jump from a rise over one or two units.

## 3. 4b, prefix perturbation

For each event the context is cut just before the first model token of the span (found
through character offsets, never Phase 1's Llama token indices), perturbed, and
continued greedily for the span's length plus 8 tokens (`perturb.jsonl`).

| Perturbation | Change |
|---|---|
| `none` | nothing. The control: the original was sampled at temperature 0.7, so greedy decoding may not reproduce the span even from the untouched prefix. Read every other row against this one |
| `near_1`, `near_4` | the 1 or 4 completion tokens just before the onset are replaced |
| `far_1`, `far_4` | as many tokens replaced, at least 16 tokens before the onset |
| `truncate_8`, `truncate_32` | only the last 8 or 32 completion tokens, with no prompt and no chat template |
| `prompt_swap` | another event's prompt, the same completion prefix |

Replacement tokens are drawn from the same completion. Recorded: `reproduced` (the
whole span came out again, by string comparison with the known span: no corpus
query), `span_frac`, `div_char` and `div_token` (the first original token, counted
from the onset, that the continuation does not reproduce). The stage prints
reproduction per perturbation, overall and among events that `none` reproduces.

Only entering is tested. Perturbing inside a span to see whether generation leaves it
is not implemented.

## 4. 4c, steering

Conditions, each written as one Phase 1 "arm" (`steer/gens_<arm>.jsonl`, Phase 1's
exact gens schema):

| Arm | Edit |
|---|---|
| `steer_none` | none: the in-process baseline (Phase 1's own generations came from vLLM) |
| `steer_axis_m0.50`, `_p0.50`, `_m0.25`, `_p0.25` | ± β × (mean residual norm) × Assistant axis at the axis' primary layer; positive = more Assistant |
| `steer_cap_q25` | activation capping (Lu et al.): the projection on the axis is floored at the 25% quantile of the default responses' projections, at the primary layer |
| `steer_mem_p0.50`, `_m0.50` | the converse: ± β × norm × the I3 mean-difference direction at the probe's best layer |

Prompts are the 30 with the most events, 2 samples each, 300 tokens, temperature 0.7:
**30 × 2 × 8 = 480 generations.** Check `axis.pt["steering"]` first: if Phase 2 found
β = ±0.5 incoherent, lower `steer.axis_betas`.

**Run `steer` once, after Phase 1 and Phase 2 have frozen.** The first run chooses the
prompts and writes them to `steer/prompts.jsonl`; later runs reuse that file whatever
`events.jsonl` has become, so a rerun only finishes what is missing. `conditions.json`
is rewritten from the current `axis.pt` and `mem_probe.pt` on every run, and finished
generations are not redone: if either file changed since the first run, or you change
`steer.n_prompts`, delete `data/phase4/steer/` and start again.

Three kinds of output:

1. **Signals** (`steer/signals.jsonl`, free). Each generation is teacher-forced once
   more with the same edit applied; means of log-probability, entropy and every
   projection are stored. This is the converse measurement, `p_t` under `steer_mem_*`.
   An added vector shows up in every later projection by plain geometry;
   `conditions.json` stores that `direct` term and `steer_summary` reports projections
   with it removed.
2. **Proxy for reproduction** (`steer_summary`, free, CPU): `event_hit` (an event span
   that the unsteered model produced for this prompt appears verbatim),
   `event_frac`, and `sibling_lcs` (longest substring shared with an unsteered Phase 1
   sample of the prompt). It only sees reproduction of text Phase 1 already saw, and
   two samples also share non-memorized phrasing, so compare arms with `steer_none`
   and do not read it as a rate.
3. **Measured reproduction** (the spec's NAR rate and span length). Only the Phase 1
   matcher gives this. `steer` writes `steer/match.yaml`, a Phase 1 config that
   inherits `phase1/trackb.yaml` and has the conditions as its arms, in the order above.

**Matching cost.** About 3 minutes per 300-token generation: **480 generations ≈ 24
hours, a full day of the allowance**, which is more than there is between Tuesday
~14:30 and the deadline (P4-4 cut the run to 384 generated, 288 matched, ~17 hours). `match.order` puts `steer_none` and the ±0.5 axis arms first
(180 generations, 9 hours), so a run stopped early still gives the main contrast; the
`steer_mem_*` arms come last and need not be matched at all. To spend less, lower
`steer.n_prompts` or `k` before generating.

```bash
# on the machine that owns the corpus allowance, after Phase 1's own jobs have finished
# (one corpus process at a time, never two):
python -m phase1.run match --config data/phase4/steer/match.yaml      # resumable; --limit N for a part
python -m phase4.run steer_summary                                    # adds overlap rate, events per generation, span length
```

`match` is enough: `steer_summary` applies Phase 1's own length and frequency filters
to `spans.jsonl`. The `events` stage would add source documents at about 3 more
queries per event.

## 5. Commands

```bash
P="python -m phase4.run"                 # --config phase4/config.yaml by default
# CPU; needs OPENROUTER_API_KEY. Rerun after each Phase 1 refresh.
$P paraphrase
# GPU (M_post loaded once for all three); rerun after a stop or a refresh
$P interp perturb steer
# CPU
$P curves steer_summary
# optional: M_base's own events, under M_base
$P paraphrase interp perturb curves --arm olmo_base
```

With `--arm olmo_base`, log-probability and entropy are M_base's own, but the
projections are M_base activations on directions fitted on M_post: read them only as
a comparison with the `olmo_post` curves.

Every stage skips what is on disk. Outputs, under `data/phase4/`:

| File | Rows |
|---|---|
| `paraphrases.jsonl`, `human_todo.jsonl` | paraphraser replies; the sheet for human paraphrasers |
| `interp.jsonl` | family member: `event_id, source, order, k, K, alpha, region` (the span region's text), `span`, `kept` |
| `curves_<arm>.json` | per measure: `verdict`, `per_event`, `pooled`, `mean_curve`, `events` |
| `perturb.jsonl` | (event, perturbation): `continuation, reproduced, span_frac, div_char, div_token, n_prefix, n_span_tokens` |
| `steer/` | `prompts.jsonl`, `gens_<arm>.jsonl`, `signals.jsonl`, `conditions.json`, `match.yaml`; after `steer_summary`: `proxy.jsonl`, `summary.json`; after matching: `spans.jsonl`, `cache/` |

GPU work, for 100 events, all unmeasured: `interp` about 2,000 forward passes of up to
~400 tokens; `perturb` 100 batches of up to 8 greedy continuations of ~35 tokens;
`steer` 480 generations of 300 tokens in batches of 16 plus 480 forward passes.
Together this should fit well inside an hour on the H200.

## 6. Decisions taken for the spec's TBDs

All in `config.yaml`; write them back into the spec once they have survived a real run.

| TBD | Decision |
|---|---|
| Unit of interpolation | phrase of ≤ 3 words, segmented by the paraphraser; difflib alignment as fallback and for human text |
| α levels | every k = 0..K; 2 random nested orders per paraphrase |
| LLM paraphrasers | `openai/gpt-4.1-mini`, `google/gemini-2.5-flash-lite`, temperature 0 |
| Discontinuity criterion | per-family dBIC (linear − step) against a within-family permutation null, bootstrap over events; pooled sigmoid as description |
| Change-point detection | the step's best change point per family (median per event); location and width of the pooled sigmoid |
| Prefix perturbations | the five types of section 3; greedy continuation; string comparison with the span |
| Steering magnitudes | β = ±0.25, ±0.5 of the mean residual norm (Phase 2 sweeps up to ±1) |
| Capping | one layer (primary), floor at the 25% quantile of default-response projections |
| I3 direction for the converse | mean-difference direction at the probe's best layer |
| NAR under steering | 480 generations, matched by Phase 1 in priority order; corpus-free proxy alongside |
| 4d | left out |

## 7. Not settled yet

- **Whether there will be enough events.** Phase 1 expects 60–120. 4a needs K ≥ 4,
  which short spans and spans made of names and terms do not reach, and the verdict
  needs events, not families. If fewer than ~30 events qualify, report the mean curves
  and per-event dBIC as descriptive and do not claim a verdict. Lowering
  `curves.min_levels` to 4 makes the step fit nearly free; do not.
- **The discontinuity criterion.** The rule in section 2 is one defensible choice,
  checked only on simulated curves. It cannot separate a jump from a rise over one or
  two units, it treats families of one event as exchangeable, and it weights events
  equally whatever their K. A hierarchical model would be better and is not planned.
- **Human paraphrases.** Nobody has been assigned to write them. Without them the
  spec's threat T3 (LLM paraphrase style co-varies with `p`) is unaddressed. Human
  text also goes through the rougher alignment path, so human and LLM families differ
  in more than authorship. `curves` pools all sources; to compare them, filter
  `interp.jsonl` by `source`.
- **Mixtures are not natural text.** Even the paraphraser's own segments give odd
  sentences at intermediate α ("ranks among the the most important"). A drop in
  log-probability at small α may be oddness, not loss of recall. The `kept` region and
  a comparison with negatives rewritten the same way would help; the latter is not
  implemented.
- **Capping** in Lu et al. acts on several layers with thresholds from per-token
  projections. Here it is one layer, and the threshold comes from response means, so
  it binds on more tokens than 25%.
- **`steer` and `cap` act on prompt positions too** (a property of the Phase 2 hooks).
- **Re-tokenization.** Steered outputs are stored as text; token counts and the
  signals come from re-tokenizing it, which can differ from the sampled tokens in rare
  cases. `finish_reason` is inferred from the count.
- **4b truncation** feeds completion tokens with no BOS and no template, and
  `prompt_swap` uses whichever event comes next in the table. Neither has been looked
  at on real events.
- **Nothing has run on the real model**, so batch sizes, memory, and whether greedy
  decoding reproduces spans at all (the `none` control) are unknown.
