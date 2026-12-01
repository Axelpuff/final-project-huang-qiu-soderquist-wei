# Phase 4 (Interventions, RQ4): instructions

How to carry out §5.4 of `experiment-plan-regurgitation-persona.md` by the deadline
(all phases due end of Wednesday 2026-12-02). The code in this directory passes its
tests with a tiny random model and mocked paraphrasers (`tests/test_phase4.py`);
**nothing has been run on the 32B model**, and every time below is an estimate.

**Status, Tue 1 Dec evening.** Preparation (section 0, P4-1 to P4-4) is done and Phase 1 is
frozen (`phase1/snapshot/`: 484 events, memtest included). What remains is the real run,
split so that it does not wait on one pod:

| Track | Stages | Where | Instructions |
|---|---|---|---|
| A | `steer` (4c), once; then matching of 288 generations and `steer_summary` | one pod for the generations; matching only on the laptop that owns the corpus allowance (~17 h) | section 4 |
| B | `paraphrase`, `interp`, `perturb`, `curves` (4a, 4b) | any pod of your own; nothing from another machine is needed | **section 0b** |

Track C is Phase 3's RQ5/RQ6 (`phase3/README.md` §0b). Sections 1 to 7 are the reference
for both tracks; where a date in them has passed, the status above is what holds.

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

**Setup.** Pull the repository and install it
(`uv venv && uv pip install -e '.[local,analysis,dev]'`; `local` brings torch, which
Phase 4 imports for its CPU stages too). The code reads Phase 1's tables from
`data/trackb/`, which is not in git. The current tracked copy is `phase1/snapshot/`
(its README gives the date and the counts). Put it in place:

```bash
mkdir -p data/trackb && cp phase1/snapshot/*.json* data/trackb/
```

- **Not on the machine that runs Phase 1's matching:** there `data/trackb/` is the
  live table, and the copy would replace it with an older one.
- The table grows as matching continues and is frozen Tuesday 10:30. New events are
  added at the end and existing ones keep their `event_id` and order, so after a
  newer snapshot is committed, copy it again and rerun `paraphrase`: only the new
  events are sent to the paraphrasers.
- `phase4/gens_olmo_post.jsonl` and `phase4/events_20261130-1639.jsonl` (109 events,
  Monday 16:39) are older than the snapshot. They are kept only as the table the
  human paraphrases were written against (20 of the 25 paraphrased events are in
  it, all 25 in the snapshot); do not copy them into `data/trackb/`.

P4-2 needs `OPENROUTER_API_KEY` in the environment and costs a few cents.

**Rule for everyone:** never send requests to `api.infini-gram.io`. The allowance is per
IP and Phase 1's matching uses all of it. Nothing below does.

### P4-1. Write human paraphrases (the one thing code cannot do)

The spec asks for human-written paraphrases alongside LLM ones, because LLM paraphrase
has its own style, which may move the Assistant projection by itself (threat T3).

1. Run `python -m phase4.run paraphrase`. Besides calling the LLM paraphrasers (P4-2),
   it writes `data/phase4/human_todo.jsonl`: one row per event with the span, its
   surrounding context and an empty `text`.
2. For each row you take on, cut the span into consecutive segments of 1–3 words and
   rewrite each. `text` is the JSON list of `[original segment, rewritten segment]`
   pairs, in order, the same format the LLM paraphrasers reply in (as a string:
   `"text": "[[\"is a region\", \"occupies a portion\"], ...]"`). The originals, read
   one after another, must be the span word for word; a segment you leave as it is
   is repeated unchanged. The rewrite as a whole:
   - says the same thing in different words, with as few of the original's phrases as possible;
   - can be dropped in the span's place, so it must fit the text before and after it
     (the span often starts or ends mid-sentence), and so must every mixture of
     original and rewritten segments;
   - is between two thirds and one and a half times the span's length (others are discarded);
   - is your own wording: do not use an LLM, that is the point.

   A plain-text rewrite is still accepted, but its segments then come from a word
   alignment (difflib), which gave broken mixtures in 12 of 18 members read for P4-2:
   write pairs.
3. Save the rows you filled in, with their `event_id` and `text`, as
   `phase4/human_paraphrases.jsonl`. Leave out rows you did not do. For a second
   paraphrase of the same event add `"source": "human:2"`: two rows with the same
   event and source stop `interp` with an error.

**Done so far:** 25 events (all usable, exact segmentation, K = 4–16). Aim for 20–30 events. Prefer spans of 13 words or more: shorter ones give too few
levels to be used (section 2). `human_todo.jsonl` is rewritten on every `paraphrase`
run, so keep your work in the other file. Events that appear later keep their
`event_id`, so nothing you write is lost when the table grows.

### P4-2. Run the LLM paraphrasers and read what they produce

**Done Mon 30 Nov** on the 20:23 snapshot (114 events): the report is `P4-2_RESULTS.md`. The
change to `interp.segments` it asked for has been made (section 2: tolerant match, no alignment
fallback for a structured reply, punctuation-only rewrites are not units), so `paraphrase` now
reports fewer usable replies than the report's 203 of 228: 178 expected on that snapshot. Rerun
steps 1 and 4 after the freeze (`python scripts/p42_paraphrase_quality.py numbers` prints the
counts, by the current rules).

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
   (the minimum for the descriptive curve fits). Report coverage with the curves.

### P4-3. Complete — first-edit comparison and exploratory curves

The primary 4a summary is the drop in the Phase 2 memorization measure after one
phrase substitution, paired with the same intervention in a Phase 1 matched
negative. Section 2 defines the scoring and reporting rules. The full curves
describe how the signals evolve across edits. P4-3 completes the implementation
and analysis decision. The frozen-data 32B run is a separate execution task.

### P4-4. Choose what to match for steering (4c)

Steered generations have to be checked against the corpus, and that is rationed: about
17 generations per hour as measured, shared with nothing else from Tuesday ~14:30.
All eight conditions on 30 prompts would be 480 generations, more than the time left.

**Decided** (in `config.yaml`): `n_prompts: 24`, `k: 2`, so 48 generations per arm and
384 in all, of which 288 are matched (section 4). What had to be decided, and has to
be again if this changes before `steer` is first run (it fixes its prompts on the
first run):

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
`steer_summary`. These are the real run: `interp`, `perturb` and `curves` are track B
(section 0b, next); `steer` and `steer_summary` are track A (section 4).

`/\/\/\ PHASE 4 PREPARATION /\/\/\`

`\/\/\/ TRACK B: 4a AND 4b ON THE FROZEN TABLE (Tue 1 Dec) \/\/\/`

## 0b. Track B: interpolation and prefix perturbation

For one person with a GPU pod of their own, in parallel with the steering run (track A)
and Phase 3's RQ5/RQ6 (track C, `phase3/README.md` §0b). Everything needed is in the
repository or on Hugging Face: the Phase 1 snapshot, `data/phase2/axis.pt`,
`mem_probe.pt` and `controls.pt`, the human paraphrases, and the earlier paraphraser
replies. It does **not** need Phase 2's token signals or anyone else's pod.

Phase 1 is frozen (`phase1/snapshot/`: 484 events; 355 of M_post remain after the
overlap filter of section 1), so this is the real run. `interp` and `perturb` have never
run on the 32B model: expect the first run to fail somewhere, fix it, and list what you
changed. Sections 2 and 3 describe the two stages.

**Do not run `steer`.** Track A runs it once, on another pod. Its generations are
sampled, and a second set could not be told apart from the first when matching.

1. Start a pod with one GPU of at least 80 GB (the 32B model in bf16 is about 65 GB)
   and 100 GB of disk. The model (`allenai/OLMo-2-0325-32B-Instruct`, 61 GB) is
   downloaded from Hugging Face on first use; point `HF_HOME` at the large disk.
2. Set up:

   ```bash
   git clone git@github.com:Axelpuff/final-project-huang-qiu-soderquist-wei.git && cd final-project-huang-qiu-soderquist-wei
   uv venv && uv pip install -e '.[local,analysis,dev]'
   mkdir -p data/trackb data/phase4 && cp phase1/snapshot/*.json* data/trackb/
   cp phase4/P4-2_paraphrases.jsonl data/phase4/paraphrases.jsonl   # the 228 replies of P4-2, so they are not paid for twice
   export OPENROUTER_API_KEY=...        # in this shell only: do not write it to a file on the pod
   ```

3. Run, in this order:

   ```bash
   P=".venv/bin/python -m phase4.run"
   $P paraphrase        # CPU, OpenRouter, a few cents: the events without a reply (about 240 x 2 models)
                        # and one rewrite of each matched negative. Resumable
   $P interp perturb    # GPU; the model is loaded once for both. Resumable: run it again after a stop
   $P curves            # CPU
   ```

   Rough size, unmeasured: `interp` about 7,000 forward passes of up to ~400 tokens,
   `perturb` 355 batches of 8 short greedy continuations. Allow one to two hours.
4. What to check:
   - `paraphrase` prints how many replies are usable. P4-2 found the segmentation rules
     of `phase4/P4-2_RESULTS.md` on the first 114 events; if the usable share on the new
     events is much lower, say so before running `interp`.
   - `interp` prints `First edit: <pairs>/<events> pairs, <groups> groups` and the
     directions it used. The list must include `axis`, `mem_logreg` and `mem_mean_diff`;
     if the last two are missing, `mem_probe.pt` was not found.
   - `perturb` prints reproduction per perturbation. Look at the `none` row first: it is
     the control (greedy continuation from the untouched prefix), and every other row is
     read against it, among the events that `none` reproduces.
   - `curves` prints, per measure, the number of events and families. The fits are
     descriptive (P4-3): the headline of 4a is the first-edit comparison in
     `first_edit_olmo_post.json`, positive against matched negative.
5. Commit, with `git add -f` (`data/` is ignored): `data/phase4/paraphrases.jsonl`,
   `negative_paraphrases.jsonl`, `first_edit_olmo_post.json`, `curves_olmo_post.json`,
   `curves_olmo_post.png` and `perturb.jsonl`. `interp.jsonl` and
   `first_edit_pairs_olmo_post.jsonl` only if each is under 50 MB; otherwise leave them
   on the pod and say so.

**If `data/phase2/mem_probe.pt` changes** (a refit on the final table is pushed after you
started): pull, delete `data/phase4/interp.jsonl`, `first_edit_pairs_olmo_post.jsonl`
and `first_edit_olmo_post.json`, and run `interp` and `curves` again. `perturb` does not
use it.

**Rules.** Never send requests to `api.infini-gram.io` from the pod. Do not change
`phase4/config.yaml` after looking at an output; if something has to change, say what
and why in the commit message.

`/\/\/\ TRACK B /\/\/\`

## 1. Inputs and when they arrive

| Input | From | When (`phase1/README.md` §0.3, `phase2/README.md` §2) |
|---|---|---|
| `data/trackb/events.jsonl`, `negatives.jsonl`, `gens_olmo_post.jsonl` (and `gens_olmo_base.jsonl`) | Phase 1 | first ~50 events Monday morning; frozen Tuesday 10:43; the final copy is `phase1/snapshot/` (484 events) |
| `data/phase2/axis.pt` | Phase 2 I1 | frozen Monday evening. Required by `interp`, `curves`, `steer`, `steer_summary` |
| `data/phase2/mem_probe.pt`, `source_vectors.pt` | Phase 2 I3, I2 | first version Monday, final Tuesday ~14:00. The first-edit estimate requires the I3 selection. Their projections and the `steer_mem_*` arms appear when the files exist |
| the corpus allowance (~480 generations per day) | Phase 1 | free since Tuesday 15:12, when `memtest` finished; track A's matching has all of it |
| human paraphrases | us | 25 events in `phase4/human_paraphrases.jsonl`; more whenever someone writes them (P4-1) |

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
and rewritten segments stays grammatical (`interp.PROMPT`). Human paraphrases are
written in the same format (P4-1). `interp.segments` then applies these rules:

- The reply is used only if its originals are the span's words, all of them and in
  order: exactly (`cover`), or with the same letters and digits (`loose_cover`:
  punctuation the paraphraser left out of an original stays in the text when the
  segment is swapped).
- A reply of pairs that still does not match is dropped. It is not aligned instead:
  alignment gave mixtures that mostly read as broken text (`P4-2_RESULTS.md`).
- A rewrite that differs from its original in punctuation or spacing only is not a
  unit, and a reply whose rewrite carries the prompt's `[[` or `]]` is dropped.
- Only a paraphrase given as plain text is cut by a word-level alignment (difflib),
  each edit in chunks of at most three words. No file uses this path at present.

On the 20:23 snapshot the two default models gave 228 replies, of which
`P4-2_RESULTS.md` expects 178 to be usable under these rules (131 exact, 47 by
letters); units are 4–6 for spans of 13 words or
more and 1–4 for shorter ones and for lists of technical terms.

**The family.** With K units that differ, member k = 0..K rewrites the first k units
of a random order (`orders: 2` orders per paraphrase), α = k / K. The sets are nested.
k = 0 is the original completion, byte for byte; k = K has the whole paraphrase in the
span's place. The text before the span is identical in every member, so activations
there are too, and differences inside the span are attributable to the span; the text
after the span is kept.

**What is recorded** (`interp.jsonl`, one row per member, one teacher-forced pass under
the original prompt with `phase2.acts.project`). Two regions, the second also segment by segment:

- `span`: means over all tokens of the span region;
- `kept`: means over the tokens of the region that are still verbatim at this α.
  This is the informative one. The span mean of log-probability falls with α simply
  because rewritten tokens are less predictable; whether the *remaining verbatim*
  tokens lose their signal at the first edit or only gradually is the question.
- `kept_segs`: the same means for each verbatim segment by itself, keyed by the
  segment's index. `curves` needs them: `kept` is a mean over a set of tokens that
  shrinks with α, so it moves even if no token's value does, and such a drift looks
  like a step to the test below (in simulation on the human families, a `step`
  verdict in 15 of 20 runs with nothing changing at all).

For each: `logprob`, `entropy`, and `proj[<direction>]` per Phase 2 layer for `axis`
(p), `mem_logreg`, `mem_mean_diff` (m), `source_all`, `source_<type>`, `human_writer`.
"Author decoding" is represented by the projections on the I2 vectors; a decoder
trained in Phase 3 is not wired in.

**Paraphrasers.** `openai/gpt-4.1-mini` and `google/gemini-2.5-flash-lite` through
OpenRouter, temperature 0, every reply cached in `paraphrases.jsonl` (200 calls for
100 events, a few cents). Besides the rules above, a reply whose rewrite is longer or
shorter than the span by more than a factor 1.5, or changes nothing, is not used; the
stage prints how many are usable. **Human paraphrases:** `paraphrase` writes
`human_todo.jsonl` (event, the span and its context, empty `text`). Fill in `text`
with `[original, rewrite]` pairs as described in P4-1 and save the rows as
`phase4/human_paraphrases.jsonl`. They become source `human`.

**Paired first edit.** For each selected event, join its Phase 1 matched negative by
`event_id` and use each passage's own generation and character offsets. Both use
the first configured LLM paraphraser. Take the positive's order-0 first substitution
and choose the editable phrase in the negative with the closest fractional character
start (earlier phrase breaks a tie). A phrase that ends its passage has no text after
it to score, so on both sides it is passed over: the positive takes the next phrase
of the order-0 permutation, the negative the closest phrase that has a suffix. It is
used only when it is the passage's one editable phrase, and the pair is then an
exclusion (changed Tue 1 Dec, before the first real run: on the 96 events with a
usable reply at the time, the first substitution ended the span for about a third,
and 10 remain after the change). Score each original and edited passage under
its own prompt. Average the original-minus-edited token scores on their common
unchanged suffix within the span. Matching uses token ID and character offsets
relative to the edit end in each version, excluding boundary-crossing tokens.
One edit suffices even when a family has too few levels for curve fitting.

Use the frozen `mem_probe.pt` choice of `m_t`. If it selects the logistic probe, use
its logit difference at `best_layer` and report log-probability alongside it.
A positive drop means the edit lowered the score. Report mean drops on reproduced
spans and matched negatives, their mean paired difference, 95% intervals resampling
whole prompt/source groups, usable pair and group counts, and exclusion counts.
All three means use the same eligible pairs. Empty suffixes and unusable rewrites
are exclusions. A positive paired difference indicates greater first-edit sensitivity
on reproduced spans. Characterizing its size requires the interval.

**Descriptive curve fits** (`curves`, CPU; `curves_<arm>.json`). For each measure in
`curves.measures`, at the axis' primary layer. The value of a `span.*` measure at a
level is the stored mean. The value of a `kept.*` measure is a change
(`curves.kept_change`): over the segments still verbatim at that level, the
token-weighted mean of the segment's value minus the same segment's value at α = 0.
It is 0 at α = 0, and at every level if no token's value changes. A level with no
verbatim segment left has no value, so a family whose every segment is rewritten
loses α = 1.

- *Per family:* a straight line (2 parameters) against a step (3, with the change
  point searched over the gaps between levels), compared by
  dBIC = BIC(linear) − BIC(step). An event's dBIC is the mean over its families.
  Families need at least 5 levels (K ≥ 4).
- *Null:* BIC does not charge enough for a searched change point, so on pure noise
  dBIC is about +1, not 0. The reference is therefore the same fit with the values
  shuffled within each family.
- Report the mean curve, individual examples selected independently of score, the
  share of events above the shuffled reference, and the median change point.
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

Prompts are the 24 with the most events, 2 samples each, 300 tokens, temperature 0.7:
**24 × 2 × 8 = 384 generations**, 48 per arm. Check `axis.pt["steering"]` first: if Phase 2 found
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

**Matching cost.** About 17 generations per hour as measured, so all 384 would take
about 23 hours, more than there is between Tuesday ~14:30 and the deadline. P4-4's
decision is to match **288, about 17 hours**, arm by arm in `match.order`:
`steer_none` and the ±0.5 axis arms first (144 generations, ~8.5 hours: the main
contrast, which a run stopped early still gives), then ±0.25 (240, ~14 hours), then
capping (288). The `steer_mem_*` arms come last and are not matched: their outcome
is `p_t`, from `signals.jsonl`. Stop at multiples of 48, or `steer_summary` compares
arms over different prompts. To spend less, lower `steer.n_prompts` or `k` before
generating.

```bash
# on the machine that owns the corpus allowance, after Phase 1's own jobs have finished
# (one corpus process at a time, never two):
python -m phase1.run match --config data/phase4/steer/match.yaml --limit 288   # resumable; --limit counts
                                                                      # one call: after a restart, subtract what is matched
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
# GPU (M_post loaded once for all three); rerun after a stop or a refresh.
# With the work split (top of this file): track B runs `interp perturb`, track A runs `steer`, on
# different pods. `steer` is run by one person only: its generations are sampled.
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
| `interp.jsonl` | family member: `event_id, source, order, k, K, alpha, region` (the span region's text), `span`, `kept`, `kept_segs` |
| `negative_paraphrases.jsonl` | one reply per matched negative window and source |
| `first_edit_pairs_<arm>.jsonl` | resumable per-pair scores, edit locations and aligned token counts |
| `first_edit_<arm>.json` | paired estimates, group-bootstrap intervals and exclusion counts for the current inputs |
| `curves_<arm>.json` | per measure: `per_event`, `pooled`, `mean_curve`, `events` |
| `curves_<arm>.png` | mean trajectories on surviving verbatim segments and the first eligible family from each of up to four events sorted by ID |
| `perturb.jsonl` | (event, perturbation): `continuation, reproduced, span_frac, div_char, div_token, n_prefix, n_span_tokens` |
| `steer/` | `prompts.jsonl`, `gens_<arm>.jsonl`, `signals.jsonl`, `conditions.json`, `match.yaml`; after `steer_summary`: `proxy.jsonl`, `summary.json`; after matching: `spans.jsonl`, `cache/` |

GPU work, for 100 events, all unmeasured: `interp` about 2,000 forward passes of up to
~400 tokens, plus up to 200 passes for 100 matched negatives and one extra paraphrase call per negative. A fresh run reuses both positive passes. Backfilling an older run can cost two more passes per eligible positive. `perturb` uses 100 batches of up to 8 greedy continuations of ~35 tokens;
`steer` 384 generations of 300 tokens in batches of 16 plus 384 forward passes.
Together this should fit well inside an hour on the H200.

## 6. Decisions taken for the spec's TBDs

All in `config.yaml`; write them back into the spec once they have survived a real run.

| TBD | Decision |
|---|---|
| Unit of interpolation | phrase of ≤ 3 words, segmented by the paraphraser (LLM or human) and matched to the span exactly or up to punctuation; a reply that does not match is dropped; difflib alignment for plain-text paraphrases only (none at present) |
| α levels | every k = 0..K; 2 random nested orders per paraphrase |
| LLM paraphrasers | `openai/gpt-4.1-mini`, `google/gemini-2.5-flash-lite`, temperature 0 |
| First-edit criterion | Positive and negative suffix drops and their paired difference with prompt/source-group intervals. All α-curve fits are descriptive. |
| Change-point detection | the step's best change point per family (median per event); location and width of the pooled sigmoid |
| Prefix perturbations | the five types of section 3; greedy continuation; string comparison with the span |
| Steering magnitudes | β = ±0.25, ±0.5 of the mean residual norm (Phase 2 sweeps up to ±1) |
| Capping | one layer (primary), floor at the 25% quantile of default-response projections |
| I3 direction for the converse | mean-difference direction at the probe's best layer |
| NAR under steering | 24 prompts × 2 samples × 8 arms = 384 generations; 288 matched by Phase 1 in priority order (`steer_none`, ±0.5, ±0.25, capping), the `steer_mem_*` arms not matched; corpus-free proxy alongside |
| 4d | left out |

## 7. Not settled yet

- **Coverage and resolution.** Short spans may leave too few levels for curve fits
  or no aligned suffix after the first edit. Report both sample sizes. A jump and
  a rise over one or two units are indistinguishable on this grid. Later kept-token
  means can be unusually noisy. The previous shuffled-reference rule called a step
  in 12 of 20 no-effect simulations with shrinking token counts.
- **Human paraphrases.** There are 25, for 25 events; 24 of the 25 spans are
  labelled not generic. They are written as `[original, rewrite]` pairs
  and take the same exact-segmentation path as the LLM replies, so the families
  differ in authorship, not in how they are cut. That is a thin answer to the spec's
  threat T3 (LLM paraphrase style co-varies with `p`). `curves` pools all sources;
  to compare them, filter `interp.jsonl` by `source`.
- **Mixtures are not natural text.** Even the paraphraser's own segments give odd
  sentences at intermediate α ("ranks among the the most important"). A drop in
  log-probability at small α may be oddness, not loss of recall. The paired first-edit comparison measures how much of this
  sensitivity also appears on matched negative passages.
- **Capping** in Lu et al. acts on several layers with thresholds from per-token
  projections. Here it is one layer, and the threshold comes from response means, so
  it binds on more tokens than 25%.
- **Backlog from the code review of Tue 1 Dec** (not fixed; state with the results):
  - *Probe layer.* The refit of `mem_probe.pt` moved its best layer from 38 to 45. The
    first-edit estimate and the probe panel of `curves_<arm>.png` use layer 45; the
    `curves` fit of `span.mem_logreg` uses `curves.layer`, the axis' primary layer 38.
    Give the layer next to every probe number.
  - *End of the `kept.*` mean curve.* Families with no segment that stays verbatim end
    at α = (K − 1)/K, so the last grid points of `mean_curve` and of the figure's event
    mean average over fewer events than the rest. Do not read a change there.
  - *Stale interpolation rows.* A member's id does not include the paraphrase text, so
    `interp.jsonl` must be deleted if a paraphrase is replaced (section 1 says so).
- **`steer` and `cap` act on prompt positions too** (a property of the Phase 2 hooks).
- **Re-tokenization.** Steered outputs are stored as text; token counts and the
  signals come from re-tokenizing it, which can differ from the sampled tokens in rare
  cases. `finish_reason` is inferred from the count.
- **4b truncation** feeds completion tokens with no BOS and no template, and
  `prompt_swap` uses whichever event comes next in the table. Neither has been looked
  at on real events.
- **Nothing has run on the real model**, so batch sizes, memory, and whether greedy
  decoding reproduces spans at all (the `none` control) are unknown.
