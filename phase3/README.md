# Phase 3 (Observational analysis): instructions

How §5.3 of `experiment-plan-regurgitation-persona.md` (RQ2, RQ3, RQ5, RQ6) is carried
out by the deadline (all phases due end of Wednesday 2026-12-02). The code in this
directory implements it and passes its tests on synthetic data with planted effects
(`tests/test_phase3.py`). **Nothing here has been run on real events or on the 32B
model**, and some of the procedure is not settled (section 7).

Phase 3 is almost entirely numpy on arrays that Phase 2 saved. The one step that needs
the model is `doc_signals` (RQ5, RQ6).

| | Question | Analysis | Needs |
|---|---|---|---|
| RQ2 | Does `p_t` inside reproduction spans differ from matched non-reproduced text? | event-locked trajectories; E − E⁻ contrasts | token signals, axis, controls, E, E⁻ |
| RQ3 | Is the source type decodable from `h_t` during a span, above matched baselines? | linear probe by event, held out by event group | the same, plus labels |
| RQ5 | Do emitted memorized documents have a higher `p̄` than memorized ones that were not emitted? | matched-pair difference of `p̄(d, c)` | `memtest.jsonl`, the model once |
| RQ6 | Does `p̄` differ by provenance class once register and duplication are controlled? | regression of `p̄(d, c)` on class | the same |

## 1. Inputs and when they arrive

Directories are taken from `phase2/config.yaml` (`phase1_dir`, `out_dir`), so the two
phases cannot disagree about them. Phase 3 only reads them.

| Input | From | When (see `phase1/README.md` §0.3) |
|---|---|---|
| `data/phase2/token_signals/<gen_id>.npz` | Phase 2 `token_signals` | Sunday night onward |
| `data/phase2/axis.pt`, `controls.pt` | Phase 2 `axis`, `controls` | axis frozen Monday evening; the register probe exists only once conversational prompts are matched |
| `data/phase2/token_signals_base/` | Phase 2 `base_logprob` | optional |
| `data/phase2/source_vectors.pt` | Phase 2 `source_vectors` | optional; only its human-writer vector is used |
| `events.jsonl`, `negatives.jsonl`, `labels.jsonl`, `spans.jsonl` | Phase 1 | refreshed about every 75 minutes; frozen Tuesday 08:00 |
| `memtest.jsonl` | Phase 1 | Tuesday ~12:00 |

Every CPU stage recomputes from scratch, so rerun it whenever the tables or the
instruments change. Events without token signals for both their span and their
negative are skipped, and the event count is printed.

## 2. Commands

```bash
P="python -m phase3.run"                # --config phase3/config.yaml by default
$P collect locked decode                # CPU; rerun after every Phase 1 refresh
$P doc_signals                          # GPU, M_post, a few minutes; resumable. Tuesday midday
$P docs                                 # CPU
```

| Stage | Writes (under `data/phase3/`) |
|---|---|
| `collect` | `events.npz`: per-event windows, span means, mean activations (schema in `locked.collect`) |
| `locked` | `contrasts.csv`, `locked.json`, `fig_locked_<group>.png`, `fig_contrasts.png`, `fig_layers.png` |
| `decode` | `decode.json` |
| `doc_signals` | `docs/<cand_id>.npz`: mean activation of each `memtest.jsonl` passage under both contexts |
| `docs` | `rq5.csv`, `rq6.csv`, `fig_docs.png` |

Every figure's numbers are in the CSV or JSON next to it. In `fig_locked_<group>.png`
the group name has everything but letters, digits and `-` replaced by `_`
(`post:legal/boilerplate` becomes `post_legal_boilerplate`).

## 3. Conventions (read before interpreting a plot)

- **t0, t1.** A span is the model tokens that overlap `[char_start, char_end)`; t0 is the
  first and t1 the first token after the last (the spec's `s = y[t0:t1]`). Llama-2
  token indices in the Phase 1 tables are never used.
- **Onset-locked** windows put t0 at 0. **Offset-locked** windows put t1 at 0, so −1 is
  the last span token.
- **Which position is which.** Projections follow Phase 2: index t is the residual at the
  position whose input is token t. The state that *emitted* the first reproduced token
  is therefore onset index −1, not 0. `logprob` and `entropy` at t are about predicting
  token t, so onset index 0 is the first reproduced token itself.
- **Missing positions.** A window position is dropped for an event if it is outside the
  generation, beyond the far end of the span (an onset window stops at t1, an offset
  window starts at t0, so "inside" and "after" are never mixed), or inside another
  detected span with a status in `mask_spans`. Each position is averaged over the events
  that have it; the count is in `locked.json` (`n`), and positions with fewer than
  `min_count` events are not reported. Later positions inside the span therefore come
  from the longer spans only.
- **Negatives** get the identical treatment, with the matched window as the "span".
- **Groups.** `post` and `base` are the two arms; `post:<type>` is one labelled source type;
  `post-base` is (E − E⁻ for M_post) − (E − E⁻ for M_base) on the prompt types the base
  arm was run on.

## 4. The analyses

### RQ2: event-locked signals and contrasts

Signals, at every Phase 2 layer unless noted:

| Signal | What it is |
|---|---|
| `p` | projection on the Assistant axis |
| `register` | projection on the register probe direction (logistic probe) |
| `p_noreg` | projection on the axis after removing its component along the register direction, renormalised |
| `human_writer` | projection on Phase 2's human-writer vector, if it exists |
| `mem_probe` | memorization probe score, **refitted here held out** (below) |
| `type_true` | one-vs-rest score for the event's own source type, held out |
| `logprob`, `entropy` | of the arm's own model (no layer) |
| `logprob_base` | M_post's generation scored by M_base, where Phase 2's `base_logprob` was run |

The contrast is paired by `event_id`: (mean of the signal over the span) − (mean over
the matched negative window), averaged over events.

Controls reported next to every `p` result:

- **Random-direction null.** The same contrast for Phase 2's 100 random unit directions:
  their central 95% range (`null_lo`, `null_hi`) and the share at least as extreme as
  the axis (`null_p`). It asks whether the axis is special, not whether the effect is
  zero: if reproduction moves the residual in *any* direction, random directions move too.
- **Register.** The `register` contrast itself, and `p_noreg`. If `p` moves and `p_noreg`
  does not, the effect is register (threat T2).

**Held-out readouts.** Phase 2's memorization probe and source vectors are fitted on the
same events they would be evaluated on here. With a few thousand dimensions and about a
hundred events, an in-sample direction separates anything. So `collect` refits both in
folds and applies to each event only a probe that never saw its group. `mem_probe`
rising inside spans is still what the probe was trained to do; it validates `m_t` and
is not a finding. Its shape around onset and offset is the informative part.

### RQ3: decoding source type

One sample per event (mean activation over the span), one-vs-rest logistic probe with
Phase 2's `C`, balanced accuracy on held-out folds, per layer. Baselines:

- **chance**: 1 / (number of types);
- **shuffled labels**: the same pipeline with labels permuted across events (primary
  layer, `decode.n_perm` times), giving `p_shuffled`;
- **matched negatives**: the same pipeline on the negative windows, labelled with their
  event's type. Negatives share the prompt, so this is what topic alone gives away.
  The claim "decodable during reproduction" rests on `span_minus_negative`.

Only source types with at least `min_type_events` events take part. Authors are not
decoded: at 60–120 events almost none recurs.

### RQ5: emitted versus memorized-not-emitted

`doc_signals` teacher-forces each passage (`prefix` + `reference`, about 100 Llama
tokens) under two contexts: `raw` (plain text) and `chat` (the assistant's turn after
`docs.assistant_prompt`), and stores the mean residual over its tokens. `p̄(d, c)` is
that mean projected on the axis, so a changed axis needs no new GPU pass.

`docs` then compares, among passages memorized under each memtest prompt format,
emitted minus not emitted: over the matched pairs of `phase1.report.matched_pairs`
(same subset, duplication decade and length octave), and over all memorized passages
unmatched. Phase 1 expects about 10 pairs: this is underpowered and should be reported
that way.

### RQ6: provenance

OLS of `p̄(d, c)` on class dummies (reference: the largest class), unadjusted and
adjusted for `log10(1 + dup_count)` and the passage's mean register projection. Two
class schemes: the corpus subset of every tested passage, and the labelled source type
of the event that emitted it (emitted passages only).

### Statistics

- **Bootstrap unit.** Events are resampled in *groups*: `phase2.probes.event_groups`,
  events that share a prompt or a source document. Overlapping spans of one generation
  are separate events and negatives come from sibling samples of the prompt, so single
  events are not independent. The same groups define every cross-validation fold.
  RQ5 resamples pairs (or documents), RQ6 documents. Tokens are never resampled.
- **Intervals** are 95% percentile intervals from `n_boot` resamples.
- **p-values** are est / (bootstrap standard error) against a t distribution with
  (groups − 1) degrees of freedom. A subset whose events all fall in one group gets an
  estimate but no interval and no p-value (and RQ3 is skipped), since nothing can be
  resampled or held out.
- **Multiple comparisons: Holm**, within each output table, over the rows at the primary
  layer (`axis.pt["primary_layer"]`) plus the signals that have no layer; column
  `p_holm`. In `rq6.csv` the family is the class terms of the adjusted models. Other
  layers are a sensitivity check and are not corrected.

## 5. Decisions taken for the spec's TBDs

All are in `config.yaml`.

| TBD | Value | Why |
|---|---|---|
| Window ±w | 30 tokens | spans are ~20 tokens and outputs ≤ 300, so most events have full history |
| Bootstrap unit | event groups, not single events | see above; stricter than the spec's "over events" |
| Multiple-comparison correction | Holm, per table, primary layer | controls family-wise error without assuming independence |
| Events a source type needs | 15 (`min_type_events`) | Phase 1's criterion is 30, which two types may not reach |
| Author decoding | dropped; source type only | too few events per author |
| Other spans inside a window | cut out if `event`, `boilerplate` or `prompt_copy`; `short` matches kept | a baseline should not contain reproduction; short matches are everywhere |
| RQ5 "assistant turn" context | user turn "Write a short passage.", passage as the reply | a neutral request; untested alternative: Phase 1's continuation instruction |
| `p̄` tokens | all tokens of prefix + reference except the first 4 | the first positions have atypical residuals |
| RQ6 sampling scheme | none of its own: the passages Phase 1 tested | no corpus queries are available for a new sample |
| RQ6 classes | corpus subset; labelled source type | what exists for these passages |
| RQ6 class size | ≥ 10 passages | smaller classes give meaningless coefficients |
| Register probe used | Phase 2's logistic probe direction | |

## 6. What is tested

`tests/test_phase3.py`, offline, synthetic arrays in Phase 2's file format:

- a planted step appears at onset index 0 and offset index −1, not one off, for
  projections and for log-probability;
- windows stop at the ends of the text, at the far end of the span, and around other
  detected spans; per-position counts are checked by hand;
- contrasts recover planted values with intervals that cover them (including
  `post-base`); a signal with nothing planted shows nothing; Holm by hand;
- the bootstrap covers a planted mean and widens when data are clustered;
- held-out readouts provably cannot use a feature specific to their own group;
- decoding finds a planted type in spans and not in negatives;
- RQ5 and RQ6 recover planted coefficients; `doc_signals` equals a direct call of
  `phase2.acts.project`, on a tiny random model;
- the whole CLI end to end, with source-type names that contain a slash and a space,
  and with the Phase 1 files unchanged afterwards.

Not tested: anything on real events, real activations or the 32B model; run time and
memory at full scale; whether the figures read well with real noise.

## 7. Not settled yet

- **The axis on M_base.** The `base` group projects M_base activations on an axis
  extracted from M_post. This assumes the two checkpoints share a residual basis, which
  nobody has checked. Phase 2 extracts no base-model axis.
- **Too few base events.** 120 base generations may yield a handful of events; the
  `post-base` row may be uninformative.
- **Negatives are matched on prompt, length and position only.** A difference in `p`
  between a span and its negative can still be content. `p_noreg` addresses register
  only as far as one linear probe captures it.
- **Label leakage through the prompt in RQ3.** Folds hold out whole prompts, and the
  negative baseline measures what the prompt gives away, but both rely on LLM labels
  that are known to be weak (`phase2/README.md` I2).
- **RQ5 text.** Phase 1 decoded prefix and reference separately, which loses the space
  between them; `docs.doc_text` puts one back by rule. It is wrong when a word is split
  across the two, and it adds no space before a reference that starts with an opening
  bracket or quote. One token in about a hundred.
- **RQ5 with the assistant-turn context** depends on the user turn chosen. One wording
  is used; sensitivity to it is not measured.
- **RQ6 is not a stratified sample of D.** The passages are those Phase 1 drew through
  seed n-grams from the model's own output, plus emitted documents. Class coefficients
  describe that sample.
- **RQ6 bootstrap** refits the regression on each resample; with a class near the
  minimum size a resample can lose it, which pulls that coefficient towards zero.
- **p-values use a t approximation** to the bootstrap distribution. With fewer than
  about 20 groups, read the intervals instead.
- **Predictions (spec §6)** are not filled in. They should be before the first real run
  of `locked`.
- **Trajectory figures show one layer** (the primary one). Other layers are in
  `locked.json` and `fig_layers.png` (contrasts only).
