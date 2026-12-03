# Phase 2: Instruments

Phase 2 builds four measurements on the residual stream of OLMo 2 32B Instruct (M_post).
Phases 3 and 4 apply them to the text found in Phase 1 (§5.2 of
[`docs/experiment-plan.md`](../docs/experiment-plan.md)).

| | Instrument | Output | Used by |
|---|---|---|---|
| I1 | Assistant axis `â^ℓ` and projection `p_t = ⟨h_t^ℓ, â^ℓ⟩` (Lu et al., 2026) | `axis.pt` | Phase 3 (all analyses), 4a, 4c (steering and capping) |
| I2 | Source-type and "human writer" vectors | `source_vectors.pt` | Phase 3 (`human_writer`), 4a (`source_all`, `human_writer`) |
| I3 | Memorization signal `m_t`: a probe for reproduced vs. novel tokens | `mem_probe.pt` | Phase 3 (refitted held out), 4a (first-edit measure), 4c (converse steering) |
| I4 | Controls: 100 random directions per layer, register probe | `controls.pt` | Phase 3 (random-direction null, `register`, `p_noreg`) |

Per-token activations of every matched Phase 1 generation (`token_signals/`) are also
written here; Phase 3's event-locked analyses read them.

Validation numbers for all four instruments are in
[`docs/phase2-instrument-validation.md`](../docs/phase2-instrument-validation.md).

## Running it

Setup (environment, `OPENROUTER_API_KEY`, GPU) is in the [top-level README](../README.md).
Phase 2 reads the Phase 1 tables in `data/phase1/` (schemas: [`phase1/README.md`](../phase1/README.md),
"Table schemas") and writes to `data/phase2/`. The config is `phase2/config.yaml`, the default.

```bash
P="python -m phase2.run"
$P axis_generate axis_judge axis_acts axis axis_steer   # I1. GPU; the judge needs OPENROUTER_API_KEY
$P token_signals                                         # GPU: M_post's generations, then M_base's (--arm for one)
$P base_logprob                                          # GPU: M_post's generations scored by M_base (optional)
$P check controls mem_probe source_vectors               # CPU: alignment check, I4, I3, I2
```

- GPU stages need one 80 GB GPU (the 32B model is about 65 GB in bf16); only one checkpoint
  is loaded at a time. Stages given in one command share the loaded model.
- Every stage skips what is already on disk: after an interruption, run the same command again.
- Measured on one H200 for I1: generation 12.5 min, judging 3.7 min (OpenRouter),
  activations 3.2 min, plus the model download.
- `token_signals` covers the generations that have a row in `spans.jsonl` (i.e. were
  matched in Phase 1) plus every WildChat and ELI5 generation, which the register probe
  needs (`token_signals.only_matched`, `also_types`).
- The axis is fixed at `axis.primary_layer: 38`. Nothing downstream needs re-running
  unless `axis_acts` is.
- `phase2/smoke.yaml` runs every stage on the Phase 1 smoke tables (`data/smoke/`) with
  OLMo 2 1B. It was not used for any result.

## Outputs

Under `data/phase2/`. `.pt` files hold `(L, d)` arrays in the order of their `layers` entry.

| File | Contents | In git |
|---|---|---|
| `axis.pt` | `axis` (unit `â^ℓ`), `layers`, `primary_layer`, `resid_norm` (mean residual norm of default responses), `default_mean`, `role_vectors` (incl. `human_writer`), `axis_roles`, `proj_default`, held-out `auroc` / `auroc_all`, `steering` | yes |
| `axis/responses.jsonl`, `scores.jsonl` | I1 responses and judge scores (0–3) | yes |
| `axis/steer.jsonl`, `steer_scores.jsonl` | steering-validation generations and scores | yes |
| `axis/acts/` | mean activation of each I1 response (~295 MB) | no: regenerate with `axis_acts` |
| `controls.pt` | `random` (L, 100, d) unit directions; `register` (`logreg`, `mean_diff` probes, each with `direction`, `auroc`); `register_prompts` | yes |
| `mem_probe.pt` | `logreg` and `mean_diff` probes (`direction`, `auroc` per layer with interval), `auroc_logprob`, `auroc_neg_entropy`, `best_layer`, `m_t`, `n_events`, `n_docs` (groups), `n_tokens` | yes |
| `source_vectors.pt` | `all`, `source_type[type]`, `human_writer`, `authors`, event counts | yes |
| `token_signals/<gen_id>.npz` | `ids`, `offsets`, `layers`, `acts` (L, T, d) float16, `logprob`, `entropy`: about 15 MB per generation, ~17 GB in all | no: regenerate with `token_signals` |
| `token_signals_base/<gen_id>.npz` | the same for M_post's text under M_base, without activations | no: regenerate with `base_logprob` |
| `i1.log` … `i4.log` | console output (see the validation doc for which run each is from) | yes |

`token_signals` stores activations, not projections: project with
`acts.projection(sig["acts"], axis["axis"])`, so the axis can change without a GPU.

## Teacher forcing

Every instrument except the I1 extraction is applied to Phase 1 text by teacher forcing:
rebuild the context the model saw, run one forward pass, and read `h_t^ℓ` at the tokens
of interest (`acts.build_context`, `acts.forward`, `acts.project`).

1. **Context.** M_post: the chat template applied to `[{"role": "user", "content": prompt}]`
   with the generation prompt, then `completion`. M_base: the `rendered` field, then
   `completion`. Corpus passages (Phase 3, RQ5/RQ6) use `chat=False` for raw text.
2. **Spans by character, never by Phase 1 token index.** `tok_start` / `tok_end` in the
   Phase 1 tables index Llama-2 tokens (the corpus index's tokenizer), not OLMo's. Use
   `char_start` / `char_end`, offsets into `completion`; a model token belongs to the span
   if its character range overlaps `[char_start, char_end)` (`acts.span_mask`).
3. **Newlines are tokenized one at a time for M_post.** The instruct model emits a blank
   line as two `\n` tokens, while its tokenizer merges them into one. Plain re-tokenization
   reproduced the sampled token ids in 0 of 48 test generations; splitting at newlines
   reproduced them exactly in 35 of 48 (the rest differ at an occasional unusual word
   split). Phase 1 stored text, not token ids, so a few positions per generation can still
   differ from what the model saw when it sampled.
4. **Index alignment.** In every per-token array, index `t` describes completion token `t`:
   `acts[:, t]` is the residual at the position whose *input* is token `t`; `logprob[t]` and
   `entropy[t]` are about predicting token `t` (from the logits one position earlier). The
   state that *emitted* token `t` is therefore `acts[:, t − 1]`.
5. **Layers.** Layer ℓ is the output of block ℓ (0-indexed), read with a forward hook on
   the block. `hidden_states` is not used: in the installed transformers its last entry is
   after the final norm, and it does not see steering hooks.
6. **Sanity check.** `python -m phase2.run check` decodes the model tokens selected for
   five events per arm and compares them with `events.jsonl` `text`. Run it before trusting
   any span-level number.

Activations are stored for the whole completion, not just the span: Phase 3 needs windows
around onset and offset, and negatives come from the same or sibling generations.

## Instruments

### I1. Assistant axis

A scaled-down replication of Lu et al. (2026) on M_post, with their roles, system prompts,
extraction questions and judge rubric ([`roles/PROVENANCE.md`](roles/PROVENANCE.md)).

1. Generate answers (200 tokens, temperature 0.7) to the extraction questions under the
   default Assistant (5 default system prompts) and under 50 roles × 2 system prompts.
   10 roles and 10 of the 40 questions are held out; train roles answer the 30 train
   questions, held-out roles the held-out questions.
2. A judge (`openai/gpt-4.1-mini`, Lu et al.'s choice) scores each role response 0–3 for
   how fully it plays the role. Responses scored 3 are kept; a role needs ≥ 10 kept
   responses to get a vector.
3. Role vector = mean over its kept train responses of the mean residual over response
   tokens, per layer. `a^ℓ` = mean default-Assistant activation − mean of the role vectors;
   `â^ℓ` is its unit vector. Higher `p_t` is more Assistant-like.
4. Validation: held-out AUROC of the projection, held-out default responses against
   held-out role responses (score-3 only, and all). The primary layer is the best one,
   taking the most central layer among those within 0.01 of the best.
5. Steering: add `β × resid_norm × â` at the primary layer while answering 20 questions,
   β ∈ {±0.25, ±0.5, ±1}, and judge how far each reply is from the Assistant
   (0 = Assistant, 3 = another persona; incoherent replies are counted separately).

### I2. Source and human-writer vectors

- **Source-type vectors:** for each LLM-labelled source type with ≥ 30 events, the mean
  over its events of (mean activation over span tokens − mean over the matched negative).
  `all` is the same over every event. Phase 1's source-type labels did not survive a hand
  check (see [`phase3/README.md`](../phase3/README.md)), so only `all` is used downstream.
- **Human-writer vector:** one extra role in the I1 run (`human_writer` in
  `roles/roles.json`), whose system prompts ask the model to write as the human author of
  the piece. It is generated and judged like the other roles but not averaged into the
  axis; the vector is its role vector minus the default mean.
- **Author vectors** were not built: no author recurs among the events (no named author
  has more than one event in the table the vectors were built from).

### I3. Memorization signal

Positives are tokens inside event spans, negatives the tokens of the matched negative
windows. Two linear directions are fitted per layer, a logistic probe (L2, `C` = 0.01,
standardized features) and a mean-difference direction, cross-validated in 5 folds by
**event group**: events that share a source document or a prompt are one group
(`probes.event_groups`), because overlapping spans of one generation are separate events
and negatives come from sibling samples of the prompt. Held-out AUROC has a bootstrap
interval over groups and is compared with plain token log-probability and negative
entropy under M_post on the same tokens. `m_t` is the probe if the logistic probe at its
best layer beats log-probability, otherwise log-probability. The mean-difference direction
at the best layer is the direction for Phase 4c's converse steering.

### I4. Controls

- **Random directions:** 100 random unit vectors per layer (seed 0). Phase 3 reports every
  projection contrast against this null, rescaled as needed.
- **Register probe:** expository (encyclopedia, tutorial) vs. conversational (WildChat,
  ELI5) text, 32 random tokens outside every detected span per generation, logistic and
  mean-difference directions, folds by prompt. Phase 3 reports the register projection
  itself and `p_noreg`, the axis with its register component removed (threat T2).

## Decisions

| Choice | Value | Why |
|---|---|---|
| Layers | 19, 26, 32, 38, 45 of 64 (depth fractions 0.3–0.7) | middle layers, as in Lu et al.; changing them invalidates every file in `data/phase2/` |
| Primary layer | 38 | best held-out AUROC (rule in I1, step 4) |
| I1 scale | 50 roles (10 held out) × 2 system prompts × 40 questions (10 held out); 5 default prompts | fits one GPU in well under an hour |
| Kept role responses | judge score 3; ≥ 10 per role (`min_kept`) | Lu et al. keep fully role-playing responses only |
| Steering sweep | β ∈ {±0.25, ±0.5, ±1} × mean residual norm, 20 questions | reused for Phase 4c's magnitudes |
| Probe groups | events sharing a source document or prompt | a split by document alone puts the same tokens on both sides |
| `m_t` | probe if it beats log-probability, else log-probability | the probe adds nothing unless it does |
| Register data | `allow_unmatched: true` | Phase 1 matched no conversational prompts, and the probe cannot be fitted without them |
| Source-type vector threshold | ≥ 30 events | Phase 1's exit criterion |
| Sampling | temperature 0.7, top-p 1.0, `top_k=0` | transformers would otherwise sample from the top 50 tokens only |

## Results

- **I1.** Held-out AUROC 0.945 at layer 38 (0.89–0.95 across layers). Steering by
  β = −1 gives a non-Assistant score of 2.85 / 3 against 0 unsteered; β = +0.5 gives 0.
- **I3.** On the 436 M_post events (130 groups), the probe beats log-probability at every
  layer: logistic AUROC 0.753 [0.732, 0.775] at the best layer, 45, against 0.673
  [0.659, 0.684] for log-probability. `m_t` is the probe.
- **I4.** The register probe separates the two registers almost perfectly (logistic
  AUROC 0.991 [0.981, 0.997] at layer 38).

Full tables, and which run produced each file:
[`docs/phase2-instrument-validation.md`](../docs/phase2-instrument-validation.md).

## Limitations

- **Judge model.** I1's role-play judge was `openai/gpt-4.1-mini`, the judge Lu et al.
  used; `openai/gpt-6-luna` would have been the better choice (experiment plan, T14). The
  axis was not rebuilt.
- **Axis transfer.** The axis is extracted from role-play prompts and applied to
  expository text with no role prompt; it may not mean the same thing there (T5). Results
  may depend on the layer; the other four layers are reported as a sensitivity check.
- **Register probe data.** The conversational class comes from generations that were never
  matched against the corpus, so their tokens may include undetected reproduction. Register
  is also confounded with prompt type.
- **`source_vectors.pt` was built on an earlier, 137-event version of the Phase 1 tables**
  and not rebuilt on the final 484-event tables. `human_writer` comes from the I1 run and
  does not depend on events; `all` and `source_type` do (Phase 4a's `span.source_all`).
- **I3 layer choice** is made on the same cross-validated numbers it reports, which favours
  the probe slightly. The probe in `mem_probe.pt` is fitted on all events; Phase 3 refits it
  in folds before applying it to events.
- **Teacher forcing** reproduces the sampled tokens exactly for about three quarters of
  generations (T4).

## Code

| Module | Contents |
|---|---|
| `acts.py` | The core, imported by Phases 3 and 4: `load_model`, `build_context`, `forward`, `span_mask`, `project`, `projection`, `generate`, and the context managers `steer` and `cap`. Its docstring fixes the alignment conventions |
| `signals.py` | `token_signals` stage; CPU readers `load_signals`, `window`, `check_alignment`; `save_npz` (atomic write) |
| `axis.py` | I1: generation, judge, response activations, axis, held-out AUROC, steering validation |
| `probes.py` | I3 probe, I4 controls, I2 vectors; `auroc`, `group_folds`, `event_groups`, `auroc_ci` |
| `roles/` | 50 roles, 5 default prompts and 40 questions from Lu et al.'s repository, plus the `human_writer` role ([`PROVENANCE.md`](roles/PROVENANCE.md)) |
| `run.py` | CLI; its docstring lists every stage and output file |
| `config.yaml`, `smoke.yaml` | the run behind the results; a pre-flight with OLMo 2 1B on the smoke tables |

`project(model, tok, prompt, completion, layers, chat=True, system=None, directions=None)`
is the teacher-forcing entry point for other phases; `chat=False` is for M_base or raw text.
