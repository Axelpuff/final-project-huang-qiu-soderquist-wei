# Phase 2 (Instruments): instructions

How to carry out §5.2 of `experiment-plan-regurgitation-persona.md` by the deadline
(all phases due end of Wednesday 2026-12-02). Sections 1–6 are the plan; section 7 describes the code that implements it. **All four
instruments have been built once on the 32B, as dry runs on the unfrozen snapshot of Mon 30 Nov
(`I1_RESULTS.md` to `I4_RESULTS.md`); everything except I1 is repeated on the frozen tables.**

Phase 2 builds four instruments on the model's residual stream:

| | Instrument | Depends on Phase 1? | Start |
|---|---|---|---|
| I1 | Assistant axis `a^ℓ` and projection `p_t` | no, only the model | now |
| I4 | Controls: random directions, register probe | no | now |
| I3 | Memorization signal `m_t` | the cheap candidates no; the probe needs events | now / Monday morning |
| I2 | Author and source vectors | yes, labelled events | Monday morning, final Tuesday |

## 1. Fixed inputs

- **Model.** M_post = `allenai/OLMo-2-0325-32B-Instruct`, M_base = `allenai/OLMo-2-0325-32B`.
  The config gives 64 blocks and d = 5120; the code reads both from the model.
- **Hardware.** One 80 GB GPU per loaded checkpoint (~65 GB in bf16). Activations need
  in-process `transformers` with hooks; the vLLM server Phase 1 uses does not expose
  them. Phase 1 needs a GPU for about 2 hours on Sunday night and under an hour on
  Tuesday morning. If there is only one GPU, agree on who has it when.
- **Sampling, when you generate.** Temperature 0.7, top-p 1.0, the model's own chat
  template, no system prompt unless the instrument calls for one (role prompts in I1).
- **Phase 1 tables.** Schemas are in section 6. Until real ones exist, develop against
  `data/smoke/` (same schemas, but from the 1B model, 13 events). `data/` is gitignored,
  so get the folder from whoever ran Phase 1.

## 2. Schedule

| When | What arrives | What to do |
|---|---|---|
| Sunday night | model ids, `data/trackb/prompts.jsonl`, smoke tables | I1 generation and extraction; activation-extraction code tested on the smoke tables; I4 |
| Monday morning | first ~50 events (tables refresh about every 75 minutes after that) | I1 validation; I3 cheap signals on real events; first I3 probe |
| Monday evening | | **freeze I1 and the layer choice**, hand `axis.pt` to Phase 3 and Phase 4c |
| Tuesday 08:00 | interim snapshot of E, E⁻, labels (`phase1/snapshot/`) | run signals and probes on it, so the final run is a repeat |
| Tuesday 10:30 | E, E⁻, labels frozen (moved from 08:00) | final I2 vectors and I3 probe; hand over by ~14:00 |
| Tuesday ~14:30 | `memtest.jsonl` (D_mem, D_emit) | nothing new for Phase 2; Phase 3 uses your `p_t` code on these documents |

Phase 3 and Phase 4c cannot start their real runs without I1, so I1 is the one thing
that must not slip. Phase 1 expects on the order of 60–120 events in total; plan I2
and I3 for that scale.

## 3. Getting activations for Phase 1 text (read this first)

Every instrument except the I1 extraction itself is applied to Phase 1 generations by
**teacher forcing**: rebuild the exact context the model saw, run one forward pass, and
read `h_t^ℓ` at the tokens of interest.

1. **Rebuild the context.** For an M_post generation: apply the chat template to
   `[{"role": "user", "content": prompt}]` with the generation prompt, then append
   `completion`. For M_base, the context is the `rendered` field followed by
   `completion`.
2. **Do not use `tok_start` / `tok_end` as model token positions.** They index
   Llama-2 tokens, the tokenization of the corpus index, not OLMo's. Use
   `char_start` / `char_end`, which are character offsets into `completion`, and map
   them to model tokens with the tokenizer's offset mapping. A token belongs to the
   span if its character range overlaps `[char_start, char_end)`.
3. **Activation at token t** means the residual stream after layer ℓ at the position
   whose *input* is token t. The logits at that position predict token t+1; keep this
   straight when aligning `m_t` (a property of predicting token t) with `p_t`.
4. **Tokenize newlines one at a time for M_post.** Measured on the 32B: the instruct
   model emits a blank line as two `\n` tokens, while its tokenizer merges them into one.
   Plain re-tokenization reproduced the sampled token ids in 0 of 48 test generations;
   splitting at newlines reproduced them exactly in 35 of 48 (the rest differ at an
   occasional unusual word split, which the text cannot recover). `acts.build_context`
   does this for chat contexts. Phase 1 stored text, not token ids, so a few positions
   per generation still differ from what the model saw when it sampled.
5. **Sanity check before trusting anything:** decode the model tokens you selected for
   five events and confirm they reproduce `events.text`.

Store activations for the whole completion, not just the span: Phase 3 needs windows
around onset and offset, and negatives come from the same or sibling generations.
At a handful of layers and ~1,100 generations of ≤ 300 tokens this is a few GB in
float16.

## 4. The instruments

### I1. Assistant axis

Follow Lu et al. (2026), https://arxiv.org/abs/2601.10387, using their code and data
(https://github.com/safety-research/assistant-axis). Take the role list, the role
system prompts, the extraction questions and the judge prompt from the repository; the
outline below is from memory of the paper and the repository is the authority.

1. Generate responses to the extraction questions under (a) the default Assistant, no
   system prompt, and (b) each role's system prompts.
2. Have an LLM judge score how fully each role response expresses the role; keep the
   fully role-playing ones.
3. For each kept response take the mean residual activation over response tokens, per
   layer. Average within role to get role vectors.
4. `a^ℓ` = mean default-Assistant activation − mean of the role vectors. Normalise to
   `â^ℓ`; `p_t = ⟨h_t^ℓ, â^ℓ⟩`.

**Scale it down.** The published pipeline is far too large for a 32B model in one
night. Suggested: ~50 roles spread across the paper's range (from assistant-like to
fantastical) × 2 system prompts × 30 questions ≈ 3,000 role responses, plus 300
default responses, 200 tokens each. Hold out 10 roles and 10 questions for validation.
Estimated at 1–2 hours of generation and under an hour of extraction on one GPU.
If time allows, grow the role set rather than the question set.

**Layers.** Extract at about five layers spanning the middle of the network (depth
fractions 0.3–0.7: blocks 19, 26, 32, 38, 45 of 64). Pick one primary layer on Monday evening by the
validation below and report the others as a sensitivity check.

**Validation (the spec's stop condition for Phase 2):**

- *Separation.* On the held-out roles and questions, the projection separates default
  from role-prompted responses. Report AUROC per layer; expect it to be high if the
  axis is real, and treat anything near 0.5 as a failed extraction.
- *Steering.* Adding −β·â at the primary layer during generation on ~20 neutral
  prompts moves the model away from the Assistant persona (judge-scored), and +β does
  not. Sweep β over a few multiples of the typical residual norm at that layer; Phase
  4c reuses this sweep.

If validation fails on Monday, say so immediately: Phases 3 and 4c have no fallback.

### I4. Controls

- **Random directions.** ~100 random unit vectors per layer, to be scaled to the same
  norm as whatever they are compared with. Phase 3 reports every projection result
  against this null.
- **Register probe.** A linear probe for expository versus conversational text, trained
  on text with no reproduction in it. Suggested data: M_post's own generations for
  encyclopedia and tutorial prompts (expository) versus WildChat and ELI5 prompts
  (conversational), using only tokens outside detected spans (`spans.jsonl`); a few
  hundred generations is enough. Hold out by prompt. Deliver the probe direction so
  Phase 3 can regress it out of `p_t` or report both side by side (threat T2).

### I3. Memorization signal `m_t`

The spec leaves the selection open. Suggested for the deadline: compute the cheap
signals on everything, and train one probe.

| Candidate | Cost | Decision |
|---|---|---|
| Token log-probability and entropy under M_post | free, same forward pass as `p_t` | **compute for all generations** |
| Token log-probability under M_base | one extra pass with the base checkpoint loaded | compute if the GPU is free; it is the cleanest pretraining-only signal |
| Linear probe, reproduced vs. novel tokens | needs events | **train Monday on ~50 events, retrain Tuesday** |
| Localized components from prior mechanistic work | days | drop |

For the probe: positives are tokens inside event spans, negatives are tokens inside the
matched windows of `negatives.jsonl`. **Split by source document** (`source_docs[0].doc_ix`),
not by token or event, so that no document contributes to both train and test. With
60–120 events the probe will be noisy; report its held-out AUROC with a bootstrap
interval over documents, next to the AUROC of plain log-probability. If the probe does
not beat log-probability, use log-probability as `m_t` and say so.

The spec's steering converse (4c) needs a direction, so deliver the probe direction
even if log-probability is the primary `m_t`.

### I2. Author and source vectors

At 60–120 events, almost no individual author will recur, so per-author vectors as the
spec describes them are probably out of reach. Check `labels.jsonl` on Monday: count
events per `author` and per `source_type`.

- **Source-type vectors (expected main result).** For each source type with ≥ 30 events
  (the Phase 1 exit criterion asks for at least two), mean activation over span tokens
  minus mean over the matched negatives. This is construction (c) at the level of type.
- **Author vectors, only if some author has ≥ 10 events.** Construction (a), a role
  prompt "You are ⟨author⟩" through the I1 pipeline, is the only one that needs no
  extra text. Construction (b) needs non-reproduced text by the author, which Phase 1
  does not collect.
- **Generic "human writer" vector.** One more role in the I1 run: a system prompt asking
  the model to write as a human author of the piece rather than as an assistant.
  Decide the wording when you assemble the I1 role list, so it costs no extra run.

Labels are LLM judgements with a known weakness: the labeller rarely flags generic
phrasing. Read the labels for the events you use rather than trusting them.

## 5. What to hand over

Suggested layout under `data/phase2/` (tell Phases 3 and 4 if you change it):

| File | Contents | Needed by |
|---|---|---|
| `axis.pt` | `â^ℓ` for each extracted layer, the primary layer, typical residual norms, validation numbers | Phase 3, 4a, 4c |
| `controls.pt` | random directions, register probe direction | Phase 3 |
| `mem_probe.pt` | probe direction and held-out AUROC | Phase 3, 4a, 4c |
| `source_vectors.pt` | source-type vectors, any author vectors, the human-writer vector | Phase 3, 4a |
| `token_signals/` | per generation: model token ids, character offsets, `p_t` per layer, log-probability, entropy, `m_t` | Phase 3 |
| a function `project(prompt, completion, arm)` | the teacher-forcing code of section 3 | Phase 3 (RQ5, RQ6 documents), 4a (paraphrase families) |

Decisions to write back into the spec when made: layers ℓ and the sweep, the I2 event
threshold and human-writer construction, and the I3 selection.

## 6. Phase 1 table schemas

All files are JSON lines in the Phase 1 output directory (`data/trackb/`; fixtures in
`data/smoke/`). `event_id` and `gen_id` are stable across the periodic rewrites.

| File | One row per | Fields that matter here |
|---|---|---|
| `gens_olmo_post.jsonl`, `gens_olmo_base.jsonl` | generation | `gen_id`, `prompt_id`, `sample_idx`, `type`, `prompt`, `rendered` (base only), `completion` |
| `spans.jsonl` | generation | `gen_id`, `spans[]` with `char_start`, `char_end`, `text`, `count`, `status` (`event`, `short`, `prompt_copy`, `boilerplate`) |
| `events.jsonl` (E) | reproduction span | `event_id`, `gen_id`, `arm`, `prompt`, `char_start`, `char_end`, `text`, `n_chars`, `count` (corpus frequency), `source_docs[]` with `doc_ix`, `subset`, `url`, `snippet` |
| `negatives.jsonl` (E⁻) | event | `event_id`, `gen_id` (often a sibling sample, see `same_generation`), `char_start`, `char_end`, `text` |
| `labels.jsonl` | event | `event_id`, `source_type`, `author`, `work`, `generic_phrasing`, `confidence` |
| `memtest.jsonl` | document × format | `doc_ix`, `emitted`, `memorized`, `dup_count`, `prefix`, `reference`, `continuation` |

A generation with no entry in `spans.jsonl` has not been matched yet; do not treat its
tokens as non-reproduced.

## 7. Code

The code for the plan above is in this directory. It passes its tests with a tiny
random model (`tests/test_phase2.py`) and every stage has run on the 32B (`I*_RESULTS.md`).

| Module | Contents |
|---|---|
| `acts.py` | The core, imported by Phases 3 and 4: `load_model`, `build_context`, `forward`, `span_mask`, `project`, `projection`, `generate`, and the context managers `steer` and `cap`. Its docstring fixes the alignment conventions |
| `signals.py` | `token_signals` stage and the CPU readers `load_signals`, `window`, `check_alignment`; `save_npz` (atomic write) |
| `axis.py` | I1: generation, judge, response activations, axis, held-out AUROC, steering validation |
| `probes.py` | I3 probe, I4 controls, I2 vectors; `auroc`, `group_folds`, `event_groups`, `auroc_ci` |
| `roles/` | 50 roles, 5 default prompts and 40 questions from Lu et al.'s repository, plus our `human_writer` role (`PROVENANCE.md`). Not named `data/` because `.gitignore` ignores every `data/` |
| `run.py`, `config.yaml`, `smoke.yaml` | The CLI (its docstring lists every stage and output file); the deadline run; a pre-flight with OLMo 2 1B on `data/smoke` (`--config phase2/smoke.yaml`, never run) |

```bash
P="python -m phase2.run"                      # --config phase2/config.yaml by default
# GPU, Sunday night: I1 (the judge needs OPENROUTER_API_KEY), then signals for the matched generations and `token_signals.also_types`
$P axis_generate axis_judge axis_acts axis axis_steer
$P token_signals                              # M_post, then M_base (--arm olmo_post|olmo_base for one)
$P base_logprob                               # optional: M_post's generations scored by M_base. Files written
                                              # before Mon 30 Nov 23:30 used a different tokenization: delete
                                              # data/phase2/token_signals_base/ and run it again
# CPU, whenever Phase 1 tables have been refreshed
$P check controls mem_probe source_vectors
```

Every stage skips what is already on disk; run the same command again after a stop.
Stages given together share the loaded model. I1 is frozen: `axis.primary_layer` is 38 in the config,
which is what `axis` chose; nothing needs re-running unless `axis_acts` is.

Conventions, which differ from section 3 or 5 in places:

- **Layers.** The 32B config has 64 blocks (d = 5120), not 40. `layer_fracs` gives
  layers 19, 26, 32, 38, 45. Layer ℓ is the output of block ℓ, 0-indexed, read by a
  hook on the block. Do not read `hidden_states` yourself: in the installed
  transformers its last entry is after the final norm, and it does not see steering.
- **Alignment.** In every per-token array, index t describes completion token t:
  `acts[:, t]` is the residual where token t is the input, `logprob[t]` and `entropy[t]`
  are about predicting token t (from the logits one position earlier).
- **`token_signals/<gen_id>.npz`** holds `ids`, `offsets`, `layers`, `acts` (L, T, d)
  float16, `logprob`, `entropy`. It stores activations, not `p_t`: project with
  `acts.projection(sig["acts"], axis["axis"])`, so the axis can change without a GPU.
  About 15 MB per generation.
- **`project(model, tok, prompt, completion, layers, chat=True, system=None, directions=None)`**
  takes `chat=False` for M_base or raw documents in place of an `arm` argument.
- **Probes** are cross-validated in 5 folds, with a bootstrap over the same groups. For
  the register probe (I4) a group is a prompt. For I3 it is `probes.event_groups`:
  events that share any source document or the same prompt, because overlapping spans
  of one generation are separate events and negatives come from sibling samples of the
  prompt. A split by first source document alone (`probes.doc_group`) puts the same
  tokens on both sides. `mem_probe.pt["n_docs"]` counts these groups.
- **Sampling.** `acts.generate` uses temperature 0.7, top-p 1.0 and `top_k=0`;
  transformers would otherwise sample from the top 50 tokens only.
- **Outputs** are under `data/phase2/`: `axis.pt`, `controls.pt`, `mem_probe.pt`,
  `source_vectors.pt`, `token_signals/`, `token_signals_base/` (no activations) and
  `axis/` (`responses.jsonl`, `scores.jsonl`, `acts/`, `steer.jsonl`,
  `steer_scores.jsonl`). `.pt` files hold `(L, d)` arrays in the order of their
  `layers` entry. `controls.pt["register"]` is `None` until both registers have at
  least 5 prompts with token signals. With `register.allow_unmatched: true` (the
  setting now) these may be unmatched generations, whose tokens may include undetected
  reproduction; that is currently the whole conversational class, so run
  `token_signals` again (it adds the 150 `also_types` generations) before `controls`.
