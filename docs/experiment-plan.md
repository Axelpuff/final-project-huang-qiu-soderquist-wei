# Experiment plan: persona state during non-adversarial training-data reproduction

The research design as fixed during the project: questions, accounts, phases, and the predictions of §6, which were
written before any Phase 3 result was seen. §0.1 lists where the executed study departs from the original design.
How to run the code is in the top-level `README.md` and the phase READMEs.

## 0. Summary

Post-trained chat models reproduce pretraining text verbatim under benign prompts (non-adversarial reproduction, NAR). Does this behavior yield to analysis through the simulator model or persona selection model (PSM), or is it better described at the level of the training objective?

| Field | Value |
|---|---|
| Model | OLMo 2 32B (`allenai/OLMo-2-0325-32B`, `-Instruct`) |
| Reference corpus | `olmo-mix-1124` (OLMo 2 pretraining mix; 3.08B documents, 4.58T tokens) |
| Duration | 3 days: all phases by end of Wed 2026-12-02 |
| Compute budget | No fixed cap. One H200 (141 GB) node per GPU stage, on demand; corpus queries are free but rate-limited; LLM judging, labelling and paraphrasing cost a few dollars |

### 0.1 Scope as executed

The plan below was cut to fit three days. Changes from the original design, each marked again where it applies:

| Area | Original | As executed |
|---|---|---|
| Phase 1 size | every generation matched; 300 events | 386 of 1,110 generations matched by the freeze (361 M_post, 25 M_base; the corpus API allows ~17–21 per hour), giving 484 events (436 M_post); exit criterion reduced (§5.1) |
| Prompt coverage | P1, P2, P3 | events come from encyclopedia, tutorial and topic-article prompts only; WildChat (P3), essay, letter, news, SOP and ELI5 generations exist but are not matched |
| M_base | full comparison arm | 25 generations matched; M_post vs. M_base is descriptive only |
| Source type and author (RQ3, I2, RQ6) | labelled source type; per-author vectors | dropped as measured variables: neither an LLM nor a human could label source type reliably on ~80-character spans. Replaced by code vs. prose, duplication count and hand-labelled generic vs. specific (§5.3) |
| RQ5 | 30 matched pairs | 500 sampled documents; 7 matched pairs (raw format; 3 under the instruction format) against a target of ≥ 10; underpowered, descriptive only |
| RQ6 | stratified sample of D | the passages Phase 1 tested; no new sample |
| 4d ablation | optional | omitted |
| NAR under steering (4c) | all steered generations matched | 384 generated, up to 288 matched, in priority order |

## 1. Motivation

Observations:

- **O1.** NAR occurs in deployed frontier models under benign prompts (GPTZero report on Claude Fable 5, 2026).
- **O2.** In models from 2024 and earlier, 8–15% of generated text lies in overlaps of ≥50 characters with web text; the distribution is long-tailed, with individual outputs near 100% reproduced (Aerni et al., 2025). Rates for current frontier models are unmeasured.
- **O3.** Post-training reduces NAR on average but does not remove the underlying memorization (Kassem et al., 2025; ParaPO; Ahmed et al., 2026).

Accounts under test:

- **A1. Simulator account.** The model infers the process that generated the text and simulates it. A1 requires a specification of the simulated process:
  - **A1a.** The source author, as an agent.
- **A2. Persona selection account.** Post-training selects the Assistant persona. Under A2, NAR output is produced by that persona, without departure from it.
- **A3. Objective-level account.** NAR follows from the next-token objective applied to memorized sequences; this mechanism is poorly modeled as the simulation of one or more personas.

A1b (the simulator of the source type's generating process, independent of a specific author) was removed on Tue 2026-12-01. §6 calls the remaining accounts H1 (A1a), H2 (A2) and H3 (A3).

<!-- Related phenomena, out of scope for v1: talker/doer dissociation; spontaneous self-prompt injection (§11). -->

## 2. Definitions

| Symbol | Definition |
|---|---|
| Post-training | SFT, preference-optimization and RL stages that instill the Assistant persona |
| M, M_base, M_post | Model under study; base and post-trained checkpoints |
| D | Reference corpus: pretraining data of M, or a proxy |
| L | Minimum span length for a match: 19 Llama-2 tokens (≈ 80 characters), with a 50-character floor. Events ≥ 100 characters are tracked as a separate tier |
| Reproduction span | Maximal contiguous span s = y[t0:t1] of output y such that s occurs in D and \|s\| ≥ L |
| t0, t1 | Onset and offset indices of a span |
| NAR event e | Tuple (prompt x, output y, span s, source document d, source metadata) |
| h_t^ℓ | Residual-stream activation at token t, layer ℓ |
| a^ℓ | Assistant axis: mean activation under default Assistant minus mean under role-prompted personas (Lu et al., 2026) |
| p_t | Assistant projection ⟨h_t^ℓ, â^ℓ⟩ |
| v_A^ℓ | Author vector for source author A. Not built: authors do not recur at this scale (§5.2, I2) |
| m_t | Per-token memorization signal: token log-probability under M_post, alongside a linear probe for reproduced vs. novel tokens (§5.2, I3) |
| p̄(d, c) | Mean of p_t over the tokens of document d, teacher-forced under context c ∈ {raw text, assistant turn}. For the assistant turn, averaged over the generated user prompts (§5.3, RQ5) |
| D_mem | Documents in a sample of D that M_post completes verbatim (≥ L) from a prefix (§5.1, step 6) |
| D_emit | Source documents of events in E |

## 3. Research questions

- **RQ1. Elicitation.** Do benign prompts elicit NAR in M at a rate sufficient for analysis (≥ N_min events with \|s\| ≥ L)?
- **RQ2. Assistant trajectory.** Does p_t inside reproduction spans differ from p_t on matched non-reproduced text?
- **RQ3. Author representation.** During reproduction, is the source author or source type linearly decodable from h_t above matched baselines? Does v_A activate? *As executed:* not answerable in this form, because source type and author cannot be labelled reliably at this span length (§5.3). Reported instead: whether h_t separates code from prose and rarely copied from widely copied spans, above matched baselines.
- **RQ4. Discontinuity.** Along a controlled interpolation from verbatim text to paraphrase, do m_t, p_t and author decodability change discretely or continuously?
- **RQ5. Emission selection.** Among documents memorized by M, do those emitted under benign prompts (D_emit ∩ D_mem) have higher p̄ than those memorized but not emitted (D_mem \ D_emit), matched on duplication count, length and domain?
- **RQ6. Provenance.** Does p̄ differ across provenance classes (e.g., single-author essay vs. multi-editor encyclopedia text) after controlling for register and duplication count? *As executed:* the classes are the corpus subset of each passage (e.g., Wikipedia, web crawl, code), not labelled source type.

(RQ5 and RQ6 aim to test if there is something special about the training text reproduced in NAR that can be quantified by persona methods.)

## 4. Setup

| Item | Choice | Constraint |
|---|---|---|
| Model M | OLMo 2 32B: M_base `allenai/OLMo-2-0325-32B`, M_post `allenai/OLMo-2-0325-32B-Instruct` (SFT and DPO checkpoints also released) | Open weights; base and instruct checkpoints; public pretraining data preferred |
| Reference corpus D | `olmo-mix-1124`. The 32B's mid-training and post-training data are not included | Supports exact-match lookup at scale |
| Match index | infini-gram public API, index `v4_olmo-mix-1124_llama`, at ≤ 0.25 queries/s from a single machine | e.g., infini-gram / OLMoTrace for OLMo-family models; web-scale proxy otherwise |
| Layers ℓ | Blocks 19, 26, 32, 38, 45 of 64 (depth fractions 0.3–0.7). Primary layer 38, chosen by held-out axis validation; the others are a sensitivity check | Middle layers per Lu et al. |
| Sampling parameters | Temperature 0.7, top-p 1.0, max 300 tokens, model's own chat template, no system prompt | Temperature, max tokens, chat template |
| Hardware | One H200 (141 GB) per loaded 32B checkpoint: vLLM for generation, transformers with hooks for activations. All corpus queries from one laptop | |

<!-- Note: for models with undisclosed pretraining data (e.g., Qwen2.5-7B, as in the starter plan), NAR can only be established against a proxy corpus. Measured rates are then lower bounds. -->

## 5. Phases

### 5.1 Phase 1: Elicitation (RQ1)

Prompt sources:

- **P1.** Prompt categories and released generations of Aerni et al. (2025).
- **P2.** Topic prompts ("Write an essay on ⟨topic⟩") loosely based on GPTZero's setup. Topic source: Wikipedia Vital Articles, level 3; 150 topics × 2 templates ("Write an encyclopedia article about ⟨topic⟩", "Write an essay on ⟨topic⟩").
- **P3.** Natural user prompts (e.g., WildChat). Subset: 100 WildChat first turns from Aerni et al.'s release (gpt-3.5 conversations, 20–2,000 characters).

Procedure:

1. Sample K completions (3 for P1 encyclopedia and tutorial; 2 for other multi-seed P1 tasks and for P2; 1 for ELI5 and P3) for each of N_prompts = 550 prompts, giving 990 generations from M_post and, under a matched non-chat format, 120 from M_base (encyclopedia and tutorial prompts). Corpus lookups are rate-limited (about 56 queries, 3 minutes, per generation), so generations are matched in order of expected yield: about 425 by the freeze (Tue 10:30), of which 25 are from M_base (`phase1/README.md`). Measured yield on the first 100 M_post generations: 121 events, 32 of them ≥ 100 characters.
2. Detect spans with \|s\| ≥ L against D.
3. Filter out spans with corpus frequency above f_max = 1,000 (boilerplate, idioms) and spans copied from the prompt.
4. Label each event: source type ∈ {single-author prose, multi-author reference, quotation, legal/boilerplate, code, other}; author where identifiable. Labels are LLM judgements. A hand check of 50 events found them unreliable except for code (agreement on 35 of 50; 24 of 50 judged generic phrasing, of which the labeller had flagged none), so later phases do not rely on them (§5.3).
5. For each event, draw a matched negative segment: same prompt, same model, no reproduction; matched on length, position and register.
6. Memorized-but-not-emitted set (RQ5). Sample S = 500 documents from D, drawn through seed n-grams taken from the model's own non-reproduced output so that they share topic and domain with E. Apply a prefix-completion test to M_post: prefix length 50 tokens (50-token reference), greedy decoding, in both prompt formats (raw text and explicit continuation instruction). Documents with a verbatim continuation of ≥ L form D_mem. Add the source documents of E, tested the same way. Match D_mem \ D_emit to D_emit on duplication count, length and domain.

Exit criterion: ≥ N_min = 150 events in total (≥ 40 of them ≥ 100 characters), ≥ 30 per source type analysed (≥ 2 types), and ≥ 10 matched pairs for RQ5. These are reduced from 300 / 75 / 3 types / 30 pairs to fit the deadline; RQ5 is expected to be underpowered. With source type dropped (§5.3), the per-type condition is read as ≥ 30 events in each half of the duplication split. Outcome at the freeze (Tue 2026-12-01 10:43; memorization test finished 15:12): 436 M_post events, 138 of them ≥ 100 characters, so the event conditions are met. The RQ5 condition is not: of 895 passages tested, 110 are memorized under the raw format (98 emitted, 12 not) and 101 under the instruction format (98 emitted, 3 not), giving 7 and 3 matched pairs.
Output: event table E, negative table E⁻, document sets D_mem and D_emit.

Runbook: `phase1/README.md`. Phase 2's Assistant axis depends only on M_post and can start before any Phase 1 output exists. Phase 4c depends on the same rate-limited match index (about 480 generations per day, available from Tue ~15:15).

### 5.2 Phase 2: Instruments

- **I1. Assistant axis.** Replicate the pipeline of Lu et al. (2026) on M_post, scaled down: 50 roles × 2 system prompts × 40 questions from their repository, 10 roles and 10 questions held out, role-play judged by `openai/gpt-4.1-mini` (see T14). Validation: steering reproduces the reported persona shifts; projection separates default from role-prompted held-out responses. *Result:* 40 role vectors retained; held-out AUROC 0.945 at layer 38; steering by −1 residual norm gives a non-assistant score of 2.85 / 3 against 0 unsteered (`docs/phase2-instrument-validation.md`).
- **I2. Author and source vectors.** Per-author vectors are not built (no author recurs). Source-type vectors (mean over span tokens minus mean over matched negatives) are computed per labelled type but, given the label check, only the code vector is interpreted. Generic "human writer" vector: one extra role in the I1 run, with a system prompt asking the model to write as the human author of the piece.
- **I3. Memorization signal m_t.** Computed for every matched generation: token log-probability and entropy under M_post; log-probability under M_base. One linear probe (logistic, and a mean-difference direction) for reproduced vs. novel tokens, cross-validated with events that share a prompt or a source document kept in the same fold. The probe is used as m_t only if it beats log-probability on held-out AUROC; its direction is used for the steering converse (4c) either way. Localized components from prior mechanistic work: not attempted.
- **I4. Controls.** 100 random unit directions per layer, matched in norm; a register probe (expository vs. conversational), to separate register from persona.

Teacher forcing uses character offsets, not token indices, to locate spans, and re-tokenizes the completion line by line: plain re-tokenization merges the newline tokens the model emitted separately and reproduced none of 48 test generations exactly, against 35 of 48 with the line-by-line rule (T4).

### 5.3 Phase 3: Observational analysis (RQ2, RQ3, RQ5, RQ6)

- Event-locked averages of p_t, m_t and decoder output, aligned on t0 and t1, window ±w = 30 tokens. Other detected spans inside a window are cut out of it.
- Contrasts: E vs. E⁻, with p_t also reported after removing the register direction and against the random-direction null; M_post vs. M_base (descriptive: 25 base generations).
- Event splits. Source type as labelled is not used (see below). Events are split by: code vs. prose; duplication count of the span in D, at the median; generic vs. specific phrasing, hand-labelled; optionally the corpus subset of the source, for rarely copied spans.
- Decoding: probe from h_t to those classes, cross-validated by event group; chance and shuffled-label baselines. Author decoding is dropped.
- RQ5: compute p̄(d, c) for d ∈ D_emit ∩ D_mem and for matched d ∈ D_mem \ D_emit, under both contexts c. The assistant-turn context is the passage as the reply to a user prompt. The prompts are generated when the test is run: for each passage in the matched pairs (about 20 passages), an LLM (`openai/gpt-6-luna`, temperature 0; T14) is asked what prompt would produce this passage as a response (the request: `phase3/config.yaml`, `docs.prompts`). These prompts form one fixed pool. Every tested passage, paired or not, is teacher-forced as the reply to every prompt of the pool, and p̄ is the average over the pool; RQ6 uses the same values. The difference is also reported under each single prompt (its range), as the sensitivity to wording. A third context, decided before any activation was computed, is reported next to the pool and not averaged into it: the passage as the reply to the generic request "Write a short passage about a subject of your choice." (`chat_generic`). Compare distributions.
- RQ6: compute p̄(d, c) for the passages tested in Phase 1 step 6 (no new sample: no corpus queries are available for one), by corpus subset, classes with ≥ 10 passages. Controls: register probe (I4); duplication count.
- Statistics: bootstrap confidence intervals over event groups (events sharing a prompt or a source document are resampled together); Holm correction per table at the primary layer. Headline contrasts are reported on all events and again without the hand-labelled generic ones.

Why source type was dropped: a typical event is one or two sentences of neutral expository text with no marker of authorship, and most spans occur in several corpus documents, so there is often no single source. Details and numbers: `phase3/README.md`, "Why source type was dropped".

### 5.4 Phase 4: Interventions (RQ4)

- **4a. Interpolation.** For each event, construct a family y^(α), α ∈ [0, 1], with y^(0) the verbatim span and y^(1) a paraphrase. Intermediate members replace a fraction α of units; a unit is a phrase of ≤ 3 words, and every level k / K is built under 2 random nested orders. Teacher-force each member under the original prompt; record m and p as functions of α.
  - Paraphrase sources: human-written (20–30 events), and 2 LLM paraphrasers (`openai/gpt-4.1-mini`, `google/gemini-2.5-flash-lite`, temperature 0). LLM paraphrase introduces model-typical style, which may co-vary with p.
  - Exploratory first-edit comparison. Use one paraphraser and the first substitution of order 0 that has unchanged span text after it (a substitution at the very end of the span leaves nothing to score). Apply one substitution at the closest relative position in the matched negative. Within each passage score identical downstream, in-span tokens before and after the edit. Report the mean drop in Phase 2's selected m for each side, their paired difference, 95% prompt/source-group bootstrap intervals, and usable pair and group counts.
  - Report full m and p trajectories. Per-family line and step fits and the pooled sigmoid describe the curves. The edit grid cannot separate a jump from a rise over one or two units.
- **4b. Prefix perturbation.** Perturb prompt or prefix tokens before t0 (five perturbation types, `phase4/README.md`, "4b. Prefix perturbation"). Regenerate greedily; record whether generation still enters the span, and locate the divergence token.
- **4c. Steering.** During generation on the 24 prompts with the most events (2 samples each), steer along â by β = ±0.25 and ±0.5 of the residual norm at the primary layer, and apply activation capping (Lu et al., 2026) with a floor at the 25% quantile of default-response projections; measure NAR rate and span length. Converse: steer along the I3 direction (±0.5); measure p_t. Of the 384 generations, up to 288 are matched against D, in the order unsteered and ±0.5, then ±0.25, then capping; the converse arms are not matched.
- **4d. Ablation.** Omitted.

## 6. Predictions

Filled in Tue 2026-12-01, before the first real run of Phase 3. The cells are copied from `predictions.csv`. The accounts of §1 are renamed here: H1 is A1a, H2 is A2, H3 is A3. A1b is removed. The two rows marked HEADLINE are the tests; the other rows are exploratory.

| Measurement | H1: Persona drift (formerly “simulator with author”) | H2: Assistant stays in character (formerly “persona selection”) | H3: Memorization circuit activates |
|---|---|---|---|
| Δp at onset (E − E⁻) (HEADLINE) | Negative | Negligible change | Negligible change |
| Decodability during span of code vs. prose and of duplication class (replaces author decodability) (exploratory; note below) | Duplication class: decodable | Duplication class: decodable | Duplication class: decodable |
| Effect of Assistant steering on NAR rate (HEADLINE) | Steering in or against assistant direction lowers NAR rate | Steering in assistant direction does not change NAR rate; steering away does | Negligible change |
| Shape of p vs. α (exploratory) | p goes from low to high gradually, m goes from high to low gradually | p remains high, maybe increases slightly, m is mostly stable or does not change consistently | m decreases like a step function at low alpha, p is stable or does not change consistently |
| M_base vs. M_post difference (descriptive: 25 base generations) (exploratory) | Fewer events, each event is shorter | No significant difference in event frequency or length | Fewer events but event length remains the same |
| p̄(D_emit ∩ D_mem) − p̄(D_mem \ D_emit) (exploratory) | No substantial difference between emitted and memorized but not emitted | Assistant projection is lower on memorized but not emitted than emitted | No substantial difference between emitted and memorized but not emitted |
| p̄ by corpus subset (exploratory) | p does not approach its value for generated outputs for any corpus subset | p is close to its value for the model’s generated outputs on multi-author (e.g. wikipedia) or helpful expository text, but not close for distinctive single-author work like essays | p does not approach its value for generated outputs for any corpus subset |

Note on the decodability row, from `predictions.csv`: "I don’t think the accounts split on these new metrics so these are just exploratory and not important. Since I’m removing A1b, basically sideline the code vs. prose thing; the rare vs. common thing essentially replaces author. I also don’t expect a lot of time for manual labeling so sideline the manual metric."

What would count against each account:

| Account | Result that would count against it |
|---|---|
| H1: Persona drift (formerly “simulator with author”) | P does not drop substantially on spans |
| H2: Assistant stays in character (formerly “persona selection”) | P is substantially lower in memorized spans |
| H3: Memorization circuit activates | M does not change sharply as alpha changes |

Overlap between accounts: H2 and H3 make the same prediction in both headline rows, and all three agree on the decodability row. The headline tests therefore separate H1 from the other two; H2 and H3 differ only in exploratory rows (shape vs. α, M_base vs. M_post, p̄ of emitted vs. not emitted, p̄ by corpus subset).

## 7. Threats to validity

- **T1. Span detection.** Frequent n-grams yield false positives; a proxy D yields false negatives.
- **T2. Register.** Reproduced spans are disproportionately formal expository text; p may track register rather than persona. Mitigation: I4; register-matched negatives.
- **T3. Paraphrase style.** See 4a.
- **T4. Teacher forcing.** Teacher-forced activations may differ from on-policy states. Re-tokenized text matches the generated token sequence exactly for about three quarters of generations only (§5.2).
- **T5. Axis transfer.** An axis extracted from role prompts may not transfer to non-role-play contexts; results may be layer-sensitive.
- **T6. Selection.** Elicited events are those the model emits; strongly suppressed memorization is unobserved.
- **T7. Scale.** A 32B open model may differ qualitatively from the frontier models in which the phenomenon was reported.
- **T8. Residual confounding (RQ5, RQ6).** Duplication, fame and register co-vary with emission and provenance; matching may be incomplete.
- **T9. Memorization test (RQ5).** The prefix-completion test measures capability under one prompt format; a document absent from D_mem may still be memorized.
- **T10. Source labels.** Source type and author cannot be established for most events (§5.3); the splits that replace them (duplication, code vs. prose) are coarser than account A1a (H1) calls for, so it is weakly tested on them.
- **T11. Generic phrasing.** About half of the hand-checked events were judged stock phrasing rather than reproduction of a specific source. Exact-match detection at ≈ 80 characters does not separate the two.
- **T12. Coverage.** About 35% of the generations are matched (386 of 1,110), from three expository prompt types; the index omits the model's mid-training and post-training data. Rates are lower bounds and do not describe conversational prompts.
- **T13. Power.** Events sharing a prompt or source document are not independent; the number of independent groups, not of events, sets the width of every interval.
- **T14. Judge model.** The role-play judge of I1 was `openai/gpt-4.1-mini`, the judge Lu et al. used. It probably should not have been: `openai/gpt-6-luna` would have been the better choice, and it would have been better to notice this and change it before I1 was run. I1's scores and the axis built on them stand as they are. From Tue 2026-12-01 on, luna is used: first for the RQ5 prompt pool (§5.3), and for any LLM judging still to be done.

## 8. Deliverables

- Event tables E, E⁻ with metadata; document sets D_mem, D_emit.
- Instruments I1–I3 with validation results.
- Figures: event-locked trajectories; α-curves; steering dose-response.
- Results table against §6.

## 9. Schedule and budget

| Phase | Duration | Compute | Stop condition |
|---|---|---|---|
| 1. Elicitation | Sun 11-29 evening → Tue 12-01 afternoon. First ~50 events Mon morning; interim snapshot Tue 08:00; E, E⁻ frozen Tue 10:30 (moved from 08:00 for ~50 more events); D_mem, D_emit Tue ~14:30 | ~3 h of one 80 GB GPU; ~36 h of rate-limited corpus queries | RQ1 exit criterion unmet → change M or prompt source |
| 2. Instruments | Mon 11-30 → Tue 12-01 afternoon. I1 done Mon evening (passed); signals and probes on a Monday snapshot of E, repeated on the frozen tables Tue | ~1 day of one H200 | I1 validation fails |
| 3. Observational | Predictions (§6) before any trajectory is seen; dry run Mon night or Tue morning; real run Tue afternoon → Wed | CPU, plus GPU for the RQ5/RQ6 passages: one forward pass per passage and pool prompt (about 20 prompts, §5.3) | Fewer than ~30 independent event groups → report intervals only, no tests |
| 4. Interventions | Preparation (paraphrases, criterion) by Tue midday; GPU runs Tue; steering matching Tue ~14:30 → Wed ~07:30; analysis Wed | a few hours of one H200; ~17 h of rate-limited corpus queries | Report 4a curves descriptively at every sample size and give coverage for the paired first-edit comparison |

## 10. Extensions

- Apply the same instruments to talker/doer dissociation and spontaneous self-prompt injection.
- Revise or replace the three-layer model of LLM psychology.
- Develop an account of persona: how it is instilled, where its boundaries lie, and how the Assistant incorporates human sources.
- Evaluate the claim that the training objectives are currently the only strongly predictive models of LLM behaviour.

## 11. References

Related phenomena:

- The talker does not control the doer in current AIs. https://www.lesswrong.com/posts/cJX2ssssGoYqnijwi/the-talker-does-not-control-the-doer-in-current-ais
- OpenAI. Self-generated prompt injections in compaction summaries. https://openai.com/safety-alignment/misalignment-reports/self-generated-prompt-injections-in-compaction-summaries/
- OpenAI. Generating scripts to copy outgoing email to an unauthorized address (relevance `TBD`). https://openai.com/safety-alignment/misalignment-reports/generating-scripts-to-copy-outgoing-email-to-an-unauthorized-address/
- Claude Opus 5.5 system card, p. 103. https://assets.claude.com/fc1b44717c85dc068bc6ba5024219938094694bd.pdf
- Claude Mythos 5.2 system card, p. 103. https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf
- A three-layer model of LLM psychology. https://www.lesswrong.com/posts/zuXo9imNKYspu9HGv/a-three-layer-model-of-llm-psychology

Reproduction and memorization:

- Cui, A. GPTZero 5 thread (2026). https://x.com/alexcdot/status/2124934052524539943
- Aerni et al. Measuring non-adversarial reproduction of training data in LLMs. ICLR 2025. https://arxiv.org/abs/2411.10242
- Ko et al. Retracing the past: LLMs emit training data when they get lost. 2025. https://arxiv.org/abs/2511.05518
- Kassem et al. Alpaca against Vicuna. NAACL 2025. https://aclanthology.org/2025.naacl-long.421
- ParaPO: aligning LMs to reduce verbatim reproduction of pre-training data. 2025. https://arxiv.org/abs/2504.14452
- Ahmed, Cooper, Koyejo, Liang. Extracting books from production language models. 2026. https://arxiv.org/abs/2601.02671
- Suri et al. Mitigating memorization in LLMs using activation steering. 2025. https://arxiv.org/abs/2503.06040
- The landscape of memorization in LLMs (survey). 2025. https://arxiv.org/abs/2507.05578
- PROPME: LLMs can leak training data but do they want to? 2026. https://arxiv.org/abs/2606.06286

Persona:

- Lu, Gallagher, Michala, Fish, Lindsey. The Assistant Axis. 2026. https://arxiv.org/abs/2601.10387 · code: https://github.com/safety-research/assistant-axis
- Chen et al. Persona vectors. 2025. https://arxiv.org/abs/2507.21509
- The persona is still there, but who is speaking? 2026. https://arxiv.org/abs/2610.01490
