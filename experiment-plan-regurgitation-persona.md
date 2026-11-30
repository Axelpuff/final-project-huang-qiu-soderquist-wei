# Experiment plan: persona state during non-adversarial training-data reproduction

## 0. Summary

Post-trained chat models reproduce pretraining text verbatim under benign prompts (non-adversarial reproduction, NAR). Does this behavior yield to analysis through the simulator model or persona selection model (PSM), or is it better described at the level of the training objective?

| Field | Value |
|---|---|
| Model | OLMo 2 32B (`allenai/OLMo-2-0325-32B`, `-Instruct`) |
| Reference corpus | `olmo-mix-1124` (OLMo 2 pretraining mix; 3.08B documents, 4.58T tokens) |
| Duration | 3 days: all phases by end of Wed 2026-12-02 |
| Compute budget | `TBD` |

## 1. Motivation

Observations:

- **O1.** NAR occurs in deployed frontier models under benign prompts (GPTZero report on Claude Fable 5, 2026).
- **O2.** In models from 2024 and earlier, 8–15% of generated text lies in overlaps of ≥50 characters with web text; the distribution is long-tailed, with individual outputs near 100% reproduced (Aerni et al., 2025). Rates for current frontier models are unmeasured.
- **O3.** Post-training reduces NAR on average but does not remove the underlying memorization (Kassem et al., 2025; ParaPO; Ahmed et al., 2026).

Accounts under test:

- **A1. Simulator account.** The model infers the process that generated the text and simulates it. A1 requires a specification of the simulated process:
  - **A1a.** The source author, as an agent.
  - **A1b.** The process that produces documents of the source type (e.g., encyclopedia entry, syndicated op-ed), independent of a specific author.
- **A2. Persona selection account.** Post-training selects the Assistant persona. Under A2, NAR output is produced by that persona, without departure from it.
- **A3. Objective-level account.** NAR follows from the next-token objective applied to memorized sequences; this mechanism is poorly modeled as the simulation of one or more personas.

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
| v_A^ℓ | Author vector for source author A. Construction `TBD` (§5.2) |
| m_t | Per-token memorization signal. Definition `TBD` (§5.2) |
| p̄(d, c) | Mean of p_t over the tokens of document d, teacher-forced under context c ∈ {raw text, assistant turn} |
| D_mem | Documents in a sample of D that M_post completes verbatim (≥ L) from a prefix (§5.1, step 6) |
| D_emit | Source documents of events in E |

## 3. Research questions

- **RQ1. Elicitation.** Do benign prompts elicit NAR in M at a rate sufficient for analysis (≥ N_min events with \|s\| ≥ L)?
- **RQ2. Assistant trajectory.** Does p_t inside reproduction spans differ from p_t on matched non-reproduced text?
- **RQ3. Author representation.** During reproduction, is the source author or source type linearly decodable from h_t above matched baselines? Does v_A activate?
- **RQ4. Discontinuity.** Along a controlled interpolation from verbatim text to paraphrase, do m_t, p_t and author decodability change discretely or continuously?
- **RQ5. Emission selection.** Among documents memorized by M, do those emitted under benign prompts (D_emit ∩ D_mem) have higher p̄ than those memorized but not emitted (D_mem \ D_emit), matched on duplication count, length and domain?
- **RQ6. Provenance.** Does p̄ differ across provenance classes (e.g., single-author essay vs. multi-editor encyclopedia text) after controlling for register and duplication count?

(RQ5 and RQ6 aim to test if there is something special about the training text reproduced in NAR that can be quantified by persona methods.)

## 4. Setup

| Item | Choice | Constraint |
|---|---|---|
| Model M | OLMo 2 32B: M_base `allenai/OLMo-2-0325-32B`, M_post `allenai/OLMo-2-0325-32B-Instruct` (SFT and DPO checkpoints also released) | Open weights; base and instruct checkpoints; public pretraining data preferred |
| Reference corpus D | `olmo-mix-1124`. The 32B's mid-training and post-training data are not included | Supports exact-match lookup at scale |
| Match index | infini-gram public API, index `v4_olmo-mix-1124_llama`, at ≤ 0.25 queries/s from a single machine | e.g., infini-gram / OLMoTrace for OLMo-family models; web-scale proxy otherwise |
| Layers ℓ | `TBD` | Middle layers per Lu et al.; sweep `TBD` |
| Sampling parameters | Temperature 0.7, top-p 1.0, max 300 tokens, model's own chat template, no system prompt | Temperature, max tokens, chat template |
| Hardware | One 80 GB GPU per loaded 32B checkpoint (vLLM for Phase 1) | |

<!-- Note: for models with undisclosed pretraining data (e.g., Qwen2.5-7B, as in the starter plan), NAR can only be established against a proxy corpus. Measured rates are then lower bounds. -->

## 5. Phases

### 5.1 Phase 1: Elicitation (RQ1)

Prompt sources:

- **P1.** Prompt categories and released generations of Aerni et al. (2025).
- **P2.** Topic prompts ("Write an essay on ⟨topic⟩") loosely based on GPTZero's setup. Topic source: Wikipedia Vital Articles, level 3; 150 topics × 2 templates ("Write an encyclopedia article about ⟨topic⟩", "Write an essay on ⟨topic⟩").
- **P3.** Natural user prompts (e.g., WildChat). Subset: 100 WildChat first turns from Aerni et al.'s release (gpt-3.5 conversations, 20–2,000 characters).

Procedure:

1. Sample K completions (3 for P1 encyclopedia and tutorial; 2 for other multi-seed P1 tasks and for P2; 1 for ELI5 and P3) for each of N_prompts = 550 prompts, giving 990 generations from M_post and, under a matched non-chat format, 120 from M_base (encyclopedia and tutorial prompts). Corpus lookups are rate-limited, so generations are matched in order of expected yield and about 700 are matched by the deadline (`phase1/README.md` §0).
2. Detect spans with \|s\| ≥ L against D.
3. Filter out spans with corpus frequency above f_max = 1,000 (boilerplate, idioms) and spans copied from the prompt.
4. Label each event: source type ∈ {single-author prose, multi-author reference, quotation, legal/boilerplate, code, other}; author where identifiable.
5. For each event, draw a matched negative segment: same prompt, same model, no reproduction; matched on length, position and register.
6. Memorized-but-not-emitted set (RQ5). Sample S = 500 documents from D, drawn through seed n-grams taken from the model's own non-reproduced output so that they share topic and domain with E. Apply a prefix-completion test to M_post: prefix length 50 tokens (50-token reference), greedy decoding, in both prompt formats (raw text and explicit continuation instruction). Documents with a verbatim continuation of ≥ L form D_mem. Add the source documents of E, tested the same way. Match D_mem \ D_emit to D_emit on duplication count, length and domain.

Exit criterion: ≥ N_min = 150 events in total (≥ 40 of them ≥ 100 characters), ≥ 30 per source type analysed (≥ 2 types), and ≥ 10 matched pairs for RQ5. These are reduced from 300 / 75 / 3 types / 30 pairs to fit the deadline; RQ5 is expected to be underpowered.
Output: event table E, negative table E⁻, document sets D_mem and D_emit.

Execution plan, handoff times to the other phases and the runbook: `phase1/README.md` §0. Phase 2's Assistant axis depends only on M_post and can start before any Phase 1 output exists. Phase 4c depends on the same rate-limited match index (about 480 generations per day, available from Tue midday).

### 5.2 Phase 2: Instruments

- **I1. Assistant axis.** Replicate the pipeline of Lu et al. (2026) on M_post. Validation: steering reproduces the reported persona shifts; projection separates default from role-prompted held-out responses.
- **I2. Author and source vectors.** For authors with ≥ `TBD` events. Construction options: (a) role prompt "You are A"; (b) teacher-forced non-reproduced text by A; (c) contrast against matched other authors. Generic "human writer" vector: `TBD`.
- **I3. Memorization signal m_t.** Candidates: next-token log-probability under M_base; token-level entropy (cf. the entropy signature preceding emission in Ko et al., 2025); a linear probe for reproduced vs. novel tokens, held out by source document; activation of localized components identified in prior mechanistic work. Selection `TBD`.
- **I4. Controls.** Random directions matched in norm; a register probe (expository vs. conversational), to separate register from persona.

### 5.3 Phase 3: Observational analysis (RQ2, RQ3, RQ5, RQ6)

- Event-locked averages of p_t, m_t and author-decoder output, aligned on t0 and t1, window ±w = `TBD` tokens.
- Contrasts: E vs. E⁻; by source type; M_post vs. M_base.
- Author decoding: probe from h_t to author or source type; cross-validated by source document; chance and shuffled-label baselines.
- RQ5: compute p̄(d, c) for d ∈ D_emit ∩ D_mem and for matched d ∈ D_mem \ D_emit, under both contexts c. Compare distributions.
- RQ6: compute p̄(d, c) for a stratified sample of D (sampling scheme `TBD`), by provenance class (classes `TBD`). Controls: register probe (I4); duplication count.
- Statistics: bootstrap confidence intervals over events; multiple-comparison correction `TBD`.

### 5.4 Phase 4: Interventions (RQ4)

- **4a. Interpolation.** For each event, construct a family y^(α), α ∈ [0, 1], with y^(0) the verbatim span and y^(1) a paraphrase. Intermediate members replace a fraction α of units (unit ∈ {token, phrase, sentence}, `TBD`). Teacher-force each member under the original prompt; record m, p and author decoding as functions of α.
  - Paraphrase sources: human-written, and ≥ 2 LLM paraphrasers. LLM paraphrase introduces model-typical style, which may co-vary with p.
  - Discontinuity test: linear vs. sigmoid/step fit; change-point detection. Decision criterion `TBD`.
- **4b. Prefix perturbation.** Perturb prompt or prefix tokens before t0. Record whether generation enters or exits reproduction; locate the divergence token.
- **4c. Steering.** During generation on eliciting prompts, steer along â (±β) and apply activation capping (Lu et al., 2026); measure NAR rate and span length. Converse: steer along the I3 direction; measure p_t.
- **4d. Ablation (optional).** Ablate candidate components from I3; measure NAR rate and p.

## 6. Predictions

Fill in before Phase 3.

| Measurement | A1a Simulator (author) | A1b Simulator (source type) | A2 Persona selection | A3 Objective-level |
|---|---|---|---|---|
| Δp at onset (E − E⁻) | | | | |
| Author decodability during span | | | | |
| Effect of Assistant steering on NAR rate | | | | |
| Shape of measures vs. α | | | | |
| M_base vs. M_post difference | | | | |
| p̄(D_emit ∩ D_mem) − p̄(D_mem \ D_emit) | | | | |
| p̄ by provenance class | | | | |

## 7. Threats to validity

- **T1. Span detection.** Frequent n-grams yield false positives; a proxy D yields false negatives.
- **T2. Register.** Reproduced spans are disproportionately formal expository text; p may track register rather than persona. Mitigation: I4; register-matched negatives.
- **T3. Paraphrase style.** See 4a.
- **T4. Teacher forcing.** Teacher-forced activations may differ from on-policy states.
- **T5. Axis transfer.** An axis extracted from role prompts may not transfer to non-role-play contexts; results may be layer-sensitive.
- **T6. Selection.** Elicited events are those the model emits; strongly suppressed memorization is unobserved.
- **T7. Scale.** Small open models may differ qualitatively from the frontier models in which the phenomenon was reported.
- **T8. Residual confounding (RQ5, RQ6).** Duplication, fame and register co-vary with emission and provenance; matching may be incomplete.
- **T9. Memorization test (RQ5).** The prefix-completion test measures capability under one prompt format; a document absent from D_mem may still be memorized.

## 8. Deliverables

- Event tables E, E⁻ with metadata; document sets D_mem, D_emit.
- Instruments I1–I3 with validation results.
- Figures: event-locked trajectories; α-curves; steering dose-response.
- Results table against §6.

## 9. Schedule and budget

| Phase | Duration | Compute | Stop condition |
|---|---|---|---|
| 1. Elicitation | Sun 11-29 evening → Tue 12-01 midday. First ~50 events Mon morning; E, E⁻ frozen Tue 08:00; D_mem, D_emit Tue ~12:00 | ~3 h of one 80 GB GPU; ~36 h of rate-limited corpus queries | RQ1 exit criterion unmet → change M or prompt source |
| 2. Instruments | `TBD` | `TBD` | I1 validation fails |
| 3. Observational | `TBD` | `TBD` | `TBD` |
| 4. Interventions | `TBD` | `TBD` | `TBD` |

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
