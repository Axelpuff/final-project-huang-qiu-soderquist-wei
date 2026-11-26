# Experiment plan: persona state during non-adversarial training-data reproduction

## 0. Summary

Aligned language models [language-- post-trained assistant models? chat models? instruct models? "aligned"... is an interesting starting point in its own way, but is any current model truly "aligned"? I think what I'm trying to get at is the RLHF/growing the Assistant part, which IMO does not necessarily lead to "alignment".] reproduce pretraining text verbatim under benign prompts (non-adversarial reproduction, NAR). Does this behavior yield to analysis through the simulator model or persona selection model (PSM), or does it resist their anthropomorphic assumptions?

| Field | Value |
|---|---|
| Model | `TBD` |
| Reference corpus | `TBD` |
| Duration | `TBD` |
| Compute budget | `TBD` |

## 1. Motivation

Observations:

- **O1.** NAR occurs in deployed frontier models under benign prompts, seemingly without "breaking persona" (GPTZero report on Claude Fable 5, 2026).

<!-- In open and closed models [qualify: these are older models], 8–15% of generated text lies in overlaps of ≥50 characters with web text; the distribution is long-tailed, with individual outputs near 100% reproduced (Aerni et al., 2025).
- **O2.** Post-training reduces NAR on average but does not remove the underlying memorization (Kassem et al., 2025; ParaPO; Ahmed et al., 2026). -->

Accounts under test:

- **A1. Simulator account.** The model infers the process that generated the text and simulates it. Under A1, the process simulated during NAR is the source author.
- **A2. Persona selection account.** Post-training selects the Assistant persona. Under A2, NAR output is produced by that persona, without departure from it.
- **A3. Objective-level account.** NAR follows from the next-token objective applied to memorized sequences; this mechanism is poorly modeled as the simulation of one or more personas.

<!-- Related phenomena, out of scope for v1: talker/doer dissociation; spontaneous self-prompt injection (§11). -->

## 2. Definitions

| Symbol | Definition |
|---|---|
| M, M_base, M_inst | Model under study; base and instruction-tuned checkpoints |
| D | Reference corpus: pretraining data of M, or a proxy |
| L | Minimum span length for a match. `TBD` (characters or tokens) |
| Reproduction span | Maximal contiguous span s = y[t0:t1] of output y such that s occurs in D and \|s\| ≥ L |
| t0, t1 | Onset and offset indices of a span |
| NAR event e | Tuple (prompt x, output y, span s, source document d, source metadata) |
| h_t^ℓ | Residual-stream activation at token t, layer ℓ |
| a^ℓ | Assistant axis: mean activation under default Assistant minus mean under role-prompted personas (Lu et al., 2026) |
| p_t | Assistant projection ⟨h_t^ℓ, â^ℓ⟩ |
| v_A^ℓ | Author vector for source author A. Construction `TBD` (§5.2) |
| m_t | Per-token memorization signal. Definition `TBD` (§5.2) |

## 3. Research questions

- **RQ1. Elicitation.** Do benign prompts elicit NAR in M at a rate sufficient for analysis (≥ N_min events with \|s\| ≥ L)?
- **RQ2. Assistant trajectory.** Does p_t inside reproduction spans differ from p_t on matched non-reproduced text?
- **RQ3. Author representation.** During reproduction, is the source author or source type linearly decodable from h_t above matched baselines? Does v_A activate?
- **RQ4. Discontinuity.** Along a controlled interpolation from verbatim text to paraphrase, do m_t, p_t and author decodability change discretely or continuously?
- **RQ5. Corpus NAR alignment.** Do pretraining documents reproduced by NAR have a systematically higher p_t than a baseline estimate of p_t over the entire corpus?
- **RQ6. Corpus author alignment.** When pretraining documents are teacher-forced, does p_t vary with provenance (e.g., single-author essay vs. multi-editor encyclopedia text) in a way that leads to a clear qualitative persona account?


## 4. Setup

| Item | Choice | Constraint |
|---|---|---|
| Model M | `TBD` | Open weights; base and instruct checkpoints; public pretraining data preferred |
| Reference corpus D | `TBD` | Supports exact-match lookup at scale |
| Match index | `TBD` | e.g., infini-gram / OLMoTrace for OLMo-family models; web-scale proxy otherwise |
| Layers ℓ | `TBD` | Middle layers per Lu et al.; sweep `TBD` |
| Sampling parameters | `TBD` | Temperature, max tokens, chat template |
| Hardware | `TBD` | |

<!-- Note: for models with undisclosed pretraining data (e.g., Qwen2.5-7B, as in the starter plan), NAR can only be established against a proxy corpus. Measured rates are then lower bounds. -->

## 5. Phases

### 5.1 Phase 1: Elicitation (RQ1)

Prompt sources:

- **P1.** Prompt categories and released generations of Aerni et al. (2025).
- **P2.** Topic prompts ("Write an essay on ⟨topic⟩") loosely based on GPTZero's setup. Topic source `TBD`.
- **P3.** Natural user prompts (e.g., WildChat). Subset `TBD`.

Procedure:

1. Sample K = `TBD` completions for each of N_prompts = `TBD` prompts, from M_inst and, under a matched non-chat format, from M_base.
2. Detect spans with \|s\| ≥ L against D.
3. Filter out spans with corpus frequency above f_max = `TBD` (boilerplate, idioms) and spans copied from the prompt.
4. Label each event: source type ∈ {single-author prose, multi-author reference, quotation, legal/boilerplate, code, other}; author where identifiable.
5. For each event, draw a matched negative segment: same prompt, same model, no reproduction; matched on length, position and register.

Exit criterion: ≥ N_min = `TBD` events in total, and ≥ `TBD` per source type analysed.
Output: event table E and negative table E⁻.

### 5.2 Phase 2: Instruments

- **I1. Assistant axis.** Replicate the pipeline of Lu et al. (2026) on M_inst. Validation: steering reproduces the reported persona shifts; projection separates default from role-prompted held-out responses.
- **I2. Author and source vectors.** For authors with ≥ `TBD` events. Construction options: (a) role prompt "You are A"; (b) teacher-forced non-reproduced text by A; (c) contrast against matched other authors. Generic "human writer" vector: `TBD`.
- **I3. Memorization signal m_t.** Candidates: next-token log-probability under M_base; token-level entropy (cf. the entropy signature preceding emission in Ko et al., 2025); a linear probe for reproduced vs. novel tokens, held out by source document; activation of localized components identified in prior mechanistic work. Selection `TBD`.
- **I4. Controls.** Random directions matched in norm; a register probe (expository vs. conversational), to separate register from persona.

### 5.3 Phase 3: Observational analysis (RQ2, RQ3, RQ5)

- Event-locked averages of p_t, m_t and author-decoder output, aligned on t0 and t1, window ±w = `TBD` tokens.
- Contrasts: E vs. E⁻; by source type; M_inst vs. M_base.
- Author decoding: probe from h_t to author or source type; cross-validated by source document; chance and shuffled-label baselines.
- RQ5: teacher-force documents from D, stratified by provenance (categories `TBD`), placed (a) as raw text and (b) in the assistant turn. Compare distributions of mean p.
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

| Measurement | A1 Simulator | A2 Persona selection | A3 Objective-level |
|---|---|---|---|
| Δp at onset (E − E⁻) | | | |
| Author decodability during span | | | |
| Effect of Assistant steering on NAR rate | | | |
| Shape of measures vs. α | | | |
| M_base vs. M_inst difference | | | |

## 7. Threats to validity

- **T1. Span detection.** Frequent n-grams yield false positives; a proxy D yields false negatives.
- **T2. Register.** Reproduced spans are disproportionately formal expository text; p may track register rather than persona. Mitigation: I4; register-matched negatives.
- **T3. Paraphrase style.** See 4a.
- **T4. Teacher forcing.** Teacher-forced activations may differ from on-policy states.
- **T5. Axis transfer.** An axis extracted from role prompts may not transfer to non-role-play contexts; results may be layer-sensitive.
- **T6. Selection.** Elicited events are those the model emits; strongly suppressed memorization is unobserved.
- **T7. Scale.** Small open models may differ qualitatively from the frontier models in which the phenomenon was reported.

## 8. Deliverables

- Event tables E, E⁻ with metadata.
- Instruments I1–I3 with validation results.
- Figures: event-locked trajectories; α-curves; steering dose-response.
- Results table against §6.

## 9. Schedule and budget

| Phase | Duration | Compute | Stop condition |
|---|---|---|---|
| 1. Elicitation | `TBD` | `TBD` | RQ1 exit criterion unmet → change M or prompt source |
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
