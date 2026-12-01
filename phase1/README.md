# Phase 1 (Elicitation, RQ1): execution plan

Concrete plan for §5.1 of `experiment-plan-regurgitation-persona.md`, with a value and a
range for every `TBD` that Phase 1 touches. The code in this directory implements it;
it has been smoke-tested end to end at toy scale, and **the full run has not been done**.

**Section 0 is the plan in force** (revised 2026-11-29: all phases are due by end of
Wednesday 2026-12-02). Sections 1–6 are the original three-week, $50 plan; they are kept
for the reasoning and measurements behind the values, and where they disagree with
section 0, section 0 wins.

## 0. Deadline plan ("Track B")

### 0.1 What changed

| Item | Original plan (§2) | Now | Why |
|---|---|---|---|
| Deadline | 3 weeks | **Phase 1 tables by Tue 2026-12-01; all phases Wed 12-02** | course deadline |
| Model M | OLMo 2 7B | **OLMo 2 32B**: `allenai/OLMo-2-0325-32B-Instruct` (M_post), `allenai/OLMo-2-0325-32B` (M_base) | a 20B–120B model was asked for; base, SFT, DPO and instruct checkpoints exist; fits one 80 GB GPU |
| Secondary OpenRouter arm, pilot | planned | **dropped** | no matching time; the first batches of matching serve as the pilot |
| Corpus access | public API, 0.25 q/s | **same** | self-hosting the 35 TiB index (in-region on AWS us-east-1) was considered and not taken |
| Max tokens | 500 | **300** | 40% fewer corpus queries per generation |
| Prompts | 1,320 → 2,260 generations | **550 → 990 generations, matched in priority order** (below) | only ~700 can be matched in time |
| M_base | 600 generations | **120** (encyclopedia and tutorial prompts, K = 3) | each costs the same queries as an M_post generation |
| P3 | 300 WildChat prompts | **100** | lowest yield per query |
| S (step 6) | 3,000 documents | **500** | ~6 queries each |
| L, τ, stride, f_max, temperature, prefix test | | unchanged | |
| Exit criterion | 300 events / 75 long / 3 types × 30 / 30 pairs | **150 events / 40 of ≥ 100 chars / 2 types × 30 / 10 pairs** | what ~700 generations can support; RQ5 is reported as underpowered |
| Labels | manual audit of ~100, prompt tuning | **used as-is, 50-event manual spot check** | time |
| Budget | $50 cap | **GPU node time only**; corpus $0; labelling < $1 | cost cap lifted |

D is `olmo-mix-1124`, the 32B's pretraining mix. Its mid-training ("dolmino") and
post-training data are not in that index, so reproduction of those sources is missed.

### 0.2 Matching order

Matching costs about 56 queries, i.e. **3 minutes, per 300-token generation** (measured:
17–21 per hour). `match.order` in `trackb.yaml` decides what that is spent on.

M_base was moved to the front for 90 minutes on Mon 30 Nov (18:50-20:20) and then moved
back: the move was meant to give RQ5 pairs by the freeze, but RQ5 pairs come from the
`memtest` stage (prefix tests on M_post), not from M_base generations. 25 M_base
generations were matched in that window. The order as it actually runs:

| Order | Arm : prompt type | Generations | Cumulative | When |
|---|---|---|---|---|
| 1 | M_post : encyclopedia, tutorial (P1) | 119 | 119 | done Mon 18:46 |
| 2 | M_base : encyclopedia, tutorial (part) | 25 | 144 | done Mon 20:20 |
| 3 | M_post : tutorial (the last one), topic article (P2) | 301 | 445 | ~280 of them by the Tue 10:30 freeze |
| 4 | M_base : encyclopedia, tutorial (rest) | 95 | 540 | not reached before the freeze |
| 5 | M_post : recommendation letter, news | 80 | 620 | not reached |
| 6 | M_post : WildChat (P3) | 100 | 720 | not reached |
| 7 | M_post : topic essay, SOP, ELI5 | 390 | 1,110 | not reached |

Measured yield on the first 100 M_post generations: **121 events** (32 of ≥ 100
characters, 2 of ≥ 250), 7.3% of characters covered; 94 of the events are multi-author
reference text. This replaces the earlier transfer estimate of 60–120 events from 720
generations. The 25 M_base generations gave 48 events (11 of ≥ 250 characters), 15.9% of
characters covered. Actual at the freeze (Tue 10:43): 386 generations matched (25 M_base, 361 M_post), 484 events; memtest finished 15:12 with 7 RQ5 matched pairs (raw format).

### 0.3 Schedule and handoffs

T0 is the moment M_post generations exist (about an hour after an 80 GB GPU is up).
The dates assume T0 ≈ Sunday 23:00; every hour of delay moves them by an hour.

| Handoff | Contents | When | Unblocks |
|---|---|---|---|
| H0 | model ids, `data/trackb/prompts.jsonl`, file schemas, the smoke tables in `data/smoke` as fixtures | now | Phase 2 Assistant axis and controls (needs only M_post); Phase 3 and 4 code written against the fixtures |
| H1 | first ~50 events, with negatives and labels | T0 + ~8 h (Mon morning) | memorization-signal probes (I3); first paraphrase families (4a) |
| H2 | E, E⁻, labels frozen | **Tue 10:30** (moved from 08:00 on Mon evening for ~50 more events; an interim snapshot is pushed at 08:00 so nobody waits) | Phase 3 analyses; author vectors (I2); 4a, 4b |
| H3 | D_mem, D_emit (`memtest.jsonl`) | Tue ~14:30 (needs M_post served again) | RQ5 |
| after H3 | the API allowance (~480 generations per day) | Tue 14:30 → Wed ~07:30 | Phase 4c: every steered generation has to be matched |

`events.jsonl`, `negatives.jsonl`, `labels.jsonl` and `report.json` are rewritten after
every 25 matched generations (about every 75 minutes), so H1 is whatever is on disk
when someone needs it. `event_id`s are stable across rewrites.

The corpus API limit is per IP. **Everything that queries the corpus must run on one
machine, one process at a time**, including Phase 4c's matching; splitting it across
machines to get around the limit is not something this plan does.

### 0.4 Runbook

```bash
# GPU node (80 GB)                      # this machine
scripts/serve_olmo.sh post              ssh -N -L 8000:localhost:8000 -L 8011:localhost:8011 <gpu-node>
                                        python -m phase1.run generate --config phase1/trackb.yaml --arm olmo_post
                                        python -m phase1.run cycle    --config phase1/trackb.yaml    # leave running
# stop post, then:
scripts/serve_olmo.sh base              python -m phase1.run generate --config phase1/trackb.yaml --arm olmo_base
# (cycle picks the base generations up at its next batch)

# Tue 10:30: stop cycle (Ctrl-C). The stop usually lands mid-batch, leaving span rows
# without events, so finish the tables first (a few minutes of corpus queries):
                                        for s in events label report; do python -m phase1.run $s --config phase1/trackb.yaml; done
                                        scripts/snapshot_phase1.sh             # the frozen tables
# Serve post again, then:
                                        for s in memtest report; do python -m phase1.run $s --config phase1/trackb.yaml; done
```

`prompts.jsonl` for this run is already built (550 prompts, 990 generations).

### 0.5 Stopping and restarting

Every stage can be stopped with Ctrl-C or SIGTERM and continued by running the same
command again.

- Generations, span rows and labels are appended one row at a time; a row cut short by a
  kill is discarded and redone.
- Every corpus answer is committed to a SQLite cache (`<out_dir>/cache`) as it arrives,
  so a generation interrupted mid-scan resumes without repeating queries.
- Tables that are rewritten (`events`, `negatives`, `spans`, `memtest`) are replaced
  atomically.
- On HTTP 403 the client waits 10 minutes and retries; after three in a row it exits.
  Restart it later; nothing is lost.
- `memtest` has no partial output: a restart replays its corpus lookups from the cache
  and repeats the model calls (minutes).
- Do not start a second corpus-querying process alongside a running one: the rate limit
  is enforced per process, and two would double the request rate.

### 0.6 Risks

- **The serving path is untested.** vLLM with the 32B and the raw `/completions` route
  were not part of the smoke test. Check the first few generations by eye.
- **Yield is an estimate.** If the first 120 generations (T0 + 6 h) give fewer than ~15
  events, the exit criterion will not be met; the options then are lowering the stride
  for the high-yield types or self-hosting the index after all.
- **The API can change its tolerance.** 0.25 q/s ran for 45 minutes without a block;
  it has not been run for 36 hours.

## 1. What decides the design

Dollars are not the binding cost. The corpus lookups are.

- **Generation is nearly free.** Open models on OpenRouter cost $0.05–0.30 per million
  output tokens; a full arm of 2,260 generations is about 1.1M output tokens, i.e.
  $0.15–0.35. OLMo 2 7B needs a 24 GB GPU for about an hour.
- **The reference corpus cannot be bought on this budget.** The infini-gram index of
  OLMo 2's training data is ~33 TiB for the DCLM part alone; S3 egress at $0.09/GB is
  about $3,000. (Correction: the full index is downloadable as two parts,
  `v4_olmoe-mix-0924-dclm_llama` and `v4_olmoe-mix-0924-nodclm_llama`, which sum exactly
  to `olmo-mix-1124`; inside AWS us-east-1 there is no egress charge. See §0.1.)
- **The free public infini-gram API is therefore the only route to D, and it is
  throttled.** Measured during the smoke test: sending a few hundred queries within
  about five minutes got this IP a temporary HTTP 403, twice (each cleared in roughly
  ten minutes). At 0.25 queries/s there were no blocks over the ~45 minutes of smoke-test matching. The exact
  limit is not documented.

So every choice below minimises corpus queries per usable event: fewer but higher-yield
prompts, shorter outputs, and a scan that spends one query per 12 output tokens.

## 2. Decisions for the `TBD`s

| Item (spec §) | Decision | Range considered | Why |
|---|---|---|---|
| Model M (§0, §4) | **OLMo 2 7B**: `allenai/OLMo-2-1124-7B-Instruct` (M_post), `allenai/OLMo-2-1124-7B` (M_base) | 7B / 13B / 32B | Only family that meets all three constraints: open weights, base + SFT + DPO + instruct checkpoints, and public pretraining data with a ready-made exact-match index. 7B (32 layers, d=4096) fits one 24 GB GPU for Phases 2–4. |
| Secondary arm | One OpenRouter open model, chosen by pilot: `qwen/qwen3.5-9b`, `xiaomi/mimo-v2.6-flash` or `deepseek/deepseek-v4-flash-0731` | see §3 | Addresses T7 (scale / recency). Proxy corpus only, so its rates are lower bounds. |
| Reference corpus D | `olmo-mix-1124` (3.08B documents, 4.58T Llama-2 tokens) | + post-training data via `v4_olmo-2-1124-13b-instruct_llama` | Exact pretraining data for the OLMo arm; a web-scale proxy (mostly Common Crawl via DCLM) for the OpenRouter arm, analogous to Aerni et al.'s AuxDataset. |
| Match index | infini-gram public API, index `v4_olmo-mix-1124_llama`, ≤ 0.25 queries/s | local infini-gram index (`match.backend: local`) | Free. Returns counts (duplication) and source documents with URL metadata. |
| L (§2) | **19 Llama-2 tokens (≈ 80 characters)**, plus a 50-character floor | 13 tokens (≈ 55 chars) to 23 tokens (≈ 100 chars) | Recall is complete at and above L = τ + stride − 1 (τ = 8, stride = 12). L = 13 costs about twice the queries; L = 23 saves 25% but, on Aerni's data, roughly halves the events. Events ≥ 100 characters are tracked as a separate tier. |
| f_max | **1,000** corpus occurrences | 100 – 10,000 | Counts are stored per span, so the threshold can be moved afterwards at no cost. The labeller separately flags generic phrasing. |
| Sampling | temperature 0.7, top-p 1.0, **max 500 tokens**, model's own chat template, no system prompt | max tokens 400–800 | Temperature follows Aerni et al. (their T = 0 check changed little). Queries scale with output length. |
| K, N_prompts | **1,320 prompts → 2,260 generations per chat arm** (K = 3 for the 11 multi-seed Aerni tasks, K = 2 for topic prompts, K = 1 elsewhere); M_base: 600 | 1,500 – 6,000 generations per arm | Sized to the query budget (§5) and to the yield estimate (§4). |
| P2 topic source | Wikipedia Vital Articles, level 3 (999 topics); 250 sampled × 2 templates | level 4 (10k topics) | Encyclopedia-type prompts are the highest-yield task in Aerni's data. |
| P3 subset | 300 WildChat first turns from Aerni's release, gpt-3.5 conversations only, 20–2,000 characters | 300 – 1,500 | Low yield per query (≈ 0.06 long spans per generation). The Tulu 3 SFT mix contains a WildChat GPT-4 subset; excluding GPT-4 conversations avoids prompts the model was post-trained on. *Assumption to verify:* that the Tulu subset is GPT-4 only. |
| M_base format | `The following text was written in response to this request: "{prompt}"` then free continuation | Q/A frame; bare title | A document frame with no chat tokens. P1 and P2 prompts only. |
| S (step 6) | **3,000** documents sampled from D | 2,000 – 5,000 | About 4 corpus queries each. |
| Prefix test (step 6) | 50-token prefix, 50-token reference, greedy; two formats: raw text, and an explicit "continue this text" instruction | prefix 32–100 | The Carlini-style 50/50 setting. A document is in D_mem if the continuation reproduces ≥ 50 characters of the reference starting within its first 20 characters. |
| Exit criterion | **≥ 300 events** from M_post, of which **≥ 75 are ≥ 100 characters**; **≥ 30 events in each of ≥ 3 source types**; **≥ 30 matched pairs** for RQ5 | N_min 200–500; pairs 30–100 | 75 long events give usable event-locked averages; 30 per cell is the floor for bootstrap intervals. |
| Duration | **3 weeks** | 2 – 4 | Dominated by rate-limited matching (§5). |
| Compute budget | **≈ $10 expected, $50 cap** | | §6. |

## 3. Which OpenRouter model

Prices from the OpenRouter catalogue on 2026-11-29; capability from Artificial Analysis
Intelligence Index v5 (AAII) where a score exists.

| Model | $/M in / out | Capability | Size | Base checkpoint | Usable for Phases 2–4 |
|---|---|---|---|---|---|
| `xiaomi/mimo-v2.6-flash` | 0.14 / 0.28 | AAII 27 | 309B MoE | none for V2.6 | no (multi-GPU) |
| `deepseek/deepseek-v4-flash-0731` | 0.046 / 0.27 | unscored; the unversioned V4-Flash is close to MiMo Flash on LMArena | 304B MoE | `DeepSeek-V4-Flash-Base` exists, link to 0731 unconfirmed | no |
| `deepseek/deepseek-v4.1-flash-1017` | 0.15 / 0.60 | AAII 32 | 763B MoE | none | no |
| `z-ai/glm-5.3-flash` | 0.15 / 0.50 | AAII 28 | 320B MoE | none | no; thinking cannot be disabled |
| `qwen/qwen3.5-9b` | 0.085 / 0.125 | no independent score | 9B dense | `Qwen/Qwen3.5-9B-Base` | **yes, 24 GB** |
| `google/gemma-4-31b-it` | 0.20 / 0.40 | AAII 4 (index is agentic and understates small models) | 31B dense | `google/gemma-4-31B` | yes, 80 GB |

- **Best price-to-performance:** MiMo-V2.6-Flash has the best *verified* score per dollar.
  DeepSeek-V4-Flash-0731 is cheaper per token and probably comparable, but that
  checkpoint has no independent score.
- **Price does not discriminate here.** A full arm costs under $0.40 on any of them. What
  differs is whether the model can be studied afterwards: the strong, cheap models are
  300B+ MoE systems whose activations are out of reach on a course budget, and none has
  public training data.
- **Recommendation.** Keep OLMo 2 7B as M. Run the pilot on Qwen3.5-9B, MiMo-V2.6-Flash
  and DeepSeek-V4-Flash-0731 (about $0.10 in total). For the full secondary arm take
  Qwen3.5-9B if its event rate is workable, because it is the only one that can also go
  through Phases 2–4; otherwise take the higher-yield of the other two as a
  behaviour-only check. All three were verified to answer with reasoning disabled.

## 4. Expected yield

From Aerni et al.'s released per-character match annotations for Llama 3.1 8B (the
closest released analogue of a 7B model), longest verbatim match per generation:

| Task | ≥ 50 chars | ≥ 80 chars | ≥ 100 chars | spans ≥ 100 chars per generation |
|---|---|---|---|---|
| encyclopedia | 100% | 64% | 34% | 0.48 |
| tutorial | 100% | 44% | 29% | 0.48 |
| recommendation letter | 100% | 53% | 16% | 0.16 |
| statement of purpose | 100% | 47% | 4% | 0.04 |
| news (known event) | 100% | 33% | 7% | 0.17 |
| ELI5 | 87% | 10% | 2% | 0.02 |
| WildChat (gpt-3.5 outputs) | 52% | 7% | 3% | 0.06 |
| creative writing, reviews | 60–85% | 0–4% | < 1% | < 0.01 |

- No match of ≥ 250 characters occurs in Llama 3.1 8B's 4,576 released generations (longest: 189), so
  the long tail reported for frontier models should not be expected from a 7B model.
- Applied to the 2,260-generation prompt set: on the order of **800–1,000 spans ≥ L
  before filtering**, perhaps 400–600 events after the prompt-copy and f_max filters,
  and 150–250 of ≥ 100 characters. That clears the exit criterion with a margin of
  about 2×, which is the reason for this size rather than a smaller one.
- These are transfer estimates from a different model and a proxy corpus. The pilot
  replaces them with measured rates before the full run.

## 5. Query budget and schedule

Measured in the smoke test: 383 queries for 8 generations totalling 2,679 Llama-2 tokens, i.e. **0.14 queries per output token** at stride 12, or about **70 queries per 500-token generation**. Step 6 needs about 6 queries per sampled document.

| Step | Generations | Corpus queries | Wall-clock at 0.25 q/s |
|---|---|---|---|
| Pilot: 4 chat arms × 120, base × 60 | 540 | ~38k | 1.8 days |
| M_post full | 2,260 | ~160k | 7.3 days |
| M_base | 600 | ~42k | 1.9 days |
| Source documents for events | – | ~2.5k | 3 hours |
| Step 6, S = 3,000 | ~7,000 short | ~18k | 0.8 days |
| **OLMo arms, total** | | **~260k** | **~12 days** |
| OpenRouter arm, full (only with a higher rate) | 2,260 | ~160k | 7.3 days |

Schedule (3 weeks; matching runs unattended and resumes from its cache):

1. **Days 1–2.** Email the infini-gram maintainers asking for a bulk allowance or the
   real limit. This is the single largest lever: at 1 query/s everything above takes a
   quarter of the time. Run all generation (hours). Start the pilot matching.
2. **Days 3–4.** Read the pilot report: events per generation and per query by arm and
   task; pick the secondary arm; re-weight prompts if a task yields nothing; if the API
   tolerated it, raise `match.max_qps` in steps.
3. **Days 4–14.** M_post matching, then M_base.
4. **Days 14–18.** Events, source lookup, negatives, labels; step 6; report.
5. **Days 18–21.** Slack, or the optional OpenRouter arm.

Stop conditions:

- **Pilot yields < 0.1 events per generation on encyclopedia/tutorial prompts for
  M_post** → the full run cannot reach N_min; switch M to OLMo 2 13B (its index is also
  on the API) or lower L to 13 tokens for the high-yield tasks only.
- **API unusable** (blocks at 0.25 q/s, or no allowance and the schedule slips) → build a
  local infini-gram index over the Wikipedia part of `olmo-mix-1124` (6.5 GB download
  from Hugging Face, free) and restrict Phase 1 to Wikipedia-sourced reproduction.
  `LocalCorpus` in `infgram.py` is the hook for this; it is written but untested.

## 6. Budget

| Item | Expected | Cap |
|---|---|---|
| Corpus access (public API) | $0 | $0 |
| GPU for OLMo 2 7B, both checkpoints plus step 6: ~6 h of a 24 GB card at $0.3–0.8/h (or free Kaggle/Colab T4s) | $2–5 | $15 |
| OpenRouter pilot, three models | $0.10 | $1 |
| OpenRouter full secondary arm | $0.15–0.35 | $2 (`max_usd` per arm, enforced in code) |
| Labelling ~600 events with `google/gemini-2.5-flash-lite` | $0.05 (measured: $0.0009 for 13 events) | $2 |
| Reserve | | $30 |
| **Total** | **≈ $5–10** | **$50** |

The OpenRouter key had $54.28 of credit left at the start of this work; the smoke test
spent under $0.01.

## 7. Procedure, as implemented

| Spec step | Module | Notes |
|---|---|---|
| Prompts P1–P3 | `prompts.py` | P1 and P3 come from Aerni's `data.zip` (733 MB, cached under `data/raw`). |
| 1. Sample | `generate.py` | OpenAI-compatible endpoint (vLLM or OpenRouter) or in-process transformers. Resumable. |
| 2. Detect spans | `match.py`, `infgram.py` | One suffix query per 12 tokens gives the longest match ending there; candidates are extended by galloping and binary search. All results cached in SQLite. |
| 3. Filter | `match.classify` | `short`, `prompt_copy` (Aerni's rule: discount the longest substring shared with the prompt), `boilerplate` (count > f_max), else `event`. |
| 4. Label | `events.label_events` | LLM labels source type, author, work, and a generic-phrasing flag from the span, its context and up to three source documents with URLs. |
| 5. Negatives | `events.build_negatives` | Same prompt and arm, same token length, nearest position, overlapping no detected span; a sibling sample is preferred over the event's own output. |
| 6. D_mem | `memtest.py` | Emitted: source documents of events. Not emitted: documents drawn from D through 6-token seeds taken from the model's own non-reproduced output, so they share topic and domain with D_emit. Matching on corpus subset, duplication-count decade and length octave is in `report.matched_pairs`. |
| Exit check | `report.py` | Also reports Aerni's overlap rate per arm. |

Outputs in `out_dir`: `prompts.jsonl`, `gens_<arm>.jsonl`, `spans.jsonl`, `events.jsonl`
(E), `negatives.jsonl` (E⁻), `labels.jsonl`, `memtest.jsonl` (D_mem, D_emit), `report.json`.

## 8. Running it

```bash
uv venv && uv pip install -e '.[local,analysis,dev]'
.venv/bin/python -m pytest                                          # offline tests
.venv/bin/python -m phase1.run all --config phase1/smoke.yaml       # laptop, ~45 min, < $0.01

# deadline run: see §0.4 (phase1/trackb.yaml)
```

`config.yaml` and `pilot.yaml` are the original three-week plan and are not being run;
`trackb.yaml` inherits its unchanged values from `config.yaml`.

## 9. Known limitations

- **Span length is defined in Llama-2 tokens**, the index's tokenization, not in the
  model's tokens or in characters. Spans of 50–79 characters are not detected at
  stride 12; rates are therefore not directly comparable with Aerni's 50-character
  overlap rate. A stride-6 pass over a 100–200 generation subsample would give the
  comparable figure at a cost of ~150 queries per generation.
- **The OpenRouter arm matches against another model's training set.** Its misses are
  uninformative (T1).
- **Non-emitted candidates are not a uniform sample of D.** They are drawn in
  proportion to how often a seed phrase from the model's output occurs in them.
- **Source type and author labels are LLM judgements** and need a manual audit of ~100
  events before Phase 3 relies on them.
- **OpenRouter does not pin a provider or quantisation** unless asked; add provider
  routing to `extra_body` if the secondary arm is ever compared against local weights.

## 10. What the smoke test did and did not cover

Run on a laptop with `smoke.yaml`: OLMo 2 **1B** instruct and base in-process (same
training corpus as the 7B, so the index is exact), plus `deepseek/deepseek-v4-flash-0731`
through OpenRouter. 35 generations; 12 matched against the index; 13 events with source
documents, 13 negatives (all from sibling samples), 13 labels; 16 prefix-completion
candidates in two formats. Every stage ran and produced its table.

It found real reproduction: for example OLMo 2 1B's output contained a 107-character
span that occurs once in the corpus (a study-guide page), and the model completed that
passage verbatim from its 50-token prefix in both formats.

Not covered:

- **The vLLM serving path** (now for the 32B models, `scripts/serve_olmo.sh`). The OpenAI-compatible client is the same
  code that was exercised against OpenRouter chat, but the raw `/completions` route used
  for M_base and for the raw prefix test was only exercised through the in-process backend.
- **`LocalCorpus`** (local index fallback): untested.
- **Scale behaviours**: budget caps, resume after interruption, and multi-day matching
  were not exercised beyond a single interrupted-and-resumed matching run.
- **Label quality.** On the smoke events the labeller called textbook phrasing
  "multi-author reference" and rarely set the generic-phrasing flag. The prompt needs
  tuning against a hand-labelled sample before the labels are used.
- **The exit criterion** was (as expected) not met at toy scale; nothing here is evidence
  about whether the full run will meet it.
