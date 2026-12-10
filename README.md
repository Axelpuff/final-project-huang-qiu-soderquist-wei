# Persona state during non-adversarial training-data reproduction

### See the [final report](final_report.pdf) and [poster](poster.pdf).

Post-trained chat models sometimes reproduce pretraining text verbatim under ordinary,
benign prompts (non-adversarial reproduction, NAR). This project asks whether the
Assistant persona stays in place while that happens, or whether the model departs from
it to simulate the author of the source. We study OLMo 2 32B Instruct, whose pretraining
corpus can be searched exactly. We find reproduction events, then read the residual
stream along the Assistant axis (Lu et al., 2026) and along a memorization probe inside
and around each event. We then intervene on the text and on the persona direction.

CS 2881R final project (Harvard, fall 2026): Sam Huang, Christopher Qiu, Axel
Soderquist, Nathan Wei. The design and the pre-registered predictions are in
`docs/experiment-plan.md`.

## Main results

| Result | Value | File |
|---|---|---|
| Reproduction under benign prompts (RQ1) | 436 events from M_post in 220 of 361 matched generations; 7.0% of generated characters lie in verbatim spans of ≥ 50 characters (all spans of ≥ 19 tokens, ~80 characters, are guaranteed to be found) | `data/phase1/report.json` |
| Base vs. instruct (40 shared prompts, 120 gens. each) | 7.0% base vs. 7.0% instruct (−0.0 pts [−3.5, +3.9]); base reproduces in fewer answers (46 vs. 69) but longer stretches (median 106 vs. 78 chars) | `docs/final-runs-results.md` |
| Assistant projection, reproduced span − matched negative (RQ2), layer 38 | Δp = +0.34 [+0.24, +0.43]; the 100 random directions give [−0.08, +0.08] | `data/phase3/contrasts.csv` (`post`, `p`, 38) |
| The same, mean-difference register direction removed (post hoc) | Δp = +0.01 [−0.11, +0.13] | `data/phase3/contrasts_axis_controls.csv` (`p_noreg_md`) |
| Prefix perturbation & sampled re-entry (RQ4, 4b) | Replacing 1 token before onset prevents 98% of greedy reproductions (3/126); sampled re-entry (T = 0.7) is 17.3% overall, 13.4% for singletons | `data/phase4/perturb.jsonl`, `docs/final-runs-results.md` |
| Steering along the Assistant axis & controls (RQ4, 4c) | 15.0% unsteered (13.8% second draw); 0.4% at β = −0.5 (away from Assistant), 10.1% at β = +0.5; random directions give 7.1–11.3%; steering away from memorization (2.7%) or register (1.4%) drops nearly as far and raises entropy (0.98–1.32 vs. 0.61) | `data/phase4/steer/summary.json`, `docs/final-runs-results.md` |
| Paraphrasing (RQ4, 4a) | Gradual decline across OLMo's own paraphrases (Δp = −0.30), human (−0.32), gpt-6.2-sol (−0.35), and gemini-3.8-flash (−0.59); paired first-edit drop on downstream verbatim tokens: +0.33 [+0.18, +0.49] | `docs/final-runs-results.md` |

The projection rises inside reproduction spans, the opposite of the persona drift the
pre-registered predictions expected, and the rise goes away once register is
controlled. Intervals are 95% bootstrap intervals over groups of events that share a
prompt or a source document. Each phase README has the full set of results and their
limitations.

## Repository layout

```
final_report*.{tex,pdf} final report
poster.{tex,pdf}        project poster
phase1/ … phase4/       code, configuration and README of each phase (one Python package each)
finalruns/              GPU stages for the final follow-up runs (controls, resampling, OLMo paraphrases)
phase5/                 exploratory follow-up scripts (base/instruct log-ratios, authorship frames)
scripts/                helpers, figure scripts, and final-run analyses outside the phase CLIs
tests/                  offline tests (pytest)
annotations/            hand-made inputs: label checks, generic/specific labels, human paraphrases
data/                   pipeline outputs; the files the results rest on are committed (see "Data")
docs/                   experiment plan, pre-registered predictions, validation notes, final-run results
figures/, assets/       figures and source images for the report and poster
```

| Phase | Question | README |
|---|---|---|
| 1. Elicitation | RQ1: do benign prompts elicit reproduction? Event tables, matched negatives, memorization test | [`phase1/README.md`](phase1/README.md) |
| 2. Instruments | Assistant axis (I1), source and human-writer vectors (I2), memorization signal (I3), controls (I4) | [`phase2/README.md`](phase2/README.md) |
| 3. Observational analysis | RQ2 event-locked signals, RQ3 decoding, RQ5 emitted vs. memorized-not-emitted, RQ6 provenance | [`phase3/README.md`](phase3/README.md) |
| 4. Interventions | RQ4: interpolation to a paraphrase (4a), prefix perturbation (4b), steering (4c) | [`phase4/README.md`](phase4/README.md) |

## Setup

Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv venv && uv pip install -e '.[local,analysis,dev]'
.venv/bin/python -m pytest          # offline; a few tests download OLMo 2 1B's tokenizer once
```

External services:

| Service | Used by | Notes |
|---|---|---|
| OpenRouter (`export OPENROUTER_API_KEY=...`) | Phase 1 `label`, Phase 2 `axis_judge`, Phase 3 `doc_prompts`, Phase 4 `paraphrase` | a few dollars for the whole project |
| infini-gram public API (`api.infini-gram.io`, no key) | Phase 1 `match`, `events`, `label`, `memtest`; matching of Phase 4's steered generations | about 0.25 queries/s per IP. Run at most one corpus-querying process at a time, from one machine |
| Hugging Face | model weights (`allenai/OLMo-2-0325-32B-Instruct`, `allenai/OLMo-2-0325-32B`, about 61 GB each) | point `HF_HOME` at a large disk |

Hardware: one GPU with at least 80 GB for every GPU stage (the 32B in bf16 takes about
65 GB; the runs used an H200). Phase 1 serves the model with vLLM, installed in its own
environment (`scripts/serve_olmo.sh`, which reads `$VLLM`). Every other GPU stage loads
the model in-process with `transformers`.

## Reproducing the results

Each phase has one CLI, `python -m phaseN.run <stage> [<stage> ...]`, and one config,
`phaseN/config.yaml`, which is the default. Every stage reads its inputs from `data/`
and skips work already on disk, so an interrupted command can simply be run again. To
recompute a committed output from scratch, delete it first.

### Without a GPU: re-derive from the committed outputs

These stages need neither a GPU nor an API key, and reproduce committed files from
other committed files:

```bash
python -m phase1.run report                   # data/phase1/report.json
python -m phase4.run curves steer_summary     # data/phase4/curves_olmo_post.*, steer/summary.json, steer/proxy.jsonl
```

`report.json`, `steer/summary.json` and `steer/proxy.jsonl` come out byte-identical;
`curves_olmo_post.json` agrees to floating-point precision. The Phase 3 analyses need
the per-token activations of Phase 2 (`data/phase2/token_signals/`, about 17 GB), which
are not in git, so they start from the GPU run below.

### Full pipeline

In order. "Corpus" means the single machine that holds the infini-gram allowance.

| Step | Command | Where | Time (approximate) |
|---|---|---|---|
| 1. Generate | `scripts/serve_olmo.sh post`, then `python -m phase1.run generate --arm olmo_post`; the same with `base` / `olmo_base` | GPU (vLLM) | about an hour |
| 2. Match and build tables | `python -m phase1.run cycle` (match → events → label → report, repeated) | corpus | ~3 min per generation; the run matched 386 |
| 3. Memorization test | `python -m phase1.run memtest report` (instruct model served) | GPU + corpus | ~3.5 h of queries |
| 4. Assistant axis (I1) | `python -m phase2.run axis_generate axis_judge axis_acts axis axis_steer` | GPU + OpenRouter | a few hours |
| 5. Token signals | `python -m phase2.run token_signals base_logprob` | GPU | hours; ~17 GB on disk |
| 6. Other instruments | `python -m phase2.run check controls mem_probe source_vectors` | CPU | minutes |
| 7. RQ2, RQ3 | `python -m phase3.run collect locked decode`, then `python scripts/axis_controls_check.py` | CPU | minutes |
| 8. RQ5, RQ6 | `python -m phase3.run doc_prompts doc_signals docs` | OpenRouter, GPU, CPU | about an hour |
| 9. Interpolation, perturbation | `python -m phase4.run paraphrase interp perturb curves` | OpenRouter, GPU, CPU | 1–2 h |
| 10. Steering | `python -m phase4.run steer` (GPU), then `python -m phase1.run match --config data/phase4/steer/match.yaml --limit 288` (corpus), then `python -m phase4.run steer_summary` | GPU, corpus, CPU | ~17 h of matching |

Step 4 needs only the model and can run before Phase 1. Steps 5–10 need the Phase 1
tables. Phase 1 samples at temperature 0.7 and its matching takes about a day and a half
at the public API's rate. A rerun of steps 1–3 therefore gives a different sample; to
reproduce the later phases exactly, start them from the committed `data/phase1/`.
The phase READMEs give the details of each step: what to check in its output, how to
restart it, and the smoke-test configs that run every stage at toy scale on OLMo 2 1B.

## Data

`data/` is in `.gitignore` because several outputs run to tens of gigabytes. The files
listed here are committed with `git add -f`. Everything else under `data/` can be
regenerated.

| Directory | Committed | Not committed (regenerated) |
|---|---|---|
| `data/phase1/` | the frozen tables: prompts, generations, spans, events (E), negatives (E⁻), LLM labels, memorization test, `report.json` | `cache/` (corpus answers, SQLite) |
| `data/phase2/` | `axis.pt`, `controls.pt`, `mem_probe.pt`, `source_vectors.pt`; `axis/` responses, judge scores and steering checks; run logs `i*.log` | `token_signals/` (~15 MB per generation), `token_signals_base/`, `axis/acts/` |
| `data/phase3/` | `contrasts.csv`, `contrasts_axis_controls.csv`, `locked.json`, `decode.json`, `doc_prompts.jsonl`, `rq5.csv`, `rq6.csv`, `fig_*.png`, console log of `collect locked decode` | `events.npz`, `docs/` (activation caches) |
| `data/phase4/` | paraphrases, `interp.jsonl`, first-edit pairs and estimate, `curves_olmo_post.*`, `perturb.jsonl`, `steer/` (generations, signals, matched spans, summary) | `human_todo.jsonl`, `steer/cache/` |
| `data/raw/`, `data/smoke/` | | downloads (Aerni et al.'s `data.zip`, topic list); smoke-test outputs |

`annotations/` holds the hand-made inputs, read in place by the code:

| File | Contents | Read by |
|---|---|---|
| `label_check_20261130-1639.csv` | 50 events: LLM source-type labels checked by hand, plus a generic/specific label | Phase 3 (`label_dir`) |
| `generic_labels_20261130-2255.csv` | generic/specific hand labels for further events | Phase 3 (`label_dir`) |
| `human_paraphrases.jsonl` | human-written paraphrases of 25 spans, as `[original, rewrite]` segment pairs | Phase 4 (`interp.human_file`) |

## Scripts and docs

| File | Purpose |
|---|---|
| `scripts/serve_olmo.sh` | serve one OLMo 2 32B checkpoint with vLLM (Phase 1 generation and memorization test) |
| `scripts/axis_controls_check.py` | post hoc register check of the RQ2 contrasts with the mean-difference register direction |
| `scripts/generic_sheet.py` | write a sheet of the events that still lack a generic/specific hand label |
| `scripts/p42_paraphrase_quality.py` | the counts and reading sheets behind `docs/phase4-paraphrase-quality.md` |
| `scripts/poster_figures.py` | generate the poster figures under `figures/crimson/` from committed `data/` |
| `scripts/final_*.py`, `scripts/final_corpus_queue.sh` | analysis, API paraphrasing, corpus-matching queue, and figure scripts for `docs/final-runs-results.md` |
| `docs/experiment-plan.md` | design: research questions, accounts H1–H3, phases, predictions (§6), threats to validity |
| `docs/predictions.csv` | the predictions as written before any Phase 3 result was seen |
| `docs/phase2-instrument-validation.md` | validation of the Phase 2 instruments |
| `docs/phase3-analysis-checks.md` | sanity checks run on the Phase 3 outputs before they were interpreted |
| `docs/phase4-paraphrase-quality.md` | quality of the LLM paraphrases used in 4a |
| `docs/final-runs-todo.md` | specification of the follow-up runs (items 1–9) |
| `docs/final-runs-results.md` | full results of the final follow-up runs (base matching, steering controls, sampled re-entry, newer paraphrasers) |
