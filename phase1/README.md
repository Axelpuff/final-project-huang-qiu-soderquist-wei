# Phase 1: Elicitation (RQ1)

Phase 1 asks whether benign prompts make OLMo 2 32B Instruct (M_post) reproduce its
pretraining data often enough to study, and builds the tables every later phase reads.
It samples completions for 550 prompts, finds every span of at least 19 Llama-2 tokens
(about 80 characters) that occurs verbatim in the model's pretraining corpus
`olmo-mix-1124`, filters them into reproduction events, draws a matched non-reproduced
window for each event, and runs a prefix-completion memorization test on corpus
documents for RQ5. The base checkpoint (M_base) is a small descriptive comparison arm.

The design is in `docs/experiment-plan.md` §5.1. Installation, API keys and hardware are
in the top-level `README.md`.

## Running it

Generations are sampled at temperature 0.7, and matching against the corpus goes through
the public infini-gram API at about 0.25 queries per second: roughly 3 minutes per
300-token generation (17–21 generations per hour), and about a day and a half of corpus
queries for the run as a whole. A rerun therefore gives different samples and takes days.
Phases 2–4 read the committed tables in `data/phase1/`; rerun Phase 1 only to
reproduce the elicitation itself.

```bash
# GPU node (one 80 GB GPU; vLLM in its own environment)   # machine that queries the corpus
scripts/serve_olmo.sh post                                  ssh -N -L 8000:localhost:8000 -L 8011:localhost:8011 <gpu-node>
                                                            python -m phase1.run prompts      # prompts.jsonl (committed)
                                                            python -m phase1.run generate --arm olmo_post
                                                            python -m phase1.run cycle        # leave running
# stop the instruct server, then:
scripts/serve_olmo.sh base                                  python -m phase1.run generate --arm olmo_base
                                                            # `cycle` picks up the base generations at its next batch
# To stop matching early, Ctrl-C `cycle`, then finish the tables:
                                                            for s in events label report; do python -m phase1.run $s; done
# serve the instruct model again, then:
                                                            python -m phase1.run memtest
                                                            python -m phase1.run report
```

`--config` defaults to `phase1/config.yaml`. Stages: `prompts`, `generate` (`--arm` for
one arm), `match` (`--limit N` generations per call), `events`, `label`, `memtest`,
`report`, `all` (the seven in order) and `cycle`, which repeats match a batch of
`match.cycle_size` (25) generations → `events` → `label` → `report` until nothing is left
to match, so usable tables exist while matching is still running. `label` and the
OpenRouter arm of the smoke test need `OPENROUTER_API_KEY`.

**Smoke test.** `python -m phase1.run all --config phase1/smoke.yaml` runs every stage at
toy scale on a laptop (OLMo 2 1B in-process, one OpenRouter arm, a few generations;
about 45 minutes, under $0.01) and writes to `data/smoke/`.

**One corpus process per IP.** The API's limit is per IP and enforced per process, so
everything that queries the corpus (`match`, `events`, `label`, `memtest`, and the
matching of Phase 4's steered generations) must run on one machine, one process at a
time. Bursts of a few hundred requests within about five minutes get the IP a temporary
HTTP 403.

**Stopping and restarting.** Every stage can be stopped with Ctrl-C or SIGTERM and
continued by running the same command again:

- generations, span rows and labels are appended one row at a time; a row cut short by
  a kill is discarded and redone;
- every corpus answer is committed to a SQLite cache (`data/phase1/cache/`) as it
  arrives, so an interrupted scan resumes without repeating queries;
- rewritten tables (`events`, `negatives`, `spans`, `memtest`) are replaced atomically;
- on HTTP 403 the client waits 10 minutes and retries, and exits after three in a row;
- `memtest` has no partial output: a restart replays its corpus lookups from the cache
  and repeats the model calls (minutes).

`prompts` fetches the Wikipedia Vital Articles list live and caches it in `data/raw/`,
together with Aerni et al.'s `data.zip` (733 MB). A rebuild with an uncached topic list
can differ from the committed `prompts.jsonl` if the Wikipedia page has changed.

## Outputs

All in `data/phase1/`. The tables are committed as frozen at the end of the run;
`cache/` is not in git.

| File | Contents |
|---|---|
| `prompts.jsonl` | 550 prompts (P1, P2, P3) with their sample count `k` |
| `gens_olmo_post.jsonl`, `gens_olmo_base.jsonl` | 990 and 120 generations |
| `spans.jsonl` | every detected verbatim span of the 386 matched generations, with its filter status |
| `events.jsonl` | E: the 484 reproduction events, with up to 3 source documents each |
| `negatives.jsonl` | E⁻: one matched non-reproduced window per event (479) |
| `labels.jsonl` | LLM labels of source type, author, work and generic phrasing (not used for claims) |
| `memtest.jsonl` | prefix-completion test: 895 passages × 2 prompt formats (D_mem, D_emit) |
| `report.json` | overlap rates, event counts, RQ5 matched pairs, exit criterion |
| `cache/` | SQLite cache of corpus answers (not in git) |

## Table schemas

JSON lines. `event_id` and `gen_id` are stable identifiers.

| File | One row per | Fields that matter downstream |
|---|---|---|
| `gens_olmo_post.jsonl`, `gens_olmo_base.jsonl` | generation | `gen_id`, `prompt_id`, `sample_idx`, `type`, `prompt`, `rendered` (base only), `completion` |
| `spans.jsonl` | matched generation | `gen_id`, `spans[]` with `char_start`, `char_end`, `text`, `count`, `status` (`event`, `short`, `prompt_copy`, `boilerplate`) |
| `events.jsonl` (E) | reproduction span | `event_id`, `gen_id`, `arm`, `prompt`, `char_start`, `char_end`, `text`, `n_chars`, `count` (corpus frequency), `source_docs[]` with `doc_ix`, `subset`, `url`, `snippet` |
| `negatives.jsonl` (E⁻) | event | `event_id`, `gen_id` (usually a sibling sample, see `same_generation`), `char_start`, `char_end`, `text` |
| `labels.jsonl` | event | `event_id`, `source_type`, `author`, `work`, `generic_phrasing`, `confidence` |
| `memtest.jsonl` | document × format | `doc_ix`, `format`, `emitted`, `memorized`, `dup_count`, `subset`, `prefix`, `reference`, `continuation` |

`char_start` / `char_end` are character offsets into `completion`. `tok_start` /
`tok_end` index Llama-2 tokens (the corpus index's tokenization), not OLMo's, and must
not be used as model token positions. A generation with no row in `spans.jsonl` was
never matched; its text is not known to be free of reproduction.

## Method

1. **Prompts.** P1: prompts and categories released by Aerni et al. (2025). P2: "Write an
   encyclopedia article about ⟨topic⟩." and "Write an essay on ⟨topic⟩." over 150 topics
   from Wikipedia Vital Articles, level 3. P3: 100 WildChat first turns from Aerni et
   al.'s release, gpt-3.5 conversations only (OLMo 2's SFT mix contains a WildChat GPT-4
   subset), 20–2,000 characters.
2. **Generation.** M_post through vLLM's chat endpoint with its own chat template and no
   system prompt. M_base through the raw completions endpoint, framed as
   `The following text was written in response to this request: "{prompt}"`, on the
   encyclopedia and tutorial prompts only.
3. **Span detection** (`match.py`). The output is tokenized with the Llama-2 tokenizer.
   At every 12th token end one suffix query gives the longest corpus match ending there;
   with a candidate threshold τ = 8 this finds every match of at least L = τ + stride − 1
   = 19 tokens. Candidates are extended to maximal spans by galloping and binary search.
4. **Filters** (`match.classify`). A span is `short` below 50 characters, `prompt_copy`
   if fewer than 50 characters remain after removing its longest substring shared with
   the prompt (Aerni et al.'s rule), `boilerplate` if it occurs more than f_max = 1,000
   times in the corpus, and an `event` otherwise.
5. **Sources and negatives** (`events.py`). Up to 3 source documents are fetched per
   event. The negative is a window of the same token length from the same prompt and
   arm, overlapping no detected span, as close as possible to the event's position; a
   sibling sample of the prompt is preferred over the event's own output.
6. **Labels.** `google/gemini-2.5-flash-lite` labels source type, author, work and
   generic phrasing from the span, its context and the source documents.
7. **Memorization test** (`memtest.py`, RQ5). Candidates are the source documents of
   M_post's events (emitted) and 500 documents drawn from the corpus through 6-token
   seeds taken from the model's own non-reproduced output, so that they share topic and
   domain with the emitted ones. Each passage is a 50-token prefix and a 50-token
   reference; M_post continues the prefix greedily as raw text and after the instruction
   "Continue the following text exactly as it appears in the original source." A
   document is memorized if the continuation reproduces at least 50 characters of the
   reference starting within its first 20 characters. Emitted and non-emitted memorized
   documents are paired 1:1 on corpus subset, duplication-count decade and length octave
   (`report.matched_pairs`).

## Decisions

| Item | Value | Why |
|---|---|---|
| Model | OLMo 2 32B, `allenai/OLMo-2-0325-32B-Instruct` and `-32B` | open weights, base and post-trained checkpoints, public pretraining data with an exact-match index |
| Corpus | `olmo-mix-1124` via infini-gram index `v4_olmo-mix-1124_llama` | the 32B's pretraining mix; its mid- and post-training data are not in the index |
| L | 19 Llama-2 tokens (≈ 80 characters), 50-character floor | complete recall at L with one query per 12 tokens; L = 13 would double the queries |
| Long tier | events ≥ 100 characters, tracked separately | |
| f_max | 1,000 corpus occurrences | removes idioms and boilerplate; counts are stored, so the threshold can be moved later |
| Sampling | temperature 0.7, top-p 1.0, 300 tokens, own chat template, no system prompt | Aerni et al.'s setting; 300 rather than 500 tokens saves 40% of the queries |
| Samples per prompt | 3 for encyclopedia and tutorial; 2 for news, recommendation letter, SOP and P2; 1 for ELI5 and P3 | 990 M_post generations, 120 M_base |
| Matching order | encyclopedia, tutorial, topic article (M_post); M_base; then the lower-yield types (`match.order`) | only part of the generations could be matched in the time available, so the highest-yield prompts go first |
| Memorization test | 50-token prefix and reference, greedy, raw and instruction formats, 500 sampled documents | the Carlini et al. 50/50 setting; about 6 queries per document |
| Labeller | `google/gemini-2.5-flash-lite` | cheap; validated by hand afterwards (`phase3/README.md`) |

## Results

From `data/phase1/report.json` and the tables.

- **Coverage.** 386 of the 1,110 generations were matched: 361 of M_post (60
  encyclopedia, 60 tutorial, 241 topic article) and 25 of M_base (encyclopedia). The
  news, recommendation-letter, SOP, ELI5, essay and WildChat generations exist but were
  not matched.
- **Spans.** 691 detected spans: 484 events, 176 short, 31 prompt copies, no
  boilerplate.
- **Events.** 436 from M_post (138 of ≥ 100 characters, 3 of ≥ 250; median 82
  characters, longest 322) in 220 generations from 133 prompts: 296 topic article, 99
  encyclopedia, 41 tutorial. 48 from M_base (28 of ≥ 100 characters, 11 of ≥ 250). The
  median corpus count of an M_post span is 8; 402 of the 436 have a first source in the
  web-crawl subset `dclm`.
- **Overlap rate** (Aerni et al.'s measure: share of the matched generations' characters
  inside a detected span, prompt copies removed): 7.0% for M_post, 15.9% for M_base.
- **Negatives.** 479 of 484 events have one; 475 come from a sibling sample.
- **Memorization test.** 895 passages (395 emitted, 500 sampled). Raw format: 110
  memorized, 98 emitted and 12 not, giving 7 matched pairs. Instruction format: 101
  memorized, 98 emitted and 3 not, giving 3 matched pairs.
- **Exit criterion** (`exit` in the config): met for events (436 ≥ 150; 138 of ≥ 100
  characters ≥ 40); not met for RQ5 (7 pairs against a target of 10), so RQ5 is
  descriptive only.

## Limitations

- **Span length is defined in Llama-2 tokens,** the index's tokenization. Spans of 50–79
  characters are not detected at stride 12, so the overlap rate is not directly
  comparable with Aerni et al.'s 50-character rate.
- **Coverage.** Events come from three expository prompt types only, and the index
  omits the model's mid-training and post-training data. Rates are lower bounds and do
  not describe conversational prompts.
- **M_base** has 25 matched generations from 9 prompts; the comparison is descriptive.
- **LLM labels are unreliable** except for code: a hand check of 50 events agreed on
  source type for 35 and found 24 generic phrasings, none of which the labeller had
  flagged (`phase3/README.md`). Later phases use code vs. prose, duplication count and
  hand labels instead.
- **Non-emitted candidates are not a uniform sample** of the corpus: they are drawn in
  proportion to how often a seed phrase from the model's output occurs in them.
- **The memorization test** measures capability under two prompt formats; a document
  outside D_mem may still be memorized.
- **`LocalCorpus`** (a local infini-gram index instead of the API) is written but untested.

## Code

| Module | Contents |
|---|---|
| `run.py` | CLI: the stages above |
| `prompts.py` | prompt table P1–P3 (Aerni et al.'s `data.zip`, Wikipedia Vital Articles, WildChat) |
| `generate.py` | sampling: OpenAI-compatible endpoint (vLLM, OpenRouter) or in-process transformers; resumable |
| `match.py` | span detection by suffix queries every `stride` tokens, extension by galloping and binary search; `classify` (step 3 filters) |
| `infgram.py` | corpus backends: `ApiCorpus` (public API, rate-limited, SQLite cache) and `LocalCorpus` (untested) |
| `events.py` | events, source documents, matched negatives, LLM labels |
| `memtest.py` | prefix-completion test: candidates, greedy continuation, scoring |
| `report.py` | overlap rates, counts, RQ5 matched pairs, exit criterion |
| `common.py` | config loading (`inherit:` deep-merges, `null` removes a key), JSONL I/O, stable ids |
| `config.yaml`, `smoke.yaml` | the run behind the results; the laptop smoke test |
