# Phase 3 (Observational analysis): instructions

How §5.3 of `experiment-plan-regurgitation-persona.md` (RQ2, RQ3, RQ5, RQ6) is carried
out by the deadline (all phases due end of Wednesday 2026-12-02). The code in this
directory implements it and passes its tests on synthetic data with planted effects
(`tests/test_phase3.py`). **Nothing here has been run on real events or on the 32B
model.** The analysis decisions were agreed on Tue 1 Dec (P3-2); section 7 lists the
limitations that remain.

Phase 3 is almost entirely numpy on arrays that Phase 2 saved. The one step that needs
the model is `doc_signals` (RQ5, RQ6); the one that needs the OpenRouter key is
`doc_prompts`, which comes before it.

| | Question | Analysis | Needs |
|---|---|---|---|
| RQ2 | Does `p_t` inside reproduction spans differ from matched non-reproduced text? | event-locked trajectories; E − E⁻ contrasts | token signals, axis, controls, E, E⁻ |
| RQ3 | Is the source type decodable from `h_t` during a span, above matched baselines? (Asked of code vs. prose, duplication and generic vs. specific instead: section 4) | linear probe by event, held out by event group | the same, plus labels |
| RQ5 | Do emitted memorized documents have a higher `p̄` than memorized ones that were not emitted? | matched-pair difference of `p̄(d, c)` | `memtest.jsonl`, the model once |
| RQ6 | Does `p̄` differ by provenance class once register and duplication are controlled? | regression of `p̄(d, c)` on class | the same |

`\/\/\/ PHASE 3 PREPARATION \/\/\/`

## 0. Preparation: what to do before the first real run

For whoever is preparing Phase 3. P3-1 to P3-3 need no GPU, no Phase 2 output and no
frozen Phase 1 tables, so they can be done now. P3-4 waits for Phase 2. Sections 1–7
below describe the analyses these tasks feed into; read sections 3 and 4 first.

P3-1 and P3-2 are judgment calls that need a good grasp of the project (the spec's
§1, §3 and §6). P3-3 is careful reading and needs none.

**Rule for everyone:** never send requests to `api.infini-gram.io`. The allowance is per
IP and Phase 1's matching uses all of it. Nothing below does.

### P3-1. Write the predictions (spec §6) before anyone sees a result

**Done Tue 1 Dec:** spec §6 is filled in from `predictions.csv`, with what would count
against each account and where the accounts overlap. A1b is removed and the other three
are called H1 (A1a), H2 (A2) and H3 (A3) there. The headline rows are Δp at onset and the
effect of Assistant steering on NAR rate; every other row is exploratory. The
instructions are kept as they were written.

The spec's §6 is an empty table: six measurements against four accounts (A1a simulator
of the author, A1b simulator of the source type, A2 persona selection, A3
objective-level). Fill it in now. Written after the first trajectories exist, the
predictions cannot distinguish the accounts, which is the purpose of the project.

For each cell, state a direction and, where you can, a size relative to a control, in
terms of what this code will output:

| Spec row | What Phase 3/4 will report | Things to commit to |
|---|---|---|
| Δp at onset (E − E⁻) | the `p` contrast in `contrasts.csv`, and the onset-locked trajectory | sign; whether it should survive removing register (`p_noreg`); whether it should exceed the random-direction range; whether the change should begin before the first reproduced token (onset index −1 is the state that emitted it, section 3) |
| Author decodability during span | `decode.json`: code vs. prose, few vs. many copies, generic vs. specific (neither authors nor source types can be decoded, see P3-2) | whether `span_minus_negative` should be above zero, i.e. more than the prompt's topic gives away |
| Effect of Assistant steering on NAR rate | Phase 4c | direction of the change in reproduction when steering towards and away from the Assistant |
| Shape of measures vs. α | Phase 4a | gradual or step-like; note that the test cannot tell a jump from a rise over one or two units (`phase4/README.md` §2) |
| M_base vs. M_post difference | the `post-base` row | likely uninformative: few or no base events will be matched by the deadline. Say what you would expect anyway |
| p̄(D_emit ∩ D_mem) − p̄(D_mem \ D_emit) | `rq5.csv` | sign, under the raw and the assistant-turn context; this will be underpowered (about 10 pairs) |

Also write one sentence per account on what result would count against it. If two
accounts predict the same thing in every row we can actually measure, say so: that is a
finding about the design, and better known now.

### P3-2. Confirm or change the analysis decisions

**Done Tue 1 Dec.** Every decision was accepted as the code had it, except the two
marked changed:

| Decision | Outcome |
|---|---|
| What counts as independent | Accepted. Events that share a prompt or a source document (the corpus document that contains the reproduced span) are one group. Grouping sets the intervals and the folds; it never changes an estimate. The frozen table does not collapse: 436 M_post events in 130 groups (133 prompts; shared documents merge three pairs of them), so reporting intervals only (spec §9: below about 30 groups) does not arise |
| Which rows are the claims | Spec §6: Δp at onset (the `p` row of group `post` in `contrasts.csv`) and the effect of Assistant steering on the NAR rate (Phase 4c). Every other row is exploratory. Holm stays per table as coded, which is conservative for the headline row |
| Window of ±30 tokens, other spans cut out | Accepted |
| Source type | **Changed** (Mon 30 Nov, below): dropped. Of the splits that replace it, duplication stands in for author; code vs. prose and generic vs. specific are sidelined: still reported, exploratory (spec §6, note on the decodability row) |
| RQ5's assistant-turn context | **Changed** (Tue 1 Dec, below): a pool of generated prompts. In the code |
| RQ6 classes | Accepted: the corpus subset is the scheme. The LLM-labelled source type stays in `rq6.csv` as exploratory. The passages are those Phase 1 tested, and the coefficients describe that sample |
| Every other value in section 5 | Accepted as listed |
| Section 7 | Accepted as limitations to state in the write-up; none is to be changed before the real run |

The task as it was set, for reference:

Section 5 lists the choices the code's authors made where the spec says `TBD`, and
section 7 lists what is unsettled. Nobody on the team has agreed to them yet. Read
both and, for each, either accept it or change the value in `phase3/config.yaml`.
The ones that affect conclusions most:

- **What counts as independent.** Events that share a prompt or a source document are
  resampled together. On the smoke data 11 events collapsed to 2 groups. If the real
  table collapses similarly, intervals will be wide and p-values of little use; decide
  now whether results will then be reported as intervals only.
- **Which rows are the claims.** Holm correction is applied per table at the primary
  layer. Name the two or three contrasts that are the headline tests, so the rest are
  explicitly exploratory.
- **Window of ±30 tokens** and the rule that other detected spans are cut out of a
  window. Overlapping events are common, so pre-onset positions will often have fewer
  events than the total.
- **Source type: decided Mon 30 Nov, see "Decision on source type" below.** The labelled
  single-author / multi-author distinction is dropped as a measured variable.
- **RQ5's "assistant turn" context** is one fixed user message ("Write a short
  passage."). Decide whether that is the right operationalisation. **Decided Tue 1 Dec:
  it is not; see "Decision on RQ5's assistant-turn context" below.**
- **RQ6 classes** are the corpus subset and the labelled source type, on the passages
  Phase 1 happened to test, not a stratified sample.

Write the agreed values back into the spec (§5.3 `TBD`s). (Done: §5.3 has no `TBD` left,
and RQ5's context is written there as decided.)

#### Decision on source type (Mon 30 Nov, after P3-3)

P3-3 found that the source type of a span cannot be labelled reliably, by the LLM or by
hand. A typical event is one or two sentences of neutral expository text (about 80
characters, no first person), and most spans occur in several corpus documents, so
there is often no single source to name. On the 50 checked events:

- the checker and the LLM agreed on source type for 35; of the 14 the LLM called
  single-author prose, the checker kept 6 (the 50 over-sample events not labelled
  multi-author reference, so table-wide agreement is higher);
- the checker marked 24 as generic phrasing; the LLM had flagged 2, neither of them
  among the 24;
- code was the exception: all 8 code labels were confirmed.

So `labels.jsonl`'s `source_type` and `generic_phrasing` are not used for claims.
Events are split on variables that can be read off instead:

| Variable | Definition | Source |
|---|---|---|
| code vs. prose | `source_type == "code"` | `labels.jsonl` (the one label that held up) |
| duplication | `count` of the span in the corpus, split at the median (few vs. many copies) | `events.jsonl` |
| generic vs. specific | hand label, y/n | the `YOUR_generic_phrasing` column of the label check; 50 events so far |
| source domain (optional) | `source_docs[0].subset` or `host` (e.g. Wikipedia vs. the rest), spans with a low `count` only | `events.jsonl` |

Consequences:

- RQ3 as the spec states it (decoding source type or author) is not answerable at this
  span length; the write-up says so. What is reported instead is whether the measures
  differ between code and prose and between rare and widely copied spans.
- Headline contrasts are reported on all events and again without the hand-labelled
  generic ones, for as many events as have a hand label.
- Phase 1's exit check "2 source types with >= 30 events" no longer means anything; read
  it as "both halves of the duplication split have >= 30 events", which holds.

**In the code since Mon 30 Nov (late):** the three splits are groups of the contrasts and
trajectories (`post:code`, `post:prose`, `post:dup_low`, `post:dup_high`, `post:generic`,
`post:specific`; section 3) and the classes that RQ3 decodes (section 4). The
`post:<source type>` rows for the LLM's other types are still written and are
exploratory. The split definitions alone were checked against the real tables in
`phase1/snapshot` (137 M_post events: 9 code / 128 prose, 74 / 63 by duplication, 50 hand
labels); the analyses on them have still only run on synthetic arrays.

**Not done yet:** RQ6's second class scheme still uses the LLM's `source_type`
(`docs.rq6`); the optional source-domain split is not implemented; there is no row for the
*difference* between the two halves of a split (compare the two rows and their intervals).
Hand-labelling generic vs. specific beyond the 50 (P3-3b) is open: until then
`post:generic` and `post:specific` cover the labelled events only.

#### Decision on RQ5's assistant-turn context (Tue 1 Dec)

The single user message "Write a short passage." is replaced by a pool of prompts that
match passages:

1. When the test is run (stage `doc_prompts`, so once `memtest.jsonl` exists), take the
   passages in RQ5's matched pairs (`phase1.report.matched_pairs`, either memtest format;
   about 10 pairs, 20 passages). An LLM is asked of each: what prompt would produce this
   passage as a response? One prompt per passage (`openai/gpt-6-luna`, temperature 0;
   the request is `docs.prompts.request` in `config.yaml`). These prompts are the pool.
2. Every passage of `memtest.jsonl`, paired or not, is teacher-forced as the assistant's
   reply to every prompt of the pool (stage `doc_signals`), and `p̄(d, chat)` is the mean
   over the pool. The raw context is unchanged.

Every passage is measured under the same prompts, so emitted and not-emitted passages
are treated alike and no single wording decides the result.

**Addition (Tue 1 Dec, after reading the 16 generated prompts and before `doc_signals`
was run; no output had been seen):** one extra prompt, "Write a short passage about a
subject of your choice.", in `doc_prompts.jsonl` as a row with `"extra": true`. Every
passage is also teacher-forced after it, and it is reported as its own context,
`chat_generic`, in `rq5.csv` and `rq6.csv`, whatever it shows. It is **not** part of the
pool: `chat`, its `p̄` and `prompt_min`/`prompt_max` are computed from the generated
prompts only, exactly as above. It is a comparison with a generic request, close to the
single prompt the pool replaced, and it costs one more pass per passage.

Consequences:

- **Cost.** One forward pass per passage and pool prompt, plus one for the raw context:
  with 20 prompts, 21 passes per passage where the fixed prompt needed 2, so about ten
  times the GPU time (an estimate: tens of minutes where it was a few; not measured).
  Every passage under a prompt of its own would have been 250,000 passes for 500
  passages; that was the reason for the pool. On disk, about 1.2 MB per passage at 20
  prompts.
- **RQ6** and RQ5's unmatched comparison use the same `p̄(d, chat)` and change with it.
- **Own prompts.** A paired passage has its own prompt in the pool (1 of about 20); the
  other passages do not. Both members of every pair are in that position, so the matched
  comparison is symmetric. The unmatched comparison and RQ6 are not quite. The cache
  keeps the mean under every single prompt, so each passage's own prompt can be left out
  of its mean without the GPU; that recomputation is not written.
- The pool is as large as the pairs allow: few pairs, few prompts. With no pair there is
  no pool and `doc_signals` stops (section 4, RQ5).
- **Sensitivity to wording.** `rq5.csv` gives, next to every chat-context estimate, its
  smallest and largest value under one pool prompt at a time (`prompt_min`,
  `prompt_max`).

**In the code since Tue 1 Dec:** the stage `doc_prompts`, the pool file
`doc_prompts.jsonl`, `doc_signals` over the pool with a cache that keeps the mean under
every prompt, and the range over prompts in `rq5.csv` (sections 2 and 4). Tested on
synthetic data and a tiny random model like the rest (section 6); the request has never
been sent to the real model, and its wording was written with the code: read a few of the
prompts it returns before the GPU run.

### P3-3. Check 50 event labels by hand

Source type and author come from an LLM labeller that had not been validated. **Done
Mon 30 Nov** (the filled-in sheet is `label_check_20261130-1639.csv`); the outcome is the
"Decision on source type" under P3-2. The instructions are kept for a second round.

`phase3/label_check_20261130-1639.csv` holds 50 events: all 24 that were not labelled
multi-author reference, plus 26 sampled from those that were. For each row, read the
span next to the source snippet and fill in the three `YOUR_` columns:

- `YOUR_source_type`: one of single-author prose, multi-author reference, quotation,
  legal/boilerplate, code, other (the spec's definitions, §5.1 step 4);
- `YOUR_generic_phrasing`: `y` if the span is ordinary wording any writer might
  produce, so that the match is probably coincidence and not recall. `corpus_count`
  helps: a span that occurs once is unlikely to be generic, one that occurs hundreds
  of times may be;
- `YOUR_notes`: anything odd, for example a span that is a list of names, or a source
  that is itself machine-generated.

Do not look at the `llm_` columns until you have decided. Report the agreement rate
per type and the share you judged generic. If agreement is poor, or many events are
generic, per-type contrasts should be dropped or the labels redone, and the generic
events should be excluded from E: say so before the frozen table is analysed.

### P3-3b. Label the remaining events generic or specific

The decision under P3-2 needs a hand label for generic phrasing on as many events as
possible; the LLM's flag is not usable. `phase3/generic_labels_<timestamp>.csv` holds
every event without one (167 at 22:55 on Mon 30 Nov: 119 of M_post first, then 48 of
M_base; a prompt's events are next to each other). One column to fill in, plus notes:

- `YOUR_generic_phrasing (y/n)`: `y` if the span is ordinary wording that any writer
  on the topic might produce, so the match is probably coincidence and not recall; `n`
  if it reads as a specific text (a distinctive sentence, a quotation, a definition
  copied word for word, a list in a fixed order). Use the same standard as in P3-3.
- `span_in_output` shows the span in double brackets inside the model's output;
  `corpus_count` is how often the span occurs in the corpus (once: unlikely to be
  generic; hundreds of times: may be); `source_snippet` is one corpus document that
  contains it, empty for 42 events.
- `YOUR_notes`: anything odd (a list of names, code, a title).

Aim for a few seconds per row and do not agonise: put `?` in the notes for the
doubtful ones. Save under the same file name and commit it. After the freeze,
`python scripts/generic_sheet.py` writes a new sheet with only the events added since.

### P3-4. Dry run on real events (waits for Phase 2)

Needs `data/phase2/axis.pt` and `data/phase2/token_signals/` from whoever runs Phase 2
(about 17 GB; they live on that person's pod), plus `events.jsonl`, `negatives.jsonl`,
`labels.jsonl`, `spans.jsonl` and `gens_olmo_post.jsonl` in `data/trackb/`.

```bash
python -m phase3.run collect locked decode
```

This code has only ever run on synthetic arrays, so expect the first real run to
fail somewhere. Things to check when it runs:

- the printed event count against the table: events without saved signals are skipped;
- the number of distinct groups (`n_groups` of each split in `decode.json`), and the size
  of every split, which `locked` prints;
- the per-position counts (`n`) in `locked.json`, especially before onset;
- that the memorization probe rises inside spans. That is not a finding, it is the
  sanity check that alignment is right; if it does not, stop and look at alignment
  before reading anything else.

Do the dry run on an early table, fix what breaks, and do not interpret the plots
until P3-1 is written down.

### What to hand back

- spec §6 filled in, with one "what would count against it" sentence per account
- agreed values in `phase3/config.yaml` and the spec's §5.3
- the filled label sheet, with agreement per type and the generic share
- after P3-4: a list of what broke and what the group and position counts were

`/\/\/\ PHASE 3 PREPARATION /\/\/\`

`\/\/\/ TRACK C: RQ5, RQ6 AND THE CHECKS (Tue 1 Dec) \/\/\/`

## 0b. Track C: what is left of Phase 3

For one person, in parallel with the steering run (track A) and Phase 4a/4b (track B).
Two parts that do not depend on each other: C1 needs a GPU pod of your own, C2 needs
only the files the pod person pushes. Sections 2 to 4 describe the stages; this is the
order to run them in.

Phase 1 is frozen (`phase1/snapshot/`: 484 events, 895 tested passages), so every run
below is a real one. `collect`, `locked` and `decode` have been run by the pod person;
`doc_prompts`, `doc_signals` and `docs` have never been run on real data, so expect
the first run to fail somewhere, fix it, and list what you changed.

### C1. RQ5 and RQ6 (your own pod, about an hour)

This part does **not** need the 17 GB of token signals, so it does not depend on the pod
person's volume. It needs the repository (which has `data/phase2/axis.pt` and
`controls.pt`), `memtest.jsonl` and `labels.jsonl` from the snapshot, and the instruct
model.

1. Start a pod with one GPU of at least 80 GB (the 32B model in bf16 is about 65 GB)
   and 100 GB of disk. The model (`allenai/OLMo-2-0325-32B-Instruct`, 61 GB) is
   downloaded from Hugging Face on first use; point `HF_HOME` at the large disk.
2. Set up:

   ```bash
   git clone git@github.com:Axelpuff/final-project-huang-qiu-soderquist-wei.git && cd final-project-huang-qiu-soderquist-wei
   uv venv && uv pip install -e '.[local,analysis,dev]'
   mkdir -p data/trackb && cp phase1/snapshot/*.json* data/trackb/
   export OPENROUTER_API_KEY=...        # in this shell only: do not write it to a file on the pod
   ```

3. Run, in this order:

   ```bash
   P=".venv/bin/python -m phase3.run"
   $P doc_prompts      # 16 requests to OpenRouter, under a cent. Writes data/phase3/doc_prompts.jsonl
   $P doc_signals      # GPU. 895 passages, each as raw text and after every pool prompt (~15,000 short passes)
   $P docs             # CPU. Writes rq5.csv, rq6.csv, fig_docs.png
   ```

   Read `doc_prompts.jsonl` before `doc_signals`: the prompts should read like ordinary
   user requests. `doc_signals` is resumable, but it redoes every passage if the pool
   changes, so do not edit the file after starting it.
4. What to expect, and what to check:
   - `doc_prompts` prints "16 passages in matched pairs" and "the pool has 16 prompts"
     (fewer only if two passages got the same prompt). If prompts are missing, run
     `doc_prompts` again before `doc_signals`: a passage whose reply came back empty is
     asked again. Phase 1 found 7 matched pairs
     under the raw format and 3 under the instruction format (the target was 10).
   - `docs` prints the number of passages with activations: it should be 895.
   - `rq5.csv`: the `matched` rows have n = 7 (raw) and n = 3 (instruct); the `all` rows
     compare 98 emitted with 12 (raw) or 3 (instruct) not emitted. Report the intervals as
     they are: this is underpowered and descriptive, not a test. For the chat context look
     at `prompt_min` and `prompt_max`: if they have opposite signs, say that the direction
     depends on the wording of the user prompt.
   - `rq6.csv`: use the `subset` scheme. The `source_type` scheme still uses the LLM
     labels that the hand check found unreliable (P3-2): do not report it.
   - `controls.pt` must have a register probe, or `docs` prints a WARNING and the adjusted
     RQ6 rows mean nothing. The file in the repository is the rerun of Tue 1 Dec.
5. Commit `data/phase3/doc_prompts.jsonl`, `rq5.csv`, `rq6.csv` and `fig_docs.png`
   (`git add -f`: `data/` is ignored). Leave `data/phase3/docs/` on the pod, it is large.

### C2. Check the main analysis (no GPU)

Needs the pod person to push `data/phase3/contrasts.csv`, `locked.json`, `decode.json`
and the `fig_*.png` files (`git add -f`), and the printed output of the three stages.
Section 3 says how to read them. Before anyone interprets a number, check:

- the event count `collect` printed against the table: 436 M_post events and 48 M_base.
  Events without token signals are skipped; if many are, the signals are from an older
  table and Phase 2's `token_signals` has to be rerun;
- any WARNING about `token_signals_base/` being tokenized differently (then
  `logprob_base` is not usable), or about a missing register probe;
- the size of each split `locked` printed, and `n_groups` in `decode.json`. The intervals
  depend on the number of groups, not of events;
- the counts `n` per position in `locked.json`, especially before onset;
- that `mem_probe` rises inside spans in `fig_locked_post.png`. That is not a finding, it
  is the check that alignment is right. If it does not rise, stop and say so.

Then write down, for the results table in spec §6: the headline `p` contrast (E − E⁻ at
onset, primary layer 38) with its interval, again as `p_noreg`, against the
random-direction range, and again without the hand-labelled generic events. 217 of the
484 events have a hand label (169 of the 436 M_post events: 110 specific, 59 generic); take
the number each of those rows rests on from `n` in `contrasts.csv`.

### Rules

- Never send requests to `api.infini-gram.io` from the pod (the rule at the top of §0).
- Do not change `phase3/config.yaml` after looking at an output. If something has to
  change, say what and why in the commit message.

`/\/\/\ TRACK C /\/\/\`

## 1. Inputs and when they arrive

Directories are taken from `phase2/config.yaml` (`phase1_dir`, `out_dir`), so the two
phases cannot disagree about them. Phase 3 only reads them.

| Input | From | When (see `phase1/README.md` §0.3) |
|---|---|---|
| `data/phase2/token_signals/<gen_id>.npz` | Phase 2 `token_signals` | Sunday night onward |
| `data/phase2/axis.pt`, `controls.pt` | Phase 2 `axis`, `controls` | axis frozen Monday evening; the register probe exists only once conversational prompts are matched |
| `data/phase2/token_signals_base/` | Phase 2 `base_logprob` | optional |
| `data/phase2/source_vectors.pt` | Phase 2 `source_vectors` | optional; only its human-writer vector is used |
| `events.jsonl`, `negatives.jsonl`, `labels.jsonl`, `spans.jsonl` | Phase 1 | refreshed about every 75 minutes; frozen Tuesday 10:30 (interim snapshot in `phase1/snapshot/` at 08:00) |
| `memtest.jsonl` | Phase 1 | Tuesday ~14:30 |

Every CPU stage recomputes from scratch, so rerun it whenever the tables or the
instruments change. Events without token signals for both their span and their
negative are skipped, and the event count is printed.

## 2. Commands

```bash
P="python -m phase3.run"                # --config phase3/config.yaml by default
$P collect locked decode                # CPU; rerun after every Phase 1 refresh
$P doc_prompts                          # LLM: needs OPENROUTER_API_KEY and memtest.jsonl; about 20 requests; resumable
$P doc_signals                          # GPU, M_post; resumable. About ten times the passes of one fixed prompt
$P docs                                 # CPU
```

`doc_signals` and `docs` read `data/phase3/doc_prompts.jsonl`: if `doc_prompts` is run on
another machine than the GPU's, copy that file over first, and keep it next to `docs/`.

| Stage | Writes (under `data/phase3/`) |
|---|---|
| `collect` | `events.npz`: per-event windows, span means, mean activations (schema in `locked.collect`) |
| `locked` | `contrasts.csv`, `locked.json`, `fig_locked_<group>.png`, `fig_contrasts.png`, `fig_layers.png` |
| `decode` | `decode.json` |
| `doc_prompts` | `doc_prompts.jsonl`: the prompt pool, one row per passage in a matched pair (`cand_id`, `prompt`, `reply` as it came, `model`) |
| `doc_signals` | `docs/<cand_id>.npz`: mean activation of each `memtest.jsonl` passage as raw text (`mean_raw`), after each pool prompt (`mean_chat_each`) and averaged over the pool (`mean_chat`) |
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
- **Groups.** `post` and `base` are the two arms; `post-base` is (E − E⁻ for M_post) −
  (E − E⁻ for M_base) on the prompt types the base arm was run on. The M_post events are
  also split three ways (`decode.splits`; the decision under P3-2):

  | Groups | Events |
  |---|---|
  | `post:code`, `post:prose` | `labels.jsonl` `source_type` is `code`; any other label. Unlabelled events are in neither |
  | `post:dup_low`, `post:dup_high` | `count` in `events.jsonl` at or below the median over the M_post events that were collected; above it |
  | `post:generic`, `post:specific` | hand label `y`; `n` (any case), from the column `YOUR_generic_phrasing (y/n)` of every `label_check_*.csv` and `generic_labels_*.csv` in `label_dir`. A blank cell, or any other value, is unlabelled and in neither |

  A half is reported if it has at least `min_group_events` events (8), whatever the size of
  the other half. `locked` prints the size of every half, reported or not, and `n` in
  `contrasts.csv` and `n_events` in `locked.json` give it again. A half with fewer than
  `min_count` events (code: 9) gets its contrasts but no trajectory figure, since no
  window position would reach `min_count`. With the 9 code events in 3 event groups, read
  `post:code` as an interval and ignore its p-value.
  `post:<type>` is one LLM-labelled source type with at least `min_type_events` events:
  exploratory, the labels did not hold up (P3-2).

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
| `type_true` | one-vs-rest score for the event's own LLM-labelled source type, held out (exploratory, as the labels are) |
| `logprob`, `entropy` | of the arm's own model (no layer) |
| `logprob_base` | M_post's generation scored by M_base, where Phase 2's `base_logprob` was run. A file whose tokens are not those of `token_signals/` is not used; `collect` prints how many |

The contrast is paired by `event_id`: (mean of the signal over the span) − (mean over
the matched negative window), averaged over events.

Controls reported next to every `p` result:

- **Random-direction null.** The same contrast for Phase 2's 100 random unit directions:
  their central 95% range (`null_lo`, `null_hi`) and the share at least as extreme as
  the axis (`null_p`). It asks whether the axis is special, not whether the effect is
  zero: if reproduction moves the residual in *any* direction, random directions move too.
- **Register.** The `register` contrast itself, and `p_noreg`. If `p` moves and `p_noreg`
  does not, the effect is register (threat T2). While `controls.pt` has no register probe
  (`register: None`, as on Mon 30 Nov) neither exists: `collect`, `locked` and `docs`
  print a warning, the rows are absent, and RQ6's "adjusted" model has no register term.

**Held-out readouts.** Phase 2's memorization probe and source vectors are fitted on the
same events they would be evaluated on here. With a few thousand dimensions and about a
hundred events, an in-sample direction separates anything. So `collect` refits both in
folds and applies to each event only a probe that never saw its group. `mem_probe`
rising inside spans is still what the probe was trained to do; it validates `m_t` and
is not a finding. Its shape around onset and offset is the informative part.

### RQ3: decoding the splits

The source type cannot be decoded: it cannot be labelled (P3-2). What is decoded instead
is each of the three binary splits of section 3, code vs. prose, few vs. many copies and
generic vs. specific, and nothing else: the multi-class source-type probe was removed
rather than kept next to them, because its two usable classes (multi-author reference,
single-author prose) are the distinction the decision dropped, and one binary code path
is simpler to check than a binary and a multi-class one. `decode.json` has one entry per
split; a split is skipped, with the reason and the class sizes, if either class has fewer
than `min_group_events` events.

One sample per event (mean activation over the span), a logistic probe with Phase 2's
`C`, fitted on the other folds, per layer.

- **Statistic: held-out AUROC** (chance 0.5), not accuracy. The classes are very unequal
  (9 code events against 128) and the probe has thousands of dimensions for about a
  hundred events, so with `C` = 0.01 every held-out score lies on the majority side of the
  threshold: balanced accuracy is exactly 0.5 however well the classes separate.
  `balanced_acc` is still in `decode.json` for reference and must not be read as
  "not decodable".
- **Within folds.** The AUROC counts only pairs of events from the same fold. Each fold is
  scored by its own probe, and a fold that holds few events of a class is scored by a probe
  trained on many, with a higher intercept; pooling the scores of all folds put pure noise
  at 0.15 to 0.4 in the tests. A fold without both classes contributes nothing (code sits
  in 3 event groups, so in at most 3 folds).

Baselines:

- **shuffled labels**: the same pipeline with the labels permuted (primary layer,
  `decode.n_perm` times), giving `p_shuffled`. Labels move between event groups, not
  between events: each group's labels go as a block to a random group of the same size,
  because labels and activations are both clustered by group and shuffling single events
  gives too narrow a null. A group whose size no other group has keeps its labels (about
  2 of 31 groups on the snapshot), which makes the test slightly conservative;
- **matched negatives**: the same pipeline on the negative windows, labelled with their
  event's class. Negatives share the prompt, so this is what topic alone gives away.
  The claim "decodable during reproduction" rests on `span_minus_negative`, with its
  group-bootstrap interval.

For code vs. prose the negative baseline will be high: all code events come from tutorial
prompts. Authors are not decoded: at 60–120 events almost none recurs.

### RQ5: emitted versus memorized-not-emitted

`doc_prompts` builds the prompt pool of the assistant-turn context (P3-2, "Decision on
RQ5's assistant-turn context"). For each passage in a matched pair (below), under either
memtest format, it sends `docs.prompts.request` to `docs.prompts.model`: which user
message would most plausibly produce this passage as the reply? The answers go to
`doc_prompts.jsonl`, and that file is the pool: empty replies and repeated prompts are
left out, a passage that has a prompt is never asked about again (one whose reply came back
empty is asked again on the next run), and a row added by hand is part of the
pool. If no passage is in a matched pair the pool is empty, `doc_prompts` says so, and
`doc_signals` stops before loading the model. The only way on is then to write prompts
into the file by hand; nobody has decided what they should be.

`doc_signals` teacher-forces each passage (`prefix` + `reference`, about 100 Llama
tokens) under two contexts: `raw` (plain text) and `chat` (the assistant's turn after a
user prompt, once for every prompt of the pool), and stores the mean residual over its
tokens: for `chat`, under each prompt and averaged over the pool. `p̄(d, chat)` is the
pool average. `p̄(d, c)` is the stored mean projected on the axis, so a changed axis needs
no new GPU pass. Every cache file records the pool it was made with: `doc_signals` makes
a passage again if the pool has changed, and `docs` refuses to mix pools.

`docs` then compares, among passages memorized under each memtest prompt format,
emitted minus not emitted: over the matched pairs of `phase1.report.matched_pairs`
(same subset, duplication decade and length octave), and over all memorized passages
unmatched. Phase 1 expects about 10 pairs: this is underpowered and should be reported
that way. Chat-context rows also have `prompt_min` and `prompt_max`: the same difference
under one pool prompt at a time, smallest and largest. If that range crosses zero, the
sign of the difference depends on the wording of the user turn.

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
  resampled or held out. In RQ3 a resample that has lost one class has no AUROC and is
  left out of the interval.
- **Multiple comparisons: Holm**, within each output table, over the rows at the primary
  layer (`axis.pt["primary_layer"]`) plus the signals that have no layer; column
  `p_holm`. In `contrasts.csv` that family includes the rows of the split groups and of the
  exploratory `post:<type>` groups, so every added group makes the correction stricter
  for the headline rows; whether to correct the headline contrasts on their own is open
  (section 7). In `rq6.csv` the family is the class terms of the adjusted models. Other
  layers are a sensitivity check and are not corrected.

## 5. Decisions taken for the spec's TBDs

All are in `config.yaml`. Agreed on Tue 1 Dec (P3-2).

| TBD | Value | Why |
|---|---|---|
| Window ±w | 30 tokens | spans are ~20 tokens and outputs ≤ 300, so most events have full history |
| Bootstrap unit | event groups, not single events | see above; stricter than the spec's "over events" |
| Multiple-comparison correction | Holm, per table, primary layer | controls family-wise error without assuming independence |
| Event splits | code vs. prose, duplication at the median, hand-labelled generic vs. specific | decided Mon 30 Nov (P3-2): the LLM's other source types cannot be labelled |
| Duplication cut | median `count` of the collected M_post events; ties go to `dup_low` | two halves of similar size without choosing a number (8 on the snapshot: 74 / 63) |
| Events a half of a split needs | 8 (`min_group_events`), also per class in RQ3 | lets the 9 code events in; below that a mean and its interval say little |
| Events an LLM source type needs | 15 (`min_type_events`) | exploratory rows only |
| RQ3 target | the three binary splits; no source type, no author | types cannot be labelled, authors do not recur |
| RQ3 statistic | held-out AUROC within folds; balanced accuracy for reference | accuracy is at chance by construction at 9 vs. 128 with d ≫ n |
| RQ3 label shuffle | between event groups of equal size | labels are clustered by group |
| Other spans inside a window | cut out if `event`, `boilerplate` or `prompt_copy`; `short` matches kept | a baseline should not contain reproduction; short matches are everywhere |
| RQ5 "assistant turn" context | a pool of LLM-generated user prompts, one per passage in a matched pair (about 20); every passage after every pool prompt; `p̄` averaged over the pool | decided Tue 1 Dec (P3-2, "Decision on RQ5's assistant-turn context"); replaces the one user turn "Write a short passage." |
| RQ5 extra context `chat_generic` | the passage after "Write a short passage about a subject of your choice."; reported next to `chat`, never averaged into it | added Tue 1 Dec before `doc_signals` ran (see the addition under "Decision on RQ5's assistant-turn context") |
| Model that writes the prompts | `openai/gpt-6-luna`, temperature 0 | not `openai/gpt-4.1-mini`, Phase 2's judge: that choice was probably a mistake, and luna is used from now on (spec T14) |
| Request to that model | `docs.prompts.request`: the everyday user message that would most plausibly produce the passage as the reply, in one or two sentences | written with the code; not checked against real passages |
| `p̄` tokens | all tokens of prefix + reference except the first 4 | the first positions have atypical residuals |
| RQ6 sampling scheme | none of its own: the passages Phase 1 tested | no corpus queries are available for a new sample |
| RQ6 classes | corpus subset; LLM-labelled source type (exploratory) | what exists for these passages |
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
- decoding finds a planted split in spans and not in negatives; with 60 events against 10
  in 2000 dimensions the AUROC finds it while balanced accuracy is exactly 0.5; the
  within-fold AUROC and the group shuffle by hand;
- the splits by hand, on the Phase 1 snapshot and on the checked-in label sheets; a half
  below `min_group_events` is not reported;
- the warnings: no register probe (and the stages still run), M_base files with other
  tokens, a missing or empty `memtest.jsonl` (the model is not loaded, nothing is written);
- RQ5 and RQ6 recover planted coefficients, and the range over prompts a planted one;
  `doc_signals` equals direct calls of `phase2.acts.project`, for the raw context and for
  every prompt of the pool, on a tiny random model;
- the prompt pool: one request per passage in a matched pair and for no other, nothing
  asked twice, empty and repeated replies left out; a cache made with another pool is made
  again by `doc_signals` and refused by `docs`; with no pair or no pool, that is said and
  the model is not loaded;
- the whole CLI end to end, with source-type names that contain a slash and a space,
  and with the Phase 1 files unchanged afterwards.

Not tested: anything on real events, real activations or the 32B model; run time and
memory at full scale; whether the figures read well with real noise; the request to the
prompt-writing model, which the tests replace and which has never been sent.

## 7. Not settled yet

Accepted on Tue 1 Dec (P3-2) as limitations to state in the write-up. None of them is to
be changed before the real run.

- **The axis on M_base.** The `base` group projects M_base activations on an axis
  extracted from M_post. This assumes the two checkpoints share a residual basis, which
  nobody has checked. Phase 2 extracts no base-model axis.
- **Too few base events.** 120 base generations may yield a handful of events; the
  `post-base` row may be uninformative.
- **Negatives are matched on prompt, length and position only.** A difference in `p`
  between a span and its negative can still be content. `p_noreg` addresses register
  only as far as one linear probe captures it.
- **Label leakage through the prompt in RQ3.** Folds hold out whole prompts, and the
  negative baseline measures what the prompt gives away. Code is confounded with the
  prompt type (tutorial prompts only), so a high span AUROC for code means little unless
  `span_minus_negative` is above zero.
- **The Holm family of `contrasts.csv`** now also holds the six split groups. Spec §6 now
  names the headline contrast (Δp at onset: the `p` row of group `post`), but the family
  in the code is unchanged; read `p_holm` as conservative.
- **Small halves.** `post:code` is 9 events in 3 event groups. On the frozen table 169 of
  the 436 M_post events have a hand label (59 generic, 110 specific); `post:generic` and
  `post:specific` cover those only.
- **RQ5 text.** Phase 1 decoded prefix and reference separately, which loses the space
  between them; `docs.doc_text` puts one back by rule. It is wrong when a word is split
  across the two, and it adds no space before a reference that starts with an opening
  bracket or quote. One token in about a hundred.
- **RQ5 with the assistant-turn context** depends on the user turns chosen. It is now an
  average over a pool of prompts (P3-2), all written by one model from one request, for
  the paired passages only (about 20); nobody has read them against real passages yet.
  `prompt_min` and `prompt_max` in `rq5.csv` show how far single prompts move the result;
  RQ6 has no such range. A paired passage's own prompt is in its average; leaving it out
  is possible from the cache and not written.
- **Backlog from the code review of Tue 1 Dec** (not fixed; state with the results):
  - *RQ5, unmatched comparison in the chat context.* A paired passage's own prompt is in
    the pool. Under the instruction format all 3 memorized passages that were not emitted
    are paired, against 5 of the 98 emitted ones (raw format: 7 of 12 against 7 of 98),
    so the `all` chat rows mix emission with "was this passage's own prompt in the
    pool". Report the `matched` rows; give the `all` chat rows with this caveat or not
    at all.
  - *RQ5 intervals at n = 3 and n = 7 pairs* are too narrow: the bootstrap standard error
    of a mean is smaller than the sample one by √((n − 1)/n) (18% at n = 3, 7% at n = 7).
    Say so, and read the n = 3 interval as the range of the resampled means.
  - *`docs/` cache and `docs.skip_tokens`.* The cache is keyed on the prompt pool only:
    delete `data/phase3/docs/` if `skip_tokens` is ever changed.
- **RQ6 is not a stratified sample of D.** The passages are those Phase 1 drew through
  seed n-grams from the model's own output, plus emitted documents. Class coefficients
  describe that sample.
- **RQ6 bootstrap** refits the regression on each resample; with a class near the
  minimum size a resample can lose it, which pulls that coefficient towards zero.
- **p-values use a t approximation** to the bootstrap distribution. With fewer than
  about 20 groups, read the intervals instead.
- **Predictions (spec §6)** were filled in on Tue 1 Dec (P3-1), as directions without
  sizes.
- **Trajectory figures show one layer** (the primary one). Other layers are in
  `locked.json` and `fig_layers.png` (contrasts only).
