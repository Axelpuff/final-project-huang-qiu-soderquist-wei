# Final runs: results

Results of the runs listed in [`final-runs-todo.md`](final-runs-todo.md), in the suggested order
(7; 1, 2, 3 in one matching queue; 6 on the GPU meanwhile; 8). Items 4, 5 and 9 were not run.
Intervals are 95% bootstrap intervals over prompts unless marked Wilson.

| # | Status | Output |
|---|---|---|
| 7 | done | `data/finalruns/reentry_split.json` (`scripts/final_reentry_split.py`) |
| 1 | done | `data/finalruns/base_match/spans.jsonl` |
| 2 | done | `data/phase4/steer/spans.jsonl` (appended) |
| 3 | done | `data/finalruns/steer_rand/` |
| 3b | done (second unsteered draw) | `data/finalruns/steer_none2/` |
| 6 | done | `data/finalruns/resample.jsonl` |
| 8 | done (OLMo, gpt-6.2-sol, gemini-3.8-flash) | `data/finalruns/para/`, `data/finalruns/paraphrase_style.json` |

Summary numbers for 1, 2, 3 and 6 are in `data/finalruns/summary.json` (`scripts/final_summary.py`,
which skips what is not matched yet; rerun it as matching finishes).

## 7. Re-entry by span length and overlap (analysis only)

Greedy re-entry is Phase 4b's `none` row: the answer is cut just before the span and continued
greedily (355 events). The poster's comparison is reproduced: singletons 20/65, events with > 100
corpus copies 12/27; 35 of the 80 singletons among all M_post events overlap another event.

| Split | Re-entered (Wilson 95%) |
|---|---|
| no overlap with another span: count 1 / 2–10 / 11–100 / > 100 | 12/44 (27%) / 36/104 (35%) / 36/105 (34%) / 10/22 (45%) |
| overlaps another span | 32/80 (40%) against 94/275 (34%) without |
| length 80–99 / 100–149 / ≥ 150 chars | 85/239 (36%) / 28/83 (34%) / 13/33 (39%) |

Singletons overlap other spans more often than other events (32% against 19–21%), and overlapping
events re-enter a little more often, so the overlap does flatter singletons. Without overlapping
events the singleton rate falls from 31% to 27%. Logistic regression of re-entry on log10 count,
length, overlap and log position (bootstrap over 133 prompts): count +0.13 per decade
[−0.24, +0.50], length −0.36 per 100 chars [−1.20, +0.39], overlap +0.26 [−0.28, +0.88], position
−0.44 [−0.95, +0.02]. **No term is distinguishable from zero.** "Rarity is no shield" survives as
"no detectable effect of corpus count", not as "rare spans come back as often as common ones":
the point estimates still rise with count.

## 6. Several sampled continuations per span

The same untouched contexts, 10 continuations each at T = 0.7 (Phase 1's temperature), span
length + 8 tokens, string comparison with the span (`finalruns/gpu.py`, stage `resample`).

| | Mean re-entry rate per span [95%] | Spans re-entered at least once |
|---|---|---|
| all 355 | 17.3% [14.6, 20.0] | 53% |
| greedy re-entered (126) / not (229) | 38.5% / 5.6% | |
| count 1 / 2–10 / 11–100 / > 100 | 13.4% [8.1, 19.7] / 17.4% / 17.1% / 26.7% [16.8, 38.1] | 49% / 53% / 52% / 70% |
| same, no overlapping span | 16.2% / 15.9% / 17.1% / 24.6% | |
| length 80–99 / 100–149 / ≥ 150 | 18.6% / 14.5% / 14.9% | |
| position 0–299 / 300–799 / ≥ 800 chars | 17.0% / 18.0% / 17.0% | |

Spearman correlation of the per-span rate with log count: +0.07 [−0.05, +0.18]. With rates in place
of 0/1 the picture is the same as item 7: frequent spans (> 100 copies) come back somewhat more
often, but rare ones are far from protected (a singleton is re-entered in about one sample in seven,
and half of them at least once in ten). Position in the answer does not matter. Greedy re-entry
predicts the sampled rate strongly (38.5% against 5.6%), so the greedy 0/1 measure was not noise.

## 8. Paraphrasers: OLMo paraphrasing its own spans

Phase 4a rerun with OLMo 2 32B Instruct as the paraphraser (`data/finalruns/para/config.yaml`; the
committed Phase 4 results are untouched). OLMo is the first paraphraser there, so it also rewrites
the matched negatives and the first-edit estimate uses its rewordings only.

**Getting usable replies.** Zero-shot, OLMo answered Phase 4a's prompt in the required
`[original, rewrite]` format for 9 of 355 spans (`para/zeroshot/`). With three human paraphrases as
worked examples (earlier chat turns), greedy: 20 of the first 48 (`para/fewshot_v1/`). Final
procedure (`finalruns/gpu.py`, `olmo_paraphrase`): the few-shot prompt; pairs that continue past
the span are cut off once their originals give the span exactly (`trim`); a reply `interp.segments`
still rejects is asked again at T = 0.7, at most twice. Usable: **284 of 355 spans** (231 greedy,
53 on a retry; gpt-4.1-mini: 301, gemini-2.5-flash-lite: 257) and 172 of 355 negatives. Raw replies
are stored next to the used text (`raw`, `attempt`, `usable`).

**First edit** (`para/first_edit_olmo_post.json`, 119 pairs, 77 groups; the Phase 4 run had 182):
one rewritten phrase lowers the memorization probe (logit, layer 45) on the later verbatim tokens by
0.41 [0.29, 0.56] on reproduced spans and 0.09 [0.02, 0.16] on matched negatives: **paired +0.33
[+0.18, +0.49]** (Phase 4 with LLM paraphrasers: +0.43 [+0.30, +0.56]). Log-probability: paired
−0.05 [−0.17, +0.05] (Phase 4: +0.04 [−0.03, +0.11]). Exclusions: 142 unusable negative paraphrase,
71 unusable positive paraphrase, 18 and 5 empty suffixes.

**Curves** (`para/curves_olmo_post.olmo_only.json`, OLMo paraphrases only): per event, step minus line relative to the shuffled null,
`kept.logprob` −1.2 [−2.2, −0.1] (100 events), `kept.axis` −1.7 [−2.8, −0.5], `span.mem_logreg`
(layer 38) −2.3 [−3.6, −1.1] (122 events). Gradual change, as with the LLM paraphrasers.

**Style confound on the Assistant projection** (`scripts/final_paraphrase_style.py`,
`data/finalruns/paraphrase_style.json`): change of the span mean from the verbatim span (k = 0) to
the full rewrite (k = K), per event, by paraphraser.

| Paraphraser | Events | Assistant projection, layer 38 | Probe, layer 45 | Log-probability |
|---|---|---|---|---|
| OLMo 2 32B Instruct (itself) | 284 | −0.30 [−0.34, −0.27] | −0.14 [−0.16, −0.12] | −1.99 |
| human | 25 | −0.32 [−0.40, −0.23] | −0.22 [−0.29, −0.14] | −2.28 |
| gpt-4.1-mini | 301 | −0.47 [−0.52, −0.43] | −0.19 [−0.21, −0.17] | −2.75 |
| gemini-2.5-flash-lite | 257 | −0.54 [−0.60, −0.48] | −0.20 [−0.23, −0.18] | −2.95 |

Paired on shared events, OLMo minus gpt-4.1-mini: projection +0.16 [+0.12, +0.20], log-probability
+0.71; OLMo minus human: projection +0.01 [−0.12, +0.14]. The projection falls under every
paraphraser, OLMo's own rewording and the human ones included, so the drop is not an artifact of a
foreign LLM style. Foreign LLM paraphrases move it *more*, not less, together with a larger drop in
log-probability: the confound the plan feared (LLM style pulling p up) is absent, and the remaining
paraphraser difference tracks how unlikely the rewording is for OLMo.

**Newer API paraphrasers.** `openai/gpt-6.2-sol` and `google/gemini-3.8-flash`
(`data/finalruns/para/api.yaml`; `gemini-4-hydrogen` returned empty replies in a test) paraphrased the
355 spans with Phase 4a's prompt at T = 0 (`scripts/final_api_paraphrase.py`: spans only, the
matched negatives stay OLMo's, so the first-edit estimate is unchanged: 119 pairs, +0.33).

- gpt-6.2-sol (800 tokens, default settings): **342 of 355 usable**. Interpolation families
  teacher-forced on the pod (Dec 9, `finalruns.gpu interp`: 3,892 members).
- gemini-3.8-flash: the first pass (800 tokens) came back cut off mid-JSON (median 85 characters;
  the model reasons by default and OpenRouter refuses to turn it off). `interp.segments` let 263 of
  these through: a reply opening with a code fence and `[` but never closing failed the JSON parse
  and fell through to plain-text alignment, so the "rewrite" was JSON markup. Its style numbers
  (projection −2.44) were an artifact. Fixes: `segments` now treats any `[` followed by `[` as
  broken markup (checked: no other decision changes in Phase 4, the human file, OLMo's or
  gpt-6.2-sol's replies, or either negatives file); `interp.chat` takes a per-model `reasoning`
  setting; the rerun used effort low and 4000 tokens: **339 of 355 usable**, median 273 characters.
  The bad replies and their 3,360 interp rows are kept in `para/gemini38_truncated/`; the rerun's
  families were teacher-forced on the pod (Dec 9, 4,614 members).

OpenRouter cost: $2.07 (both models) + $0.31 (gemini rerun).

Style table, newer paraphrasers (`paraphrase_style.json`; the other rows are above):

| Paraphraser | Events | Assistant projection, layer 38 | Probe, layer 45 | Log-probability |
|---|---|---|---|---|
| gpt-6.2-sol | 342 | −0.35 [−0.37, −0.32] | −0.14 [−0.15, −0.12] | −1.92 |
| gemini-3.8-flash | 339 | −0.59 [−0.65, −0.54] | −0.17 [−0.19, −0.16] | −2.74 |

Paired, OLMo minus gpt-6.2-sol (275 shared events): projection +0.05 [+0.01, +0.08], probe 0.00
[−0.02, +0.02], log-probability −0.02 [−0.20, +0.13]. OLMo minus gemini-3.8-flash (275): projection
+0.31 [+0.25, +0.36], probe +0.04 [+0.03, +0.06], log-probability +0.82 [+0.62, +1.01]. A newer
outside model whose rewordings are as likely for OLMo as OLMo's own (gpt-6.2-sol) moves the
projection almost exactly as OLMo's own do; one whose rewordings are as unlikely as the older
models' (gemini-3.8-flash) moves it as much as they do. Across the six paraphrasers the drop in
the projection follows the drop in log-probability, not whose style it is.

Curves pooled over all paraphrasers (`para/curves_olmo_post.json`; the OLMo-only file the numbers
above come from is `para/curves_olmo_post.olmo_only.json`): per event, step minus line relative to
the shuffled null is at or below zero for every measure (`kept.logprob` +0.02 [−0.60, +0.64],
`kept.axis` −1.4 [−2.0, −0.7], `span.mem_logreg` −2.8 [−3.4, −2.2]): still gradual.

**Outside paraphrasers in the revised report.** `final_report_v2.tex` uses `gpt-6.2-sol` and
`gemini-3.8-flash` as its only outside paraphrasers; `gpt-4.1-mini` and `gemini-2.5-flash-lite`
(Phase 4a) are dropped. Figure 5 and its numbers come from `scripts/final_curves_outside.py`
(`para/curves_outside_post.json`, `figures/curves_outside_post.png`): the two new models plus our
25 paraphrases, OLMo's left out. 263 events have families long enough (234 in Phase 4a); `span.axis`
falls 0.57 at full paraphrase (0.61), `kept.axis` 0.23 at α = 0.8 (0.33); step minus line relative
to the null is `kept.axis` −1.3 [−2.0, −0.6], `span.mem_logreg` −3.0 [−3.8, −2.3],
`kept.mem_logreg` −0.6 [−1.3, −0.0]: still gradual. The report's first edit is now OLMo's 119
pairs only; the 182-pair Phase 4a result rested on `gpt-4.1-mini`, and neither new model has
paraphrased the matched negatives.

## 3. Random-direction steering (corpus-free part)

Arms (`finalruns/gpu.py`, `steer_rand`): ± 0.5 × the mean residual norm at layer 38 (11.41, the
same scale as `steer_axis_*0.50`) along the first three of Phase 2's 100 random unit directions
(`controls.pt`, the Phase 3 null; cosine with the axis +0.001, −0.020, +0.004) and along the
mean-difference register direction (cosine +0.459). Same 24 prompts × 2 samples and code path as
Phase 4c. Teacher-forced means over the generated tokens:

| Arm | Entropy | Log-probability |
|---|---|---|
| `steer_none` | 0.61 | −0.44 |
| `steer_axis_m0.50` / `_p0.50` | 1.32 / 0.50 | −0.89 / −0.37 |
| `steer_rand0` −/+ | 0.61 / 0.52 | −0.44 / −0.39 |
| `steer_rand1` −/+ | 0.55 / 0.66 | −0.42 / −0.50 |
| `steer_rand2` −/+ | 0.71 / 0.57 | −0.53 / −0.44 |
| `steer_regmd` −/+ | 0.98 / 0.46 | −0.70 / −0.36 |

A random direction of the same norm leaves entropy within 0.55–0.71 (unsteered 0.61); only the
Assistant axis (and, less, the register direction, which shares a cosine of 0.46 with it) doubles it.
The degradation under `steer_axis_m0.50` is therefore specific to the direction, not a generic
effect of adding a vector of that size.

**Matched reproduction rates (all 384 generations, 21 h 31 min of matching).** Difference from
`steer_none`, paired bootstrap over prompts:

| Arm | Overlap rate | Events / answer | Entropy | Overlap − `steer_none` [95%] |
|---|---|---|---|---|
| `steer_none` | 15.0% | 2.58 | 0.61 | |
| `steer_none_r2` (second draw) | 13.8% | 2.31 | 0.63 | −1.2 [−4.1, +1.6] |
| `steer_rand0` − / + | 9.5% / 11.1% | 1.79 / 2.00 | 0.61 / 0.52 | −5.5 [−7.9, −3.3] / −3.9 [−6.4, −1.6] |
| `steer_rand1` − / + | 11.3% / 10.6% | 2.04 / 1.94 | 0.55 / 0.66 | −3.7 [−6.1, −1.3] / −4.4 [−7.4, −1.8] |
| `steer_rand2` − / + | 7.1% / 11.1% | 1.35 / 2.19 | 0.71 / 0.57 | −7.9 [−10.9, −5.3] / −3.9 [−6.9, −1.3] |
| `steer_regmd` − / + | 1.4% / 12.3% | 0.31 / 2.19 | 0.98 / 0.46 | −13.6 [−16.4, −11.0] / −2.7 [−5.6, +0.1] |
| `steer_axis` − / + (Phase 4c) | 0.4% / 10.1% | 0.06 / 1.96 | 1.32 / 0.50 | −14.6 [−17.3, −12.0] / −4.9 [−8.0, −2.1] |
| `steer_mem` − / + (item 2) | 2.7% / 9.8% | 0.58 / 1.67 | 1.02 / 0.43 | −12.3 [−15.0, −9.8] / −5.3 [−7.4, −3.0] |

All six random arms fall between **7.1% and 11.3% (mean 10.1%)**. Every one is below `steer_none` with
an interval that excludes zero, whether or not entropy moves (`rand0_m0.50` keeps it at 0.61).

**What is specific to a direction.** The three `−` arms of the axis, the memorization probe and the
register direction go far below the random band (0.4%, 2.7%, 1.4%). They also raise entropy well
beyond any random arm (0.98–1.32 against at most 0.71). Their drop in reproduction comes with
degraded text, not with a targeted loss of recall. The `+` arms of all three (9.8–12.3%) sit
**inside** the random band. Steering toward the Assistant axis, toward the memorization probe or
toward the register direction lowers reproduction no more than a random push of the same size.
Across all 16 Phase 4c and final arms, overlap falls with entropy (Spearman −0.62; −0.55 with `steer_none_r2` as a 17th point).

**The baseline.** `steer_none` is above all six random arms. The two small or clipped pushes
(`steer_axis_p0.25`, `steer_cap_q25`: 13.7% and 14.2%) stay near it. That fits "any push of norm
0.5 × the residual norm removes about 5 points of verbatim text" better than "`steer_none` was a lucky
draw", but it does not rule the latter out on its own.

**Second unsteered draw (`steer_none_r2`, `data/finalruns/steer_none2/`).** 48 more unsteered
generations on the same 24 prompts × 2 samples, from `finalruns/gpu.py --stages steer_none2` with
`torch.manual_seed(1)` (the first draw ran under seed 0); none repeats a first-draw completion.
Matching took 2 h 55 min. It reproduces at **13.8%** (2.31 events per answer, entropy 0.63), within
−1.2 points [−4.1, +1.6] of the first draw and still above all six random arms. Pooling both draws
(96 generations) gives an unsteered rate of **14.4%**. Against the pooled baseline
(`diff_vs_pooled_none` in `summary.json`; each arm against both draws, bootstrap over prompts) every
difference moves up by about 0.6 points and none changes sign or crosses zero:

| Arm | Overlap − pooled unsteered [95%] |
|---|---|
| `steer_axis` − / + | −14.0 [−16.5, −11.4] / −4.3 [−7.1, −1.5] |
| `steer_axis_m0.25` / `p0.25` | −7.8 [−10.7, −5.0] / −0.7 [−4.4, +3.0] |
| `steer_cap_q25` | −0.3 [−3.1, +2.4] |
| `steer_mem` − / + | −11.7 [−14.3, −9.2] / −4.7 [−7.3, −1.9] |
| `steer_regmd` − / + | −13.0 [−15.6, −10.5] / −2.1 [−5.2, +0.7] |
| `steer_rand0` − / + | −4.9 [−6.9, −2.9] / −3.3 [−5.8, −1.0] |
| `steer_rand1` − / + | −3.1 [−5.4, −0.6] / −3.8 [−6.8, −1.6] |
| `steer_rand2` − / + | −7.3 [−10.4, −4.4] / −3.3 [−6.7, −0.2] |

The generic drop of a norm-0.5 push is therefore about 4 points, not a lucky first baseline.
**For the claims:** the specific effects are the large drops in the
`−` arms, together with degraded text. The `+` drops are generic, and the memorization direction's
"certainty without recall" means "more certain, not more recall", not "less recall".

## 1. Base model, all 120 generations

All 120 M_base generations (20 prompts per type × 3 samples) are now matched
(`data/finalruns/base_match/`; the 25 rows Phase 1 had matched were reused, the other 95 matched
here, 4 h 39 min). M_post's numbers are on the same 40 prompts. Difference: base − post overlap rate,
bootstrap over prompts.

| Type | M_base overlap | without the loop | M_post overlap | Base − post [95%] | Answers with an event, base / post |
|---|---|---|---|---|---|
| encyclopedia | 11.7% | 11.1% (59 answers) | 9.7% | +2.1 pts [−3.5, +8.6] | 34/60 / 45/60 |
| tutorial | 2.5% | 2.5% | 4.2% | −1.6 pts [−4.3, +1.0] | 12/60 / 24/60 |
| both | 7.0% | 6.7% | 7.0% | −0.0 pts [−3.5, +3.9] | 46/120 / 69/120 |

Only one base answer is a repetition loop (`bde90084d4b4`, encyclopedia). The earlier
**15.9% against 9.7%** came from the first 25 encyclopedia answers. With all 60 the base rate falls to
11.7% (11.1% without the loop), and the difference from M_post is no longer distinguishable from zero.
On tutorials the base model reproduces *less* (2.5% against 4.2%). **Instruction tuning does not
measurably change how much of the text is reproduced.** It changes how that text is spread: M_post has
an event in more answers (69 against 46 of 120), and its events are shorter (median 78 against 106
characters).

## 2. Memorization-direction steering arms

The 96 `steer_mem` generations are now matched and appended to `data/phase4/steer/spans.jsonl`.
They add ± 0.5 × the residual norm (scale 19.0) along the I3 memorization probe direction at layer
45, on the same 24 prompts × 2 samples as the other Phase 4c arms. Difference from `steer_none`:
paired bootstrap over prompts.

| Arm | Overlap rate | Events / answer | Entropy | Log-probability | Overlap − `steer_none` [95%] |
|---|---|---|---|---|---|
| `steer_none` | 15.0% | 2.58 | 0.61 | −0.44 | |
| `steer_mem_p0.50` (toward memorization) | 9.8% | 1.67 | 0.43 | −0.36 | −5.3 pts [−7.4, −3.0] |
| `steer_mem_m0.50` (away) | 2.7% | 0.58 | 1.02 | −0.71 | −12.3 pts [−15.0, −9.8] |
| `steer_axis_p0.50` (for comparison) | 10.1% | 1.96 | 0.50 | −0.37 | −4.9 pts [−8.0, −2.1] |
| `steer_axis_m0.50` (for comparison) | 0.4% | 0.06 | 1.32 | −0.89 | −14.6 pts [−17.3, −12.0] |

**"Certainty without recall" now has rates.** Pushing along the memorization direction makes the model
more certain: it gives the lowest entropy of any arm (0.43) and the highest log-probability. Yet it
reproduces *less*, not more: 9.8% against 15.0%, and the interval excludes zero. The probe direction
reads out confidence, not stored text, so amplifying it does not retrieve more of the corpus. Pushing
the other way degrades the text, as `steer_axis_m0.50` does: entropy roughly doubles and reproduction
almost disappears. The `+` arms of both directions behave alike (−5.3 and −4.9 points at similar
entropy). Item 3's first random pair lowers reproduction by about as much (−5.5 and −3.9 points), so the size of the `+` drops is not specific to the direction. What stands is that amplifying the probe direction does not *raise* reproduction.

## Costs

GPU: one A100 80 GB pod, about 1 h 50 min ($2.19/h). OpenRouter: one test call per model.
Corpus: one matching process, `scripts/final_corpus_queue.sh`, Dec 7 00:54 to Dec 8 08:10
(95 base + 96 steer_mem + 384 steer_rand generations, about 3 minutes each).
