# Final runs: to-do

What is left to run before the results are final. Matching against the corpus is the
bottleneck: the infini-gram API matches about 17 generations per hour, and only one
corpus-querying process may run at a time (per IP), so the matching jobs below queue up
one after another. The hour estimates are matching time only, at that rate.

**Status (Dec 8, 2026):** 1, 2, 3, 6 and 7 are done. 8 is done with OLMo as the paraphraser; the two
newer API paraphrasers wait on OpenRouter credit. 4, 5 and 9 were not run. Results:
[`final-runs-results.md`](final-runs-results.md).

## Strengthening existing results

| # | Run | Strengthens | Cost |
|---|---|---|---|
| 1 | Match the 95 unmatched base-model generations | Base vs. Assistant (15.9% vs 9.7%) rests on 25 answers, one of them a repetition loop | ~6 h matching |
| 2 | Match the 96 memorization-direction steering generations (`steer_mem_p0.50`, `steer_mem_m0.50`) | "Certainty without recall" is anecdotes until these have rates | ~6 h matching |
| 3 | Random-direction steering arms: 2+ random unit directions at layer 38, β = ±0.5, same 24 prompts × 2 | Separates the persona effect from generic disruption (steering away doubles entropy) | GPU < 1 h; ~3 h matching per direction and sign (48 generations) |
| 4 | More steering prompts (e.g. 24 → 48), all arms | The +0.25 arm is within noise; the "summit" rests on ±0.5 | ~17 h matching (24 more prompts × 2 samples × 6 matched arms = 288 generations) |
| 5 | Match the 629 unmatched Assistant generations | More spans for every split, especially the rarity bins (65 singletons, 27 spans with >100 copies) | ~37 h matching |
| 6 | Several sampled continuations per span (T = 0.7, e.g. 5) besides the greedy one | Re-entry by corpus count and by position becomes a rate per span instead of 0/1; no matching needed (string comparison) | GPU ~1–2 h |
| 7 | Analysis only: re-entry split by span length and by whether the span overlaps another | 35 of 80 singletons overlap another span; checks that "rarity is no shield" is not an overlap effect | CPU |

## New directions

| # | Run | Why | Notes |
|---|---|---|---|
| 8 | Paraphrasers from newer models (and OLMo itself) | The current paraphrasers (`gpt-4.1-mini`, `gemini-2.5-flash-lite`) are old; OLMo paraphrasing its own spans removes the style confound on the Assistant projection | Rerun `paraphrase`, `interp`, `curves`; delete the cached outputs first (phase 4 README) |
| 9 | OLMo 3 32B (Think): do corpus spans show up in reasoning traces, and after them? | Tests whether reproduction happens inside the trace, in the answer, or both | First check that infini-gram has an index of OLMo 3's pretraining data; without one there is nothing to match against |

## Suggested order

Analysis 7 first (free). Then 1, 2 and 3 in one matching queue (95 + 96 + 96 generations for
one random direction at both signs: ~17 h). Item 6 can run on the GPU at the same time.
Start 5 and 4 last, as they are long. 8 and 9 are independent of the corpus queue until 9
needs matching.
