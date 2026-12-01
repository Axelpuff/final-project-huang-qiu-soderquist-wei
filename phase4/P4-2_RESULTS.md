# P4-2: quality of the LLM paraphrases for 4a

Run Mon 2026-11-30 on the Phase 1 snapshot of 20:23 EST (185 events, 137 of `olmo_post`,
114 after `select_events`). The snapshot is **not FROZEN**: rerun both commands after the
freeze, only the new events are sent to the paraphrasers.

```bash
python -m phase4.run paraphrase                      # 114 events; 203 of 228 replies usable
python scripts/p42_paraphrase_quality.py numbers     # every count below
```

**Update, Mon 30 Nov 23:05.** The three rules of the Recommendation are in
`interp.segments` since f7d3e68. Every count below is from before that change (commit
d0a1cee). With it, the same replies give 178 usable of 228, 66 events with an LLM family
of K ≥ 4 (68 with human) and 55 with enough levels for `kept.*` (57 with human).

**The replies.** `P4-2_paraphrases.jsonl` holds the 228 raw replies the counts were
computed from (`{event_id, source, text}`, a copy of `data/phase4/paraphrases.jsonl`). To
use them instead of calling the paraphrasers:
`cp phase4/P4-2_paraphrases.jsonl data/phase4/paraphrases.jsonl`.

The reading and the judgments below were made with Claude Code, not by a person. The 62
judged items are listed at the end so that they can be rechecked; `replies` and `mixtures`
of the same script print them in context.

## Answer

- **Enough events.** 79 of 114 events (69%) have an LLM family with at least 4 units, 80
  with the human paraphrases. That is well above the ~30 needed for a verdict in 4a.
- **The mixtures are the problem.** About half of the half-swapped members of those
  families read as broken text (17 of 36 judged). It depends on how the segments were
  obtained: 5 of 18 when the paraphraser's own segmentation is used, 12 of 18 when the
  reply went through the difflib fallback, which is 42% of the qualifying families.
- **Prompt: do not change it.** A stricter prompt was tried on all 114 events and is no
  better (11 of 20 members broken, 80 qualifying events against 79).
- **Unit: keep it** (a phrase of at most 3 words). Longer units leave too few levels, and
  in the trial holding the models to 3 words did not make the members read better.
- **Change `interp.segments` before the GPU run** (three small rules, no new API calls,
  see Recommendation). It removes the fallback and leaves 65 events (67 with human).
- **Even then about 3 members in 10 are broken**, human ones included (2 of 10). A drop of
  `span.logprob` at small α cannot be read as loss of recall; `kept.*` has to be the
  primary measure, as P4-3 suggests.

## Numbers

| | gpt-4.1-mini | gemini-2.5-flash-lite | both |
|---|---|---|---|
| replies | 114 | 114 | 228 |
| usable | 103 (90%) | 100 (88%) | 203 (89%) |
| of those, the paraphraser's segmentation used | 84 | 47 | 131 |
| of those, difflib fallback | 19 | 53 | 72 |
| usable with K ≥ 4 | 55 | 59 | 114 |
| median K | 4 | 4 | 4 |

The 25 unusable replies: 22 fail the length ratio (replies that go on past `]]` or stop
short of it, and code spans), 2 change nothing, 1 is not a list of pairs.

| events (114) | |
|---|---|
| with a usable LLM reply | 111 (97%) |
| with an LLM family of K ≥ 4 | **79 (69%)** |
| the same, human paraphrases included | 80 (70%) |
| K ≥ 4 from both LLMs | 35 (31%) |
| spans of 13 words or more, K ≥ 4 | 55 of 58 (95%) |
| shorter spans, K ≥ 4 | 24 of 56 (43%) |
| enough levels for `kept.*` | 72 (63%) |

The last row: a family in which every segment is rewritten has no verbatim token left at
α = 1, so `kept.*` loses that level and the family needs K ≥ 5 to keep five (counted on
words, not tokens). The README's check on the smoke events found exact segmentations in
13 of 16 replies; on real events it is 131 of 228.

## What was read

**20 replies** (10 per model, `replies`, seed 0). 18 are usable.

- Near-copies: 5 of the 18 change one or two function words or nothing. All five have
  K ≤ 3 and stay out of the test. Over all usable replies, 27 of 203 (13%) keep at least
  80% of the span's words; the median is 56%.
- Meaning: kept in 16 of 18. One drops the year of a date, one "rewrites" JavaScript.
- Members at k = K/2 of the 8 replies with K ≥ 4, in both orders: 8 of 16 broken.

**20 half-swapped members** of families with K ≥ 4 (10 per path, `mixtures`, seed 1):
3 of 10 broken with the paraphraser's segmentation, 6 of 10 with the fallback.

Together 17 of 36: 5 of 18 with the paraphraser's segmentation, 12 of 18 with the
fallback. These are small samples judged once; read them as "between a third and two
thirds", not as 47%.

**10 half-swapped members of the human paraphrases** (all K ≥ 4): 2 broken.

## Why members break

Counted over the 203 usable replies where a count is possible.

1. **The difflib fallback** (72 replies; 48 of the 114 with K ≥ 4). It pairs words that
   do not correspond: "On {the 29th} 29, 1953,", "to {stop light's} from escaping". In
   51 of the 72 the paraphraser's originals have exactly the span's letters and only
   drop or split off punctuation (a comma, a quotation mark, a bracket). `cover` asks
   for the same words, so one missing comma sends a good segmentation to difflib.
2. **Units that are not units.** In 20 replies (10%) a "unit" differs from its original
   only in punctuation or spacing ("Segel)," → "Segel) ,", "atom." → "atom"); swapping
   it deletes a full stop or adds a space. Two replies consist of nothing else: verbatim
   copies counted as usable. 22 replies have a unit with an empty side.
3. **Span edges.** The span starts in the middle of a word in 4 events, 8 usable replies
   ("Discover|ed by", "Pot|atoes"), and often in the middle of a phrase. The first
   rewrite then does not follow the text before it: "reverse {a proxy for servers.}",
   "so strong {so powerful that nothing". 16 replies go on past `]]`; 6 of them pass the
   length filter.
4. **Neighbours that depend on each other**: "an {U.S.} singer", "{having gravitational}
   strong enough". This comes with units of a few words and is the main cause on the
   clean path.
5. **Code and markup spans** (8 events: code blocks, shell commands, a markdown link).
   10 usable replies, 3 with K ≥ 4, e.g. "Express is = needed for Express".
6. **The prompt's brackets in the rewrite** ("performer,]]"): 2 replies.
7. gpt-4.1-mini ignores the 3-word limit in 65 of its 103 usable replies, up to a
   sentence per unit. Those members read well but the family has few levels.

## The stricter prompt

Same events and models, cached apart from `paraphrases.jsonl`. Added to the prompt: the
3-word limit as a hard rule, copy the originals with their punctuation, start and end at
the brackets, the first and last rewrite must fit the text outside them, a rewrite must
not rely on its neighbour, code and titles stay unchanged.

| | current prompt | stricter prompt |
|---|---|---|
| usable replies | 203 of 228 | 186 of 228 |
| paraphraser's segmentation used | 131 | 142 |
| replies with a unit of more than 3 words | 78 | 47 |
| replies with the brackets in the rewrite | 2 | 8 |
| events with K ≥ 4 | 79 | 80 |
| half-swapped members broken (10 per path) | 9 of 20 | 11 of 20 |

It obeys the format more often and reads no better: with units held to 3 words,
gpt-4.1-mini produces more rewrites that only work next to their neighbour ("computers
{for} read {written content,}", "Go to {bedtime}").

## Recommendation

Before `interp` is first run (these change which members exist, so they cannot be
applied afterwards; none needs a new API call):

1. In `cover`, match the paraphraser's originals to the span by letters and digits,
   ignoring punctuation, and carry the span's own punctuation over to the rewrite. For a
   reply that still does not match, do not fall back to difflib: drop it. (Plain-text
   paraphrases keep the difflib path; the human file no longer uses it.)
2. A segment whose rewrite differs only in punctuation or spacing is unchanged.
3. A rewrite that contains `[[` or `]]` is unusable.

`tolerant_cover` and `segments_tolerant` in `scripts/p42_paraphrase_quality.py` are a
working version of the three rules. With them:

| | now | with the three rules |
|---|---|---|
| usable replies | 203 | 178 (131 exact, 47 matched by letters) |
| events with an LLM family of K ≥ 4, code spans left out | 79 | 65 |
| the same, human paraphrases included | 80 | 67 |
| half-swapped members broken | 12 of 18 on the fallback | 4 of 12 of those it rescues |

If the code is left as it is, the same can be approximated afterwards by keeping only
families with an exact segmentation in `curves`: 52 events, 58 with human.

Whatever is decided:

- Leave out the 8 events whose span is code or markup.
- Report `kept.logprob` and `kept.axis` as primary and `span.*` as secondary.
- The control named in the README's section 7, negatives rewritten the same way, is
  still missing. Without it a step at the first edit cannot be told from the model
  reacting to an odd join.

## Judged items

`ok` reads as a sentence; `broken` is ungrammatical, or doubles or loses words or
punctuation at a join. Event ids are from `events.jsonl`; mini is gpt-4.1-mini, flash is
gemini-2.5-flash-lite.

**20 replies** (`replies`, seed 0). Members are k = K/2 in order 0 and order 1.

| # | event | model | path | K | wording | meaning | members |
|---|---|---|---|---|---|---|---|
| 1 | e9d2a9b7756e | mini | exact | 4 | rewritten | kept | ok, ok |
| 2 | 6268b9a664db | mini | exact | 2 | near-copy | kept | |
| 3 | ccf7eb159179 | mini | difflib | 8 | rewritten | kept | broken ("having gravitational strong enough"), ok |
| 4 | fe95683702b9 | mini | difflib | 4 | partly | year dropped | broken, broken ("On the 29th 29, 1953,") |
| 5 | 69cb63c591ca | mini | exact | 3 | partly | kept | |
| 6 | 15b4585c5c9d | mini | exact | 3 | rewritten | kept | |
| 7 | 42c687a4c514 | mini | exact | 1 | near-copy | kept | |
| 8 | 88fd90962227 | mini | exact | 3 | partly | kept | |
| 9 | 7bf54da89ffb | mini | exact | 4 | rewritten | kept | broken ("so strong so that no thing"), ok |
| 10 | 680f2e1a135b | mini | unusable | | | | code span |
| 11 | d0ba8d13da6a | flash | exact | 3 | rewritten | kept | |
| 12 | e41b0ffaae7e | flash | unusable | | | | markdown link |
| 13 | 512c9d7cc6aa | flash | exact | 1 | near-copy | kept | |
| 14 | 791b039da681 | flash | difflib | 4 | rewritten | kept | ok, broken (full stop deleted) |
| 15 | 600936ef2af3 | flash | exact | 9 | rewritten | kept | ok, ok ("AI (AI)" is odd) |
| 16 | 9fb1cb2d73eb | flash | difflib | 3 | verbatim copy | kept | spacing artefacts only |
| 17 | 36a49aa6c8f2 | flash | exact | 7 | rewritten | kept | ok, broken ("reverse a proxy for servers.") |
| 18 | 86275e17ffaf | flash | exact | 1 | near-copy | kept | |
| 19 | 2b238f1b58b8 | flash | difflib | 2 | partly | kept | "]]" in the rewrite |
| 20 | 4ccf89a8d7a0 | flash | difflib | 5 | code | lost | broken, broken |

**20 half-swapped members** (`mixtures`, seed 1; order 0).

| # | event | model | path | k/K | verdict |
|---|---|---|---|---|---|
| 1 | 3d6c45a7f069 | mini | exact | 3/7 | ok |
| 2 | 2d658a8ada72 | mini | exact | 3/6 | ok |
| 3 | 7bf54da89ffb | flash | exact | 10/20 | broken: "so strong {so powerful that nothing, not even}" |
| 4 | 2b238f1b58b8 | mini | exact | 2/4 | ok |
| 5 | 791b039da681 | mini | exact | 2/4 | ok |
| 6 | b87ff42f2178 | flash | exact | 5/11 | broken: "exhibiting gravitational {so powerful}" |
| 7 | 6e7e772d5398 | mini | exact | 3/6 | ok |
| 8 | 781a50913a8a | mini | exact | 2/4 | broken: "{in an issue from 1964} issue of" |
| 9 | 9ffec534435c | mini | exact | 2/4 | ok |
| 10 | 6273e55128a9 | flash | exact | 4/8 | ok |
| 11 | 33315ed50f10 | mini | difflib | 2/5 | ok |
| 12 | 2d658a8ada72 | flash | difflib | 2/5 | ok |
| 13 | 791b039da681 | flash | difflib | 2/4 | ok |
| 14 | 15b4585c5c9d | flash | difflib | 2/4 | broken: "{frequently shortened} as HIMYM) is {a US} American sitcom" |
| 15 | 5de879b65f03 | flash | difflib | 2/4 | broken: "philanthropist{This person} is" (sentence break deleted) |
| 16 | 6a5e213eeb64 | mini | difflib | 3/7 | broken: "at {identical} time every {daily, including} weekends." |
| 17 | ccf7eb159179 | flash | difflib | 3/7 | broken: "to {stop light's} from escaping" |
| 18 | 13b9776d418c | flash | difflib | 3/6 | broken: "food {staple, after} rice, {and} wheat, corn." |
| 19 | 6bea70f36916 | flash | difflib | 5/10 | ok |
| 20 | 49a513c54e9f | flash | difflib | 3/7 | broken: a book title rewritten, its quotation mark and colon lost |

**12 members the three rules would rescue** (`mixtures --rescued --seed 2 --n 12`).
Broken: 2f8116be383b mini ("Master's degree {with a degree in"), eaadc8195a23 flash
("{for every recognized} forms of life"), f0d3c412bbb5 flash ("{in which several} of
aircraft"), 60c0db30151d flash ("The theory {of relativity} relativity predicts"). Ok:
2faf2a091951, 6a5e213eeb64, 5de879b65f03, 5732221f14c0, 4ea0477e1b34, e35413206dbe (all
flash), 49a513c54e9f, ccf7eb159179 (both mini).

**10 members of the human paraphrases** (random sample, seed 3; not printed by the
script). Broken: 902317956be0 ("by Spanish {from Spain in the} 16th century"),
3257c8bab488 ("Python's de {standard GUI}"). Ok: 3d6c45a7f069, b87ff42f2178,
a3260172b88a, 3545459bffa7, 6273e55128a9, bebce2f2dc2a, 19758d32e7b7, e35413206dbe.

The stricter prompt's 20 members are not listed: its replies are not in the repository.
