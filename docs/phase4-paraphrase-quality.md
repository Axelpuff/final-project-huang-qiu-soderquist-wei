# Quality of the LLM paraphrases for Phase 4a

A check, made before the interpolation run (`phase4.run interp`), of whether the LLM
paraphrasers give families usable for 4a: enough units per span, rewrites that differ from the
original, and mixtures of original and rewritten phrases that still read as text. It covers the
replies of `openai/gpt-4.1-mini` and `google/gemini-2.5-flash-lite` for the 114 `olmo_post`
events of an early Phase 1 table (228 replies). The segmentation rules it recommended are now in
`phase4/interp.py` (`interp.segments`; [`phase4/README.md`](../phase4/README.md), 4a).

The judgments below were made by an LLM (Claude), not a human annotator; the items judged are
listed at the end so that they can be rechecked.

## Reproducing the counts

The 228 replies are the first 228 rows of `data/phase4/paraphrases.jsonl`:

```bash
head -n 228 data/phase4/paraphrases.jsonl > /tmp/p42.jsonl
python scripts/p42_paraphrase_quality.py numbers --paras /tmp/p42.jsonl
```

The script follows the current `interp.segments`, so `numbers` prints the counts **with** the
adopted rules (last table below; event shares are printed out of the 355 events of the frozen
table, of which these replies cover 114). The other tables were computed before the rules were
added (commit `d0a1cee`), when a reply whose originals did not match the span word for word
fell back to a difflib alignment. The judged samples were drawn then too, so `replies` and
`mixtures` now draw different items; the judged ones are listed at the end.

## Conclusions

- **Enough events.** Before the rules, 79 of 114 events (69%) had an LLM family with at least 4
  units (80 with the human paraphrases), well above the ~30 needed for 4a.
- **Mixtures are the problem.** About half of the judged half-swapped members read as broken
  text (17 of 36): 5 of 18 when the paraphraser's own segmentation was used, 12 of 18 when the
  reply went through the difflib fallback (42% of qualifying families).
- **Prompt and unit unchanged.** A stricter prompt was tried on all 114 events and was no better
  (11 of 20 members broken, 80 qualifying events against 79). Holding the models to 3 words did
  not make members read better, and longer units leave too few levels.
- **Segmentation rules changed** (three rules, no new API calls; below). The fallback is gone,
  leaving 65 events with an LLM family of K ≥ 4 (67 with human), code spans excluded.
- **Even then about 3 members in 10 are broken**, human ones included (2 of 10). A drop in
  `span.logprob` at small α cannot be read as loss of recall; this motivated reading `kept.*`
  over `span.*` and pairing the first edit with matched negatives.

## Counts before the rules

| | gpt-4.1-mini | gemini-2.5-flash-lite | both |
|---|---|---|---|
| replies | 114 | 114 | 228 |
| usable | 103 (90%) | 100 (88%) | 203 (89%) |
| paraphraser's segmentation used | 84 | 47 | 131 |
| difflib fallback | 19 | 53 | 72 |
| usable with K ≥ 4 | 55 | 59 | 114 |
| median K | 4 | 4 | 4 |

The 25 unusable replies: 22 fail the length ratio (replies running past `]]` or stopping short
of it, and code spans), 2 change nothing, 1 is not a list of pairs.

| Events (114) | |
|---|---|
| with a usable LLM reply | 111 (97%) |
| with an LLM family of K ≥ 4 | 79 (69%) |
| the same, human paraphrases included | 80 (70%) |
| K ≥ 4 from both LLMs | 35 (31%) |
| spans of ≥ 13 words with K ≥ 4 | 55 of 58 (95%) |
| shorter spans with K ≥ 4 | 24 of 56 (43%) |
| enough levels for `kept.*` (K ≥ 5 when every segment is rewritten) | 72 (63%) |

## What was read

- **20 replies** (10 per model, `replies --seed 0`), 18 usable. Near-copies: 5 of 18 change one
  or two function words or nothing, all with K ≤ 3, so outside the curve fits. Over all 203
  usable replies, 27 (13%) keep at least 80% of the span's words; the median is 56%. Meaning was
  kept in 16 of 18 (one drops the year of a date, one "rewrites" JavaScript). Members at
  k = K/2 of the 8 replies with K ≥ 4, both orders: 8 of 16 broken.
- **20 half-swapped members** of families with K ≥ 4 (10 per path, `mixtures --seed 1`): 3 of 10
  broken with the paraphraser's segmentation, 6 of 10 with the fallback. With the above, 17 of
  36. Small samples judged once: read as "between a third and two thirds".
- **10 half-swapped human members** (all K ≥ 4): 2 broken.

## Why members break

Counted over the 203 usable replies.

1. **The difflib fallback** (72 replies; 48 of the 114 with K ≥ 4) pairs words that do not
   correspond ("On {the 29th} 29, 1953,"). In 51 of the 72 the paraphraser's originals have
   exactly the span's letters and only drop or split off punctuation.
2. **Units that are not units.** 20 replies have a "unit" differing only in punctuation or
   spacing ("atom." → "atom"); swapping it deletes a full stop or adds a space.
3. **Span edges.** The span starts mid-word in 4 events and often mid-phrase, so the first
   rewrite does not follow the text before it ("reverse {a proxy for servers.}"). 16 replies run
   past `]]`.
4. **Neighbours that depend on each other** ("an {U.S.} singer"): the main cause on the clean path.
5. **Code and markup spans** (8 events, 10 usable replies): e.g. "Express is = needed for Express".
6. **The prompt's brackets in the rewrite** ("performer,]]"): 2 replies.
7. gpt-4.1-mini ignores the 3-word limit in 65 of 103 usable replies: members read well but
   the family has few levels.

## The stricter prompt

Added to the prompt: the 3-word limit as a hard rule, copy originals with their punctuation,
start and end at the brackets, the first and last rewrite must fit the text outside them, no
rewrite relying on its neighbour, code and titles unchanged. Its replies are not in the
repository.

| | current prompt | stricter prompt |
|---|---|---|
| usable replies | 203 of 228 | 186 of 228 |
| paraphraser's segmentation used | 131 | 142 |
| replies with a unit of more than 3 words | 78 | 47 |
| replies with the brackets in the rewrite | 2 | 8 |
| events with K ≥ 4 | 79 | 80 |
| half-swapped members broken (10 per path) | 9 of 20 | 11 of 20 |

It obeys the format more often and reads no better: with units held to 3 words, gpt-4.1-mini
writes more rewrites that only work next to their neighbour ("Go to {bedtime}").

## The rules adopted

Applied in `interp.segments` before `interp` was run:

1. Match the paraphraser's originals to the span by letters and digits, ignoring punctuation, and
   keep the span's own punctuation. A reply that still does not match is dropped, not aligned.
   (Plain-text paraphrases keep the difflib path; no current input uses it.)
2. A segment whose rewrite differs only in punctuation or spacing is unchanged.
3. A rewrite containing `[[` or `]]` is unusable.

| | before | with the rules |
|---|---|---|
| usable replies | 203 | 178 (131 exact, 47 matched by letters) |
| events with an LLM family of K ≥ 4, code spans excluded | 79 | 65 |
| the same, human paraphrases included | 80 | 67 |
| events with enough levels for `kept.*` (LLM / with human) | 72 / – | 55 / 57 |
| half-swapped members broken | 12 of 18 on the fallback | 4 of 12 of those the rules rescue |

## Judged items

`ok` reads as a sentence; `broken` is ungrammatical, or doubles or loses words or punctuation at
a join. Event ids are from `data/phase1/events.jsonl`; mini is gpt-4.1-mini, flash is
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

**12 members the rules rescue** (`mixtures --rescued --seed 2 --n 12`). Broken: 2f8116be383b mini
("Master's degree {with a degree in"), eaadc8195a23 flash ("{for every recognized} forms of
life"), f0d3c412bbb5 flash ("{in which several} of aircraft"), 60c0db30151d flash ("The theory
{of relativity} relativity predicts"). Ok: 2faf2a091951, 6a5e213eeb64, 5de879b65f03,
5732221f14c0, 4ea0477e1b34, e35413206dbe (all flash), 49a513c54e9f, ccf7eb159179 (both mini).

**10 human members** (random sample, seed 3; not printed by the script). Broken: 902317956be0
("by Spanish {from Spain in the} 16th century"), 3257c8bab488 ("Python's de {standard GUI}").
Ok: 3d6c45a7f069, b87ff42f2178, a3260172b88a, 3545459bffa7, 6273e55128a9, bebce2f2dc2a,
19758d32e7b7, e35413206dbe.
