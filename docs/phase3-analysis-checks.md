# Phase 3 analysis checks (RQ2, RQ3)

This file records the checks made on the Phase 3 outputs before any number was read against the
predictions (plan §6), together with the full numbers behind the headline rows. The sources are:

- `data/phase3/contrasts.csv`, `locked.json`, `decode.json` and `fig_locked_post.png`.
- `data/phase3/contrasts_axis_controls.csv`.
- The console output of `collect`, `locked` and `decode` (`data/phase3/collect_locked_decode.log`).

How to run these stages and how to read their outputs is in `phase3/README.md`. All numbers below
are for M_post at layer 38 (the primary layer) with 95% group-bootstrap intervals, unless a row
says otherwise.

## Sanity checks

| Check | Result | Source |
|---|---|---|
| Event count | `collect` kept 479 events: all 436 M_post events, and 43 of the 48 M_base events. The other 5 base events had no token signals. | log, `locked.json` `n_events` |
| Register probe present | yes. There was no warning, and the `register` and `p_noreg` rows exist | log, `contrasts.csv` |
| `token_signals_base/` tokenized like `token_signals/` | yes, there was no warning. `logprob_base` is usable (n = 436) | log |
| Split sizes | prose 427 / code 9; dup_low 228 / dup_high 208; specific 110 / generic 59; LLM types: multi-author reference 386 / single-author prose 36 | log, `locked.json` |
| Independent groups | 130 for the code and duplication splits (all 436 M_post events); 40 for generic vs. specific | log, `decode.json` `n_groups` |
| `post:code` | contrasts only: it has fewer than `min_count` = 10 events, so it has no trajectory figure | log |
| Events per position, onset-locked (`p@38`) | Before onset there are 263 to 370 events per position (263 at −30, 344 at −1). Those with a matched negative position (the paired difference) number 226 to 278 between −30 and −1. All 436 are present from 0 to +5, then 170 at +20 and 33 at +30. | `locked.json` |
| Alignment: `mem_probe@38` rises inside spans | **Passes.** Before onset the events sit at about −2.1, level with the negatives. The probe reads −1.58 at −1, −0.19 at 0, +0.81 at +5 and +1.64 at +10. After the offset it returns to the negatives' level: +0.71 at −1, −0.86 at 0, −2.01 at +10. | `locked.json`, `fig_locked_post.png` |

The probe rising inside spans is what it was trained to do (it is refitted held out by group in
`collect`). It is a check that token positions are aligned, not a finding.

## RQ2: span-mean contrasts

Δ = E − E⁻, paired by event: the mean of the signal over the span minus the mean over the matched
negative window.

| Row | n | Estimate [95% CI] | p (Holm) | Random-direction range; `null_p` |
|---|---|---|---|---|
| **Δp, all events** (headline) | 436 | **+0.337 [+0.244, +0.435]** | 1.7e-10 (1.0e-08) | [−0.077, +0.076]; 0.0099 |
| Δp_noreg (logistic register direction removed) | 436 | +0.347 [+0.254, +0.445] | 8.1e-11 (5.0e-09) | [−0.077, +0.076]; 0.0099 |
| Δregister (logistic probe) | 436 | −0.023 [−0.057, +0.011] | 0.19 (1.0) | [−0.077, +0.076]; 0.50 |
| Δp, hand-labelled specific | 110 | +0.377 [+0.186, +0.581] | 6.8e-04 (0.024) | [−0.075, +0.071]; 0.0099 |
| Δp, hand-labelled generic | 59 | +0.074 [−0.150, +0.305] | 0.54 (1.0) | [−0.106, +0.090]; 0.15 |
| Δp, all events except the generic ones | 377 | +0.378 (point estimate only) | — | — |
| Δp_noreg, all events except the generic ones | 377 | +0.389 (point estimate only) | — | — |

- `null_p` = 1/101 = 0.0099 is the smallest value possible with 100 random directions: the axis
  is more extreme than every one of them.
- The two "except the generic ones" rows are derived as (436 · all − 59 · generic) / 377. That is
  exact for a mean of paired differences, but there is no interval: `contrasts.csv` has no such
  group, and computing one needs a rerun of `locked` on `events.npz`.
- 169 of the 436 M_post events have a hand label (110 specific, 59 generic). The other 267 are
  unlabelled and stay in the "all events" rows.

Other contrasts:

- **Δp by layer:** 19: +0.04, 26: +0.17, 32: +0.25, 38: +0.34, 45: +0.37.
- **M_base:** Δp = +0.117 [−0.167, +0.513], n = 43. `post-base`, on the base arm's prompt types:
  +0.052 [−0.286, +0.377], n = 142.
- **Splits:** Δp holds in both duplication halves (low +0.327, high +0.347) and in both LLM
  source-type groups (multi-author reference +0.335, single-author prose +0.430; exploratory).
  `post:code` (n = 9, 3 groups) should be read as an interval only.
- **Other M_post signals** (all Holm p < 0.001):
  - `human_writer` −0.441 [−0.536, −0.345], random null p = 0.0099.
  - `mem_probe` +3.32 [+2.95, +3.66].
  - `type_true` +0.44 (n = 422).
  - `logprob` +0.30, `entropy` −0.39, `logprob_base` +0.80 [+0.71, +0.89].

### Onset vs. span mean

Plan §6 states the headline as "Δp at onset", but `contrasts.csv` reports the mean over the span.
In the onset-locked trajectory (`locked.json`, group `post`, `p@38`, paired difference), the
paired difference is:

- about zero at the onset itself: −0.08 at −1 (the state that emitted the first reproduced
  token) and −0.09 at 0;
- rising inside the span: +0.21 at +1, +0.32 at +5, +0.47 at +10;
- mixed in sign before onset, from −0.18 to +0.10 between −15 and −1, with almost every interval
  including 0.

`fig_locked_post.png` shows the events about 0.25 below the negatives before onset. Its two
curves average different event sets (at −1, 344 events against 266 with a matched negative
position), so that gap is not a pre-onset dip.

## RQ3: decoding the splits

Held-out AUROC (chance 0.5) from `decode.json`. The claim rests on span − negative, because the
negatives measure what the prompt's topic alone gives away.

| Split (events) | Groups | Layer 38: span, negative | Span − negative [95% CI] | Shuffled mean (p) |
|---|---|---|---|---|
| dup_high vs. dup_low (208 / 228) | 130 | 0.571, 0.571 | +0.000 [−0.085, +0.088] | 0.497 (0.050) |
| generic vs. specific (59 / 110) | 40 | 0.728, 0.567 | +0.161 [+0.068, +0.253] | 0.573 (0.010) |
| code vs. prose (9 / 427) | 130 | NaN | NaN | — |

- **Duplication class is not decodable beyond topic** at any layer. Span − negative lies between
  −0.025 and +0.028, and every interval includes 0.
- **Generic vs. specific is decodable beyond topic** at layers 19, 32 and 38 (+0.159, +0.139,
  +0.161; intervals above 0), but not at 26 or 45.
- **Code vs. prose is not testable.** The 9 code events sit in 3 groups, and the AUROC counts
  only pairs within a fold, so no fold has both classes. The shuffled value printed for it is
  computed against a NaN statistic and means nothing.

## Register check with the mean-difference direction (post hoc)

This check was designed after the headline was seen, so it is a robustness check next to the
headline, not a replacement for it.

`p_noreg` removes only the logistic register direction (`controls.pt` `register.logreg`), which
has cosine +0.19 with the axis at layer 38. Phase 2's other register direction,
`register.mean_diff` (expository minus conversational class means), has cosine +0.46 with the
axis and −0.42 with `human_writer`. The two register directions have cosine +0.48 with each
other.

`scripts/axis_controls_check.py` projects the per-event span means in `events.npz` onto these
new unit directions:

- `register_md`: the mean-difference direction itself.
- `p_noreg_md`: the axis with the mean-difference direction removed.
- `p_noreg_both`: the axis with both register directions removed.
- `hw_noreg_md` and `hw_noreg_both`: the same two corrections applied to `human_writer`.

Each row gets the same group bootstrap and random-direction null as `locked`. The output is
`data/phase3/contrasts_axis_controls.csv`. Its Holm family has 611 rows, so its corrected
p-values are stricter than those in `contrasts.csv`.

| Signal | n | Δ [95% CI] | `null_p` | p (Holm) |
|---|---|---|---|---|
| p (headline) | 436 | +0.337 [+0.244, +0.435] | 0.0099 | 1.7e-10 (1.9e-08) |
| p_noreg | 436 | +0.347 [+0.254, +0.445] | 0.0099 | 8.1e-11 (9.1e-09) |
| register_md | 436 | **+0.722 [+0.592, +0.854]** | 0.0099 | 1.1e-19 (1.4e-17) |
| p_noreg_md | 436 | **+0.006 [−0.111, +0.126]** | 0.85 | 0.93 (1.0) |
| p_noreg_both | 436 | −0.013 [−0.130, +0.109] | 0.73 | 0.84 (1.0) |
| human_writer | 436 | −0.441 [−0.536, −0.345] | 0.0099 | 6.1e-16 (7.5e-14) |
| hw_noreg_md | 436 | −0.153 [−0.267, −0.037] | 0.0099 | 0.010 (0.77) |
| hw_noreg_both | 436 | −0.087 [−0.208, +0.036] | 0.050 | 0.16 (1.0) |
| p_noreg_md, specific | 110 | −0.028 [−0.278, +0.203] | 0.47 | 0.82 (1.0) |
| hw_noreg_md, specific | 110 | −0.120 [−0.337, +0.104] | 0.0099 | 0.29 (1.0) |
| p_noreg_md, generic | 59 | −0.335 [−0.601, −0.058] | 0.0099 | 0.028 (1.0) |
| hw_noreg_md, generic | 59 | +0.260 [−0.012, +0.506] | 0.0099 | 0.069 (1.0) |

- **The positive Δp is accounted for by the mean-difference register direction.** Reproduced
  spans shift strongly toward its expository side: +0.72, far outside the random range
  [−0.077, +0.076]. The logistic probe barely registers this shift (−0.023). Removing the
  mean-difference component leaves 0.888 of the axis's norm, yet takes Δp to about zero. This
  holds at every layer: `p_noreg_md` is −0.08, +0.03, −0.01, +0.01 and −0.02 at layers 19, 26,
  32, 38 and 45, and no interval excludes zero.
- **About two-thirds of the `human_writer` drop is the same shift.** The remainder (−0.15) is
  not Holm-significant, and with both register directions removed its interval includes 0.
- **Generic events (exploratory, not Holm-significant).** After the correction, p goes down and
  `human_writer` goes up. That is the direction plan §6 predicted under H1.
- **Caveat.** `mean_diff` is a class-mean difference on Phase 2's expository and conversational
  generations. It need not be a pure register direction; "register" is the label it was built
  with.
