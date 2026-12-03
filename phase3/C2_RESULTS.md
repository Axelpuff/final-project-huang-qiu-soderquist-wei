# C2: check of the main Phase 3 analysis (RQ2), Tue 1 Dec

Sources: `data/phase3/contrasts.csv`, `locked.json`, `decode.json` and `fig_locked_post.png`,
pushed by Christopher in `8bcfead` (after the controls rerun `4ff0145`), and the console
output of `collect`, `locked` and `decode` (`phase3-collect-locked-decode-console.txt`,
received afterwards). The checks were first reconstructed from the files; the console
output agrees with every one of them.

## Checks (README §0b C2)

| Check | Result | From |
|---|---|---|
| Event count | `collect`: "479 events". **436 M_post** (= table) and **43 M_base** of 48: 5 base events had no token signals and were skipped | console, `locked.json` `n_events` |
| Register probe | present: no WARNING; `register` and `p_noreg` rows exist | console, `contrasts.csv` |
| `token_signals_base` tokenized differently | **no WARNING**: `logprob_base` is usable (n = 436; +0.80 [+0.71, +0.89]) | console |
| Split sizes | prose 427 / code 9; dup_low 228 / dup_high 208; specific 110 / generic 59; multi-author reference 386 / single-author prose 36 | `locked.json` |
| Groups (intervals depend on these) | 130 for code and dup splits, 40 for generic | console, `decode.json` `n_groups` |
| Other console notes | "no trajectory figure for post:code: fewer than min_count = 10 events (contrasts only)", as the README expects | console |
| Counts per position, before onset | events: 263 (at −30) to 365 (at −5), 344 at −1; with a matched negative position (the paired difference): about 234–278 from −15 to −1. 436 from 0 to +5; 170 at +20, 33 at +30 | `locked.json`, `post` onset, `p@38` |
| Alignment: `mem_probe` rises inside spans | **passes**: E ≈ −2.1 before onset (= negatives), −1.58 at −1, −0.19 at 0, +0.81 at +5, +1.64 at +10. After offset it falls back to the negatives' level (+0.71 at −1, −0.86 at 0, −2.0 at +10) | `locked.json`, `fig_locked_post.png` |

## Numbers for the results table (spec §6)

Δp = E − E⁻, paired by event: the mean of the signal over the span minus the mean over
the matched negative window (README §4). M_post, primary layer 38, 95% group-bootstrap
interval.

| Row | n | Estimate [95% CI] | p (Holm) | Random-direction range; `null_p` |
|---|---|---|---|---|
| **Δp, all events** (HEADLINE) | 436 | **+0.337 [+0.244, +0.435]** | 1.7e-10 (1.0e-08) | [−0.077, +0.076]; 0.0099 |
| Δp_noreg (register removed) | 436 | +0.347 [+0.254, +0.445] | 8.1e-11 (5.0e-09) | [−0.077, +0.076]; 0.0099 |
| Δregister | 436 | −0.023 [−0.057, +0.011] | 0.19 (1.0) | [−0.077, +0.076]; 0.50 |
| Δp, hand-labelled specific events | 110 | +0.377 [+0.186, +0.581] | 6.8e-04 (0.024) | [−0.075, +0.071]; 0.0099 |
| Δp, hand-labelled generic events | 59 | +0.074 [−0.150, +0.305] | 0.54 (1.0) | [−0.106, +0.090]; 0.15 |
| Δp, all events **without** the generic ones | 377 | +0.378, point estimate only* | — | — |
| Δp_noreg without the generic ones | 377 | +0.389, point estimate only* | — | — |

\* `contrasts.csv` has no group for "all events but the generic ones". The estimate is
derived as (436 · all − 59 · generic) / 377. That is exact for a mean of paired differences,
but it has no interval: one would need a rerun of `locked` with that group (needs `events.npz`
from the pod volume). 217 of the 484 events have a hand label: 169 of the 436 M_post events
(110 specific, 59 generic). The other 267 M_post events are unlabelled and stay in.

`null_p` = 0.0099 = 1/101 is the smallest value possible with 100 random directions: the
axis beats every one of them.

Other rows, for context:

- Δp by layer (M_post): 19: +0.04, 26: +0.17, 32: +0.25, 38: +0.34, 45: +0.37.
- M_base: Δp = +0.117 [−0.167, +0.513], n = 43. post − base (on the base arm's
  prompt types): +0.052 [−0.286, +0.377], n = 142.
- Δp holds across both duplication halves (low +0.327, high +0.347) and both LLM
  source-type groups (multi-author reference +0.335, single-author prose +0.430;
  exploratory, labels unreliable). code (n = 9, 3 groups): interval only, as the README
  says.

Other M_post contrasts printed by `locked` (all Holm p < 0.001): `human_writer`
−0.441 [−0.536, −0.345] (random null p = 0.010); `mem_probe` +3.32; `type_true` +0.44
(n = 422); `logprob` +0.30; `entropy` −0.39; `logprob_base` +0.80.

## RQ3: decoding the splits (held-out AUROC, chance 0.5; `decode`)

The claim rests on span − negative (topic alone is what the negatives give away).

| Split | Groups | Layer 38: span, negative | span − negative [95% CI] | Shuffled (p) |
|---|---|---|---|---|
| dup_high vs dup_low (208 / 228) | 130 | 0.571, 0.571 | **+0.000 [−0.085, +0.088]** | 0.497 (0.050) |
| generic vs specific (59 / 110) | 40 | 0.728, 0.567 | **+0.161 [+0.068, +0.253]** | 0.573 (0.010) |
| code vs prose (9 / 427) | 130 | nan, nan | nan | 0.459 (0.010) |

- **Duplication class is not decodable beyond topic** at any layer (span − negative
  between −0.025 and +0.028, every interval includes 0). The span AUROC of about 0.57 is
  matched by the negatives, so it comes from the prompt, not the reproduction. §6
  predicted "decodable" under all three accounts (exploratory row).
- **Generic vs. specific is decodable beyond topic** at layers 19, 32 and 38 (+0.159,
  +0.139, +0.161; intervals above 0), not at 26 or 45. It is a hand label on 169
  events in 40 groups.
- **Code vs. prose gives nan** at every layer. The 9 code events sit in 3 groups, and the
  AUROC counts only pairs within a fold (README §4), so no fold had both classes in its
  test events. Its shuffled value and p (0.459, p = 0.010) are computed against a nan
  statistic and mean nothing. Report the split as not testable; do not report its p.

## Register check with the mean-difference direction (added Wed 2 Dec, post hoc)

`p_noreg` removes only the logistic register direction (`controls.pt` `register.logreg`),
which has cosine +0.19 with the axis at layer 38. Phase 2's other register direction,
the conversational − expository class-mean difference (`register.mean_diff`), has cosine
+0.46 with the axis and −0.42 with `human_writer`. The two register directions have cosine
+0.48 with each other. `scripts/axis_controls_check.py` projects the per-event span means
(`acts_E` / `acts_N` in `events.npz`) onto new unit directions:
- `register_md`: the mean-difference direction itself;
- `p_noreg_md` and `p_noreg_both`: the axis with the mean-difference direction, or both
  register directions, removed;
- `hw_noreg_md` and `hw_noreg_both`: the same corrections applied to `human_writer`.

Each new row gets the same bootstrap and random-direction null as the main contrasts.
Output: `data/phase3/contrasts_axis_controls.csv`; its Holm values cover 611 rows, so they
are stricter than those in `contrasts.csv`. A linearity check confirms the method: the
stored `p` equals `acts @ axis` to within 3e-6.

**This check was designed after the headline was seen.** Report it as a robustness check
next to the headline, not in place of it.

M_post, layer 38:

| Signal | n | Δ [95% CI] | `null_p` | p (Holm) |
|---|---|---|---|---|
| p (headline) | 436 | +0.337 [+0.244, +0.435] | 0.0099 | 1.7e-10 (1.9e-08) |
| p_noreg (logistic register removed) | 436 | +0.347 [+0.254, +0.445] | 0.0099 | 8.1e-11 (9.1e-09) |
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

- **The positive Δp comes entirely from the mean-difference register direction.** Reproduced
  spans shift strongly toward its expository side (+0.72, far outside the random-direction
  range [−0.077, +0.076]). The logistic probe hardly sees this shift (−0.023). Removing the
  mean-difference direction takes away only 11% of the axis (0.888 of it remains), yet it
  takes Δp to about zero. The same holds at every layer: `p_noreg_md` is −0.08, +0.03,
  −0.01, +0.01 and −0.02 at layers 19, 26, 32, 38 and 45, and no interval excludes zero.
- **About two-thirds of the `human_writer` drop is the same register shift.** What remains
  (−0.15) is not Holm-significant, and with both register directions removed its interval
  includes 0.
- **Generic events (exploratory, not Holm-significant):** after correction, p goes down
  and `human_writer` goes up. That is the direction §6 predicted for H1.
- **Caveat:** `mean_diff` is a class-mean difference on Phase 2's conversational vs.
  expository data. It need not be a pure register direction; "register" is the label it
  was built with.

## Things to settle before reading these against the predictions

- **"Δp at onset" vs. the span mean.** The prediction row says "Δp at onset"; the contrast
  in `contrasts.csv` is the mean over the span. In the trajectory the two differ: at the
  onset itself the difference is about zero (−0.08 at index −1, which emitted the first
  reproduced token; −0.09 at 0), then rises inside the span (+0.21 at +1, +0.32 at +5,
  +0.47 at +10). Before onset the figure shows events about 0.25 *below* the negatives,
  but that gap does not survive pairing: the paired difference from −15 to −1 has mixed
  signs (−0.18 to +0.10) and almost every interval includes 0. The figure's two curves are
  averaged over different sets of events (at −1: 344 events, 266 with a matched negative
  position), so do not read the gap as a pre-onset dip. Which of these the HEADLINE row
  means should be stated before it is filled in.
- The sign is **positive**: p rises during reproduction, relative to the matched negatives.
  §6 predicted "Negative" (H1) and "Negligible change" (H2, H3). §6's "what would count
  against" table: H1 is countered by "P does not drop substantially on spans"; H2 by "P is
  substantially lower in memorized spans". That reading is the group's to write; this file
  only gives the numbers.
