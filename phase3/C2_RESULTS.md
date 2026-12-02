# C2: check of the main Phase 3 analysis (RQ2), Tue 1 Dec

Sources: `data/phase3/contrasts.csv`, `locked.json`, `decode.json` and `fig_locked_post.png`,
pushed by Christopher in `8bcfead` (after the controls rerun `4ff0145`). The console output
of `collect`, `locked` and `decode` was not kept. The checks below are reconstructed from
those files instead; the one that cannot be is marked.

## Checks (README §0b C2)

| Check | Result | From |
|---|---|---|
| Event count | **436 M_post** (= table). **43 M_base** of 48: 5 base events had no token signals and were skipped | `locked.json` `n_events` |
| Register probe | present: `register` and `p_noreg` rows exist, so `collect` did not warn | `contrasts.csv` |
| `token_signals_base` tokenized differently | **not recoverable**: the WARNING (with its count) was only printed. `logprob_base` rows exist (n = 436, which may count events before NaNs are dropped). Its trajectory in `fig_locked_post.png` looks aligned: high inside spans, a sharp dip at offset | `contrasts.csv`, figure |
| Split sizes | prose 427 / code 9; dup_low 228 / dup_high 208; specific 110 / generic 59; multi-author reference 386 / single-author prose 36 | `locked.json` |
| Groups (intervals depend on these) | 130 for code and dup splits, 40 for generic | `decode.json` `n_groups` |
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
