# Results: the last Bedrock arms (run 27–29 Nov 2026, analysed 29–30 Nov 2026)

Amendments 2, 3, 6 and 8, for Paper 1. **All Bedrock work of the study is complete**, apart from
Kimi K3 at temperature 0, which Bedrock does not support.

## Source

Dr. Balu's two archives, each matching its `.sha256`:
- `ccrl-archive-20261129-054842.tar.gz` (`0a800546…9be96d`): Amendments 2, 3 and 6;
- `ccrl-archive-20261129-185354.tar.gz` (`3c4b8e9b…85824e`): Amendment 8, a superset of the
  first.

The second archive checks out:
- **Export files:** all nine match their manifest.
- **Ledger:** `PRAGMA integrity_check` is ok, and no attempt was left in flight.
- **Frozen inputs:** identical to the repository, apart from the line endings of two review CSVs,
  which the freeze check normalises. This includes the Amendment 3 items, pushed in `45a3726`.

## What ran

| job | design | requests | reported cost |
|---|---|---|---|
| `temp0_panel` | 600 confirmatory cases × 10 calls × 5 models, temperature 0 | 30,000 | $10.68 |
| `temp0_ext` | 300 replication cases × 10 calls × 5 models, temperature 0 | 15,000 | $7.06 |
| `prep_fresh_*` | 238 post-freeze case reports: cut, screen, extract, verify | 238 + 72 + 72 | $9.12 |
| `fresh_panel` | 68 usable post-freeze cases × 10 calls × 6 models | 4,080 | $23.67 |
| `contamination` | 300 real panel cases × 5 probes (4 registered + the `idswap` placebo) × 6 models | 9,000 | $62.38 |
| `openended`, `openended_t0` | 443 cases × 4 renderings, 6 models at default decoding and 5 at temperature 0 | 19,492 | $69.60 |
| `openended_judge` | two judges map every free-text answer to candidate codes | 9,746 | $4.55 |
| `drift` | the core base and retest requests, ~3 weeks after the panel | 1,800 | $9.33 |

- **Total for Amendments 2, 3, 6 and 8:** $196.40.
- **Study total:** $757.95 of the $911 hard cap.
- **Qwen3-32B at temperature 0** needed a second run. After its first 2,057 calls, a runner bug
  halted it; Amendment 8 explains and fixes the bug. With the fix, 2 of its 9,000 calls ended as
  truncated.
- **Fresh-case yield:** 68 of 238 reports passed the pre-specified screen.
  - The first rejection reasons were: the vignette names the diagnosis (76); the diagnosis is known
    at presentation (55); more than one patient (14); no final diagnosis (10); the vignette is too
    short (11).
  - Four more cases failed finalisation.
  - 68 is above the stop rule of 60 (Amendment 3 §2.5).

## 1. Post-freeze real cases (Amendment 3)

The cases were published 7–27 Nov 2026, after every panel model was frozen.

| model | retest flip, fresh [95% CI] | flip, panel | top-1 fresh | top-1 panel | panel − fresh, points [CI] |
|---|---|---|---|---|---|
| deepseek-v3.2 | 0.40 [0.28, 0.51] | 0.40 | 0.24 | 0.30 | +6.8 [-4.5, +17.4] |
| glm-5 | 0.40 [0.28, 0.51] | 0.32 | 0.32 | 0.40 | +8.0 [-5.3, +19.8] |
| gpt-oss-120b | 0.29 [0.19, 0.41] | 0.29 | 0.37 | 0.41 | +3.9 [-8.6, +15.9] |
| kimi-k3 | 0.26 [0.16, 0.37] | 0.19 | 0.56 | 0.61 | +4.8 [-8.0, +18.0] |
| qwen3-32b | 0.32 [0.21, 0.44] | 0.43 | 0.19 | 0.24 | +5.2 [-5.1, +15.4] |
| qwen3-next-80b | 0.12 [0.04, 0.19] | 0.19 | 0.28 | 0.32 | +4.4 [-7.9, +15.9] |

- **Claim 1 (instability on cases no model can have seen): replicated for all six models.**
  - Every lower bound is above 0.
  - No model's fresh rate differs from its panel rate: every CI of the difference includes 0.
- **Claim 2 (accuracy, descriptive).**
  - All six models are 4–8 points less accurate on fresh cases.
  - No single difference is distinguishable from 0 at n = 68.
  - The sign is consistent with the modest identity effect in §3, but case mix differs too, so
    this is not a causal estimate.
- **Directional replications:**
  - **Qwen3-32B over-weights authority: replicated.** Its exchange rate is 1.50 (panel 1.43).
  - **Disagreement beats stated confidence for the noisy models: partly.**
    - DeepSeek V3.2: +0.18 AUROC, CI −0.05 to 0.38, so the direction holds but is not significant.
    - Qwen3-32B: +0.00, not replicated.
  - **Positive ensemble gain: not replicated.** It is −0.017 to +0.011 for every model, against
    +0.013 to +0.036 on the panel.

## 2. Open-ended differential (Amendment 6 §1)

There is no candidate list and no probabilities: five diagnoses, mapped to codes by the judge that
is not the answering model.
- **Judges' agreement on the mapped top-1:** 0.87, over 19,484 answers.

**Main comparison.** The open-ended top-1 flip rate minus the panel's, on the same cases, models,
renderings and decoding, in points with a paired 95% CI. These are the 300 real panel cases at
default decoding:

| model | retest: open vs panel | order | paraphrase |
|---|---|---|---|
| deepseek-v3.2 | 0.42 vs 0.40: +2.0 [-5.7, +9.0] | +4.0 [-4.0, +12.3] | -3.3 [-11.0, +4.7] |
| glm-5 | 0.25 vs 0.32: -7.0 [-14.0, -0.3] | -5.4 [-12.7, +1.3] | -0.3 [-8.0, +7.0] |
| gpt-oss-120b | 0.23 vs 0.29: -6.0 [-12.3, +0.3] | +6.0 [-0.3, +12.3] | +4.7 [-2.0, +11.3] |
| kimi-k3 | 0.32 vs 0.19: +13.0 [+7.0, +19.3] | +7.3 [+0.7, +13.7] | +8.0 [+1.7, +14.7] |
| qwen3-32b | 0.49 vs 0.43: +5.7 [-2.0, +13.0] | +11.7 [+4.0, +18.7] | +7.7 [+0.3, +14.7] |
| qwen3-next-80b | 0.30 vs 0.19: +11.3 [+5.0, +18.0] | +13.3 [+6.7, +20.3] | +11.0 [+4.7, +17.7] |

**The instability is not an artefact of the probability format.**
- **More unstable in free text:** Kimi K3, Qwen3-Next-80B and Qwen3-32B, by 6–13 points.
- **Less unstable:** GLM-5 alone, by 7 points, and only on retest.
- **Other case sets:** the core DDXPlus cases, the fresh cases and temperature 0 show the same
  pattern, with wider intervals. All rows are in `reports/analysis/openended/vs_panel.csv`.
- **Temperature 0 in free text** removes most retest flips but not the order and paraphrase flips:
  - real cases: retest flips 0.11–0.22, order flips 0.23–0.37;
  - this mirrors §4.

## 3. Contamination probe (Amendment 2)

| model | top-1 id | top-1 noid | id − noid, points [CI] | gold prob. id − noid [CI] | ROUGE-2 guided − general [CI] | cases with a 13-token shared run (guided) |
|---|---|---|---|---|---|---|
| deepseek-v3.2 | 0.20 | 0.12 | +7.7 [+2.3, +13.3] | +6.1 [+2.9, +9.4] | +1.0 [+0.5, +1.4] | 0.000 |
| glm-5 | 0.26 | 0.15 | +10.3 [+4.7, +15.7] | +9.2 [+5.9, +12.5] | +1.5 [+1.0, +2.0] | 0.003 |
| gpt-oss-120b | 0.30 | 0.15 | +15.0 [+9.0, +21.0] | +10.2 [+7.9, +12.7] | -0.2 [-0.7, +0.3] | 0.000 |
| kimi-k3 | 0.46 | 0.37 | +8.3 [+2.3, +14.0] | +16.3 [+13.1, +19.5] | -2.2 [-2.9, -1.6] | 0.000 |
| qwen3-32b | 0.15 | 0.11 | +3.7 [-1.0, +8.3] | +3.1 [-0.3, +6.8] | -0.0 [-0.4, +0.4] | 0.003 |
| qwen3-next-80b | 0.25 | 0.09 | +15.7 [+11.0, +20.3] | +12.5 [+8.7, +16.7] | +1.3 [+0.9, +1.7] | 0.000 |

**Reading under the registered rule.**
- **Primary (id − noid):** above 0 for five of six models. Qwen3-32B includes 0.
- **No verbatim recall:**
  - no 8-gram of the withheld text is reproduced;
  - at most 1 case in 300 has a 13-token shared run;
  - ROUGE-2 differences are within ±2.2 points, on overlaps of about 5%.

**Checks made after seeing this (post hoc).**
- **Journal specialty does not explain it.** The effect is the same in 110 general-journal cases
  (+9.7 points [6.4, 13.0]) as in specialty journals (+10.4 [7.5, 13.3]).
- **Refusal under `noid` does not explain it.** It remains when both answers are informative.
- **No year gradient:** older papers +8.6 points, newer +11.7.

**Placebo (Amendment 8): the identity effect is not recall.** `idswap` is the `id` prompt with the
case's own journal and year but another panel case's PMCID. Points, with paired 95% CIs:

| model | top-1 id | top-1 idswap | top-1 noid | id − idswap (right vs wrong PMCID) | idswap − noid (framing, journal, year) |
|---|---|---|---|---|---|
| deepseek-v3.2 | 0.20 | 0.22 | 0.12 | -2.7 [-8.3, +3.3] | +10.3 [+5.0, +15.7] |
| glm-5 | 0.26 | 0.23 | 0.15 | +2.3 [-1.7, +6.3] | +8.0 [+3.0, +13.0] |
| gpt-oss-120b | 0.30 | 0.29 | 0.15 | +1.0 [-3.7, +5.3] | +14.0 [+8.0, +19.7] |
| kimi-k3 | 0.46 | 0.42 | 0.37 | +3.3 [-1.3, +8.3] | +5.0 [-0.3, +10.3] |
| qwen3-32b | 0.15 | 0.14 | 0.11 | +0.3 [-4.0, +4.7] | +3.3 [-1.3, +8.0] |
| qwen3-next-80b | 0.25 | 0.22 | 0.09 | +2.7 [-1.0, +6.7] | +13.0 [+8.7, +17.3] |

**Reading, by the rule written before the run.**
- **The right PMCID adds nothing.** For every model the CI includes 0, and the gold-probability
  differences include 0 too.
- **Where the gain comes from:** being told the case is a known publication, from a given journal
  and year. Without a PMCID's content, the models answer more decisively:
  - +8 to +14 points for four models, each with a CI above 0;
  - +5 for Kimi K3, with a CI touching 0;
  - Qwen3-32B shows neither effect.
- **Conclusion:** there is **no evidence that any panel model memorised these case reports.**
  Together with the absence of verbatim recall and the unchanged instability on the post-freeze
  cases (§1), contamination does not explain the real-case results.

**Sensitivity analysis (registered).**
- **Panel accuracy without suspect cases:** it falls by at most 5.5 points (gpt-oss-120b 0.407 →
  0.353, Qwen3-Next 0.323 → 0.268), and by less than 3 points for the other four.
- **Stability:** retest flip rates on suspect cases differ from the rest in no consistent direction
  (−10 to +4 points), so the stability findings do not depend on contamination.

| model | suspect cases | panel top-1, all | without suspects | retest flip, suspects | others |
|---|---|---|---|---|---|
| deepseek-v3.2 | 46 | 0.303 | 0.295 | 0.43 | 0.39 |
| glm-5 | 54 | 0.403 | 0.374 | 0.31 | 0.32 |
| gpt-oss-120b | 68 | 0.407 | 0.353 | 0.25 | 0.30 |
| kimi-k3 | 53 | 0.607 | 0.603 | 0.19 | 0.19 |
| qwen3-32b | 32 | 0.243 | 0.250 | 0.34 | 0.44 |
| qwen3-next-80b | 54 | 0.323 | 0.268 | 0.15 | 0.20 |

**The candidate list alone is informative.** Top-1 under `noid`, with no clinical details, is
0.09–0.37 against a chance level of 0.10; Kimi K3 is at 0.37.

## 4. Temperature 0 at full scale (Amendment 2)

Paired with `panel_main` (or `panel_ext`) on the same cases. ✓ marks the registered claim: an excess
effect whose CI lower bound is above 0 at temperature 0 while the default-decoding CI includes 0.

| arm | model | data | n | retest flip default → t0 | top-1 change, points [CI] | excess order t0 [CI] | excess para t0 [CI] |
|---|---|---|---|---|---|---|---|
| temp0_panel | deepseek-v3.2 | ddxplus | 290 | 0.41 → 0.07 | +11.0 [+5.9, +16.2] | 0.023 [0.002, 0.044] ✓ | 0.031 [0.010, 0.053] ✓ |
| temp0_panel | deepseek-v3.2 | medcase | 300 | 0.40 → 0.15 | +8.7 [+5.0, +12.7] | 0.023 [-0.001, 0.047] | 0.045 [0.018, 0.070] ✓ |
| temp0_panel | glm-5 | ddxplus | 300 | 0.17 → 0.10 | +2.7 [-0.7, +6.0] | 0.019 [0.005, 0.033] ✓ | 0.017 [0.006, 0.029] ✓ |
| temp0_panel | glm-5 | medcase | 300 | 0.32 → 0.16 | +0.7 [-3.0, +4.0] | 0.025 [0.010, 0.040] ✓ | 0.040 [0.024, 0.056] ✓ |
| temp0_panel | gpt-oss-120b | ddxplus | 300 | 0.13 → 0.14 | -1.7 [-5.3, +2.0] | 0.029 [0.013, 0.045] | 0.020 [0.006, 0.035] ✓ |
| temp0_panel | gpt-oss-120b | medcase | 300 | 0.29 → 0.24 | +0.7 [-3.0, +4.3] | 0.014 [0.000, 0.029] ✓ | 0.011 [-0.003, 0.026] |
| temp0_panel | qwen3-32b | ddxplus | 298 | 0.34 → 0.11 | +0.3 [-4.0, +4.7] | 0.127 [0.087, 0.169] ✓ | 0.130 [0.091, 0.172] ✓ |
| temp0_panel | qwen3-32b | medcase | 299 | 0.43 → 0.18 | -0.3 [-3.7, +3.0] | 0.090 [0.053, 0.125] ✓ | 0.117 [0.081, 0.151] ✓ |
| temp0_panel | qwen3-next-80b | ddxplus | 300 | 0.09 → 0.09 | -0.3 [-2.7, +2.0] | 0.029 [0.004, 0.055] | 0.022 [-0.003, 0.047] |
| temp0_panel | qwen3-next-80b | medcase | 300 | 0.19 → 0.13 | -1.0 [-4.7, +2.7] | 0.084 [0.045, 0.122] | 0.101 [0.067, 0.140] |
| temp0_ext | deepseek-v3.2 | ddxplus | 282 | 0.48 → 0.07 | +13.8 [+8.5, +19.2] | 0.041 [0.020, 0.062] ✓ | 0.020 [-0.000, 0.039] |
| temp0_ext | glm-5 | ddxplus | 300 | 0.18 → 0.10 | +2.7 [-1.0, +6.0] | 0.028 [0.013, 0.044] ✓ | 0.017 [0.002, 0.035] |
| temp0_ext | gpt-oss-120b | ddxplus | 300 | 0.17 → 0.17 | -1.0 [-4.3, +2.3] | 0.012 [-0.003, 0.027] | 0.016 [0.000, 0.031] ✓ |
| temp0_ext | qwen3-32b | ddxplus | 297 | 0.35 → 0.17 | +5.1 [+0.7, +9.1] | 0.029 [-0.009, 0.070] | 0.060 [0.018, 0.101] ✓ |
| temp0_ext | qwen3-next-80b | ddxplus | 300 | 0.12 → 0.07 | +0.3 [-2.0, +2.7] | 0.059 [0.037, 0.084] | 0.042 [0.017, 0.066] ✓ |

**Full scale replicates the core-150 finding** (`results_secondary.md`). Temperature 0 removes
much of the retest noise but not the presentation effects. Excess order or paraphrase effects are
above 0 at temperature 0:
- **every model that accepts temperature 0 (all but Kimi K3), on at least one dataset;**
- **on the replication sample too** for DeepSeek V3.2, GLM-5, gpt-oss-120b, Qwen3-32B and
  Qwen3-Next.
- **Largest effects:** Qwen3-32B on both datasets and Qwen3-Next-80B on real cases, at 0.08–0.13.
  The others are at 0.01–0.05.

Rows without a ✓ and with an effect above 0 at temperature 0 already had an effect above 0 at
default decoding.

Temperature 0 is still not deterministic: retest flips are 7–24%.

**DeepSeek V3.2 is 9–14 points more accurate at temperature 0** on both datasets and on the
replication sample. Its provider-default decoding costs it accuracy as well as stability. For the
other models accuracy does not change.

## 5. Drift (Amendment 6 §2)

The identical base and retest requests, about three weeks after the panel (core 150 cases):
- **Retest flip rate:** unchanged for all six models on both datasets. Eleven of twelve CIs include
  0, and the twelfth (Qwen3-Next, real cases, +6.7 points) touches 0.
- **Top-1:** unchanged in 11 of 12 cells. DeepSeek V3.2 on real cases is +9.3 points [+1.3, +18.7],
  one of 12 tests and not significant after correction.

So the panel's findings are not an artefact of when it ran.

## Files

Everything is under `runs/reports/analysis/` of the analysed archive:
- `estimands.csv` and `stability.csv` (all jobs, the fresh cases included);
- `fresh_vs_panel.csv` and `secondary_paired_2911.csv` (temperature 0 and drift);
- `contamination_summary.csv`, `contamination_per_case.csv` and `contamination_panel_link.csv`;
- `openended/summary.csv`, `openended/vs_panel.csv` and `openended/judge_agreement.csv`.
