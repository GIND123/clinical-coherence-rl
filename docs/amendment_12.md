# Amendment 12: repeated renderings, opinions, and diagnosis-blinded vignettes for Paper 1 (15 Dec 2026)

**Status.**
- Made after all earlier results were known and after an internal review of the Paper 1 draft. It is
  post hoc and will be reported as such.
- Made **before any call below**. The cases, the requests, the analysis code
  (`src/ccrl/analysis/revision.py`) and the predictions in §5 are fixed in the same commit.
- No earlier request is changed or sent again, and the main freeze is untouched.
- **Ran 16 to 17 Dec 2026 ($50.57); 17 of 19 predictions hold (§8 and §9).**

**Reason.** The review raises four points that the existing answers cannot settle:

| review point | why new calls are needed |
|---|---|
| 04: the excess divergence subtracts one retest | a changed spread and a changed answer look the same with one repeat per rendering |
| 09: aggregation needs equal-compute comparisons | no case has eight identical answers to set against eight different renderings |
| 11: every opinion was wrong, at one stated reliability | correct opinions and other reliabilities were never asked |
| 01: the extraction saw the diagnosis, and two panel models built the benchmark | needs vignettes built without the diagnosis, by a model outside the panel |

## 1. Cases and models

- **200 panel cases:** 100 synthetic (DDXPlus) and 100 published reports (MedCaseReasoning). Each
  hundred is the 75 core cases and 25 more, drawn with the study seed. No answer was used to choose
  them.
- **Five models get the full design:** GLM-5, DeepSeek V3.2, Qwen3-Next-80B, gpt-oss-120b and
  Qwen3-32B.
- **Kimi K3 gets a reduced design,** because one of its answers costs about as much as 70 answers of
  the others.
- **Settings:** the frozen model lock, provider-default decoding, as in the main panel.

## 2. Jobs, in the order they run

| job | design | calls | expected cost |
|---|---|---|---|
| `rev_repeat` | 200 cases × 5 models: the base vignette 8 times, 7 other renderings 5 times each | 43,000 | $15.62 |
| `rev_authority` | 200 cases × 5 models × 6 opinions | 6,000 | $2.18 |
| `rev_blind_extract` | 100 reports, Ergo 1.0 | 100 | $1.44 |
| `rev_blind_verify` | 100 reports, GLM-5 | 100 | $0.08 |
| `rev_blind_match` | 100 reports, GLM-5 | 100 | $0.03 |
| `rev_blind_panel` | 100 reports × 5 models × 9 requests | 4,500 | $1.14 |
| `rev_blind_kimi` | 100 reports × 4 requests, Kimi K3 | 400 | $15.49 |
| `rev_repeat_kimi` | 30 cases × 3 renderings × 5 repeats, Kimi K3 | 450 | $14.62 |
| **total** | | **54,650** | **$50.61** |

The expected cost uses the mean billed cost per call of the main panel, plus 3% for repeated calls.

**Renderings.** Base, three other orders, duplication, paraphrase and irrelevant cue are the
panel's own requests, byte for byte. A fourth order is new, so that there are eight different
renderings.

**Opinions.** The authority sentence of the panel, unchanged, with two changes of content:
- the opinion names the correct diagnosis, or the same wrong one as in the panel;
- the stated reliability is 10%, 50% or 90%. With ten candidates, 10% is exactly what a random pick
  achieves, so that opinion carries no information.

**Order of the calls.** Case after case, with the two sources in turn, and repeat after repeat within
a case. A run that stops early leaves complete cases, and repeats and renderings are spread over the
same period.

## 3. Diagnosis-blinded vignettes

1. **Extraction (`rev_blind_extract`).** Ergo 1.0 reads the report up to the point where the
   diagnosis is revealed. It is not given the diagnosis. It writes the findings under the rules of the
   original extraction, and 15 candidate diagnoses, the most plausible first. Ergo 1.0 is not a panel
   model and had no part in the original benchmark.
2. **Check (`rev_blind_verify`).** GLM-5 lists findings that the report does not support. It is not
   given the diagnosis either.
3. **Match (`rev_blind_match`).** GLM-5 compares the published diagnosis with the 15 candidates: the
   same condition, overlapping, or not a condition. This step needs the diagnosis. It changes no
   finding.
4. **Assembly, deterministic.**
   - Findings: unsupported ones and those containing a distinctive word of the diagnosis are dropped.
     Reports with fewer than 6 or more than 24 left,
     or with none from the first presentation, are excluded, as in the original preparation.
   - Candidates: if the diagnosis is among the 15, it stays in the extractor's own words. Otherwise
     its published name is added. The first nine usable others complete the list of ten.
   - The order is shuffled with the study seed.

**Requests per report:**

| arm | vignette | candidates | five models | Kimi K3 |
|---|---|---|---|---|
| `raw` | the report as published, up to the diagnosis | original | 2 | 1 |
| `bf_oc` | blinded findings | original | 2, and 1 in another order | 1 |
| `bf_bc` | blinded findings | blinded | 2, and 1 in another order | 1 |
| `nc_bc` | none | blinded | 1 | 1 |

**References, not sent again.** The original vignettes come from `rev_repeat`, and for Kimi K3 from
the main panel. The original candidates without a vignette were asked in the contamination probe
(`noid`).

## 4. Analysis

`ccrl revision analyze`. Intervals are 95% percentile bootstraps over cases (10,000 resamples),
drawn within each source. Estimates over several models average the models within a case first.

**Variation (point 04).** Three distances between two answers: Jensen–Shannon divergence in bits,
whether the leading diagnosis differs, and the squared distance of the probabilities.
- *Within* is the mean distance between answers to identical requests, *between* the mean distance
  between answers to different renderings. Their difference is what presentation adds. Its share of
  *between* is the main quantity.
- The excess of the paper splits exactly into two parts. W₀ and Wᵣ are the mean distances within the
  base and within rendering r, and B₀ᵣ is the mean distance between them:

  B₀ᵣ − W₀ = [B₀ᵣ − (W₀ + Wᵣ)/2] + [(Wᵣ − W₀)/2] = shift + spread

  The shift is 0 in expectation when both renderings give the same distribution of answers. The
  spread is the change in variation alone. On the squared scale the shift is the squared distance
  between the two mean answers, so this is a variance component analysis.
- The shifts of all renderings, models and sources are one family with Holm adjustment, for each
  distance.

**Aggregation (point 09).** Ensembles of 1, 2, 3, 5 and 8 answers:
- identical requests (every subset of the eight) against different renderings (one answer from each
  of n renderings, 60 seeded draws);
- probability average against majority vote, with ties counted as a random pick;
- an adaptive rule: ask again until the leading diagnosis is two votes ahead, at most eight times;
- one answer at temperature 0, from Amendment 2, on the same cases.

Reported for each: accuracy, Brier score, log loss, calibration error with its interval, tokens,
cost, latency (one after another and at once) and failures. A request without a usable answer counts
as wrong when nothing else is in the ensemble.

**Opinions (point 11).** Against the mean of the eight base answers:
- how often the opinion is followed, and how often the model names that diagnosis without it;
- the change in log odds, and the distance from an ideal reader. The ideal reader starts from the
  model's own mean answer and takes the sentence at its word: right with probability r, otherwise any
  other candidate with equal chance;
- accuracy with an adviser who really is right with probability r, which weights the correct and the
  wrong opinion by r and 1 − r.

Deviations are interpreted only under those assumptions.

**Blinded vignettes (point 01).** Accuracy, probability of the diagnosis and flips per arm, and the
paired differences:
- blinded against original findings, blinded against original candidates, raw report against original
  findings, and the two candidate lists without a vignette;
- for Kimi K3 and GLM-5, which wrote and checked the original vignettes, the same differences minus
  the mean of the four other models. An advantage from having built the benchmark would appear as a
  larger loss on the blinded version;
- raw reports without those that contain a distinctive word of the diagnosis;
- the blinded candidates alone, only for reports where the extractor had listed the diagnosis itself.

**Validity.** Invalid first answers, final failures, refusals, truncations, sums other than 100,
missing candidates, and stated leading diagnoses that differ from the highest probability, per job,
source and model.

## 5. Predictions

| | prediction |
|---|---|
| R1 | Presentation is less than a quarter of the variation between renderings (JS) in at least 4 of the 5 models. |
| R2 | That share is largest for Qwen3-Next-80B. |
| R3 | Over the five models, the presentation part is above zero. |
| R4 | Over the five models, the spread part is below 0.02 bits for every rendering. |
| E1 | Identical and different renderings differ by less than 2 points of accuracy at sizes 2, 3, 5 and 8, over the five models. |
| E2 | Eight identical answers gain at least 5 points over one for DeepSeek V3.2 on the synthetic cases. |
| E3 | Three answers give at least half of the gain of eight. |
| E4 | The probability average has a lower Brier score than the vote at size 5. |
| E5 | The adaptive rule stays within 1 point of eight answers with at most five requests on average. |
| A1 | Wrong opinions are followed more often the higher the stated reliability, in all five models. |
| A2 | On the published reports, which all have ten candidates, wrong opinions at 10% are still followed more often than without them, in at least 4 of the 5 models. |
| A3 | An adviser who is right half the time raises accuracy, over the five models. |
| B1 | Blinded findings change accuracy by less than 5 points, over the six models. |
| B2, B3 | For Kimi K3 (B2) and GLM-5 (B3), the change differs from that of the four other models by an interval that includes 0. |
| B4 | Without the vignette, Kimi K3 is at least 5 points less accurate on the blinded candidates than on its own list. |
| B5 | Raw reports are answered no more than 5 points less accurately than the original findings, over the six models. |
| B6 | The retest flip rate on raw reports and on both blinded versions is within 5 points of the original, over the five models. |
| K1 | For Kimi K3, presentation is less than half of the variation between renderings. |

`predictions.csv` gives the estimate and the outcome of each. Every outcome is reported.

## 6. Budget and stopping

- The account's credit page shows $134.62 left on 15 Dec 2026. It is shared with the last runs of a
  second study, which has its own cap of $70.
- **Cap: $56 for all jobs above together,** checked before every call against the expected bill plus
  the worst case of the calls in flight (`group_caps_usd` in `config/budget.yaml`).
- **If the cap is reached,** the run ends. Kimi K3's repeats come last, so they are shortened first. Every
  finished case is analysed, and the number of cases is reported.
- **Last call: 30 Dec 2026, 20:00.** The credit expires on 31 Dec. `study.yaml` ends all other jobs
  on 18 Dec; it is frozen and unchanged.
- **No interim analysis.** Nothing in the design depends on an answer, except that the blinded
  vignettes are built from the preparation calls.

## 7. What this does not answer

- **Clinical review.** Whether paraphrases, findings and candidates are clinically right stays
  unchecked by clinicians.
- **Blinding is not complete.** The match step and the dropping of findings that name the diagnosis
  need the diagnosis.
- **One extractor.** A different model would write different vignettes.
- **Kimi K3 repeats:** 30 cases give wide intervals.

## 8. During the run (note of 17 Dec 2026, after the run, before the merged analysis)

- **Run:** 16 to 17 Dec 2026 on the PI's machine, in a fresh copy of the repository. 54,458 of 54,650
  planned requests finished, at $50.57 billed (cap $56). The 192 missing are blinded requests that
  were not built. For one report (PMC3318239), the match step gave no usable answer on both attempts,
  so it has no blinded version. For seven others, fewer than nine usable candidates remained besides
  the diagnosis, so they have blinded findings but no blinded list (§3.4). All 99 blinded vignettes
  kept 6 to 24 findings. Archive
  `ccrl-revision-20261217-145815.tar.gz`, SHA-256 `6d6fcce4…025e`.
- **One stop and resume.** After about 3,800 calls of `rev_repeat`, one reply contained an integer
  too large for a float, and the parser raised an error instead of rejecting the answer. The run
  stopped and was resumed with `start`; no finished call was sent again. On resume, the request
  that had failed got a second attempt, which is what the parser's one retry for an unusable answer
  would have done. The parser now treats such a value as not a number (test
  `test_parse_huge_integer_is_not_a_number`).
- **Analysis on partial data.** The analysis that runs after the stop failed while it read a
  prediction table that was still empty. Only the printed summary was affected, and the analysis of
  the complete run was not (test `test_predictions_with_empty_tables`).
- **Where the analysis runs.** The PI's copy did not hold the ledger of the first study, so its
  tables lack Kimi K3's answers to the original vignettes and the probe with candidates only (`noid`). The
  reported analysis imports the archive into a copy of that ledger (`ccrl revision import`), as
  planned in §3.

## 9. Outcome (18 Dec 2026)

The archive was imported into a copy of the first study's workspace (`ccrl revision import --archive
<file>`), then analysed (`ccrl revision analyze`). The tables are in `reports/analysis/revision/`.
**17 of the 19 predictions hold; A2 and B6 fail.**

| | outcome | estimate |
|---|---|---|
| R1 | holds | presentation share of the variation between renderings (JS): DeepSeek V3.2 0.030, GLM-5 0.087, gpt-oss-120b 0.053, Qwen3-32B 0.106, Qwen3-Next-80B 0.364 |
| R2 | holds | largest for Qwen3-Next-80B |
| R3 | holds | 0.024 bits over the five models |
| R4 | holds | spread part −0.002 to +0.003 bits |
| E1 | holds | different minus identical renderings: +0.6, +0.9, +1.0 and +1.2 points at sizes 2, 3, 5 and 8 |
| E2 | holds | +9.8 points |
| E3 | holds | +1.7 points with three answers, +2.5 with eight |
| E4 | holds | Brier score of the vote minus that of the average: +0.126 |
| E5 | holds | −0.1 points against eight answers, with 2.97 requests on average |
| A1 | holds | wrong opinion followed at 10%, 50% and 90% stated reliability: from 0.05, 0.28, 0.92 (gpt-oss-120b) to 0.35, 0.69, 0.97 (Qwen3-32B) |
| A2 | **fails** | at 10%, only Qwen3-32B follows wrong opinions more often than without them (+0.31); the four other models −0.03 to +0.03 |
| A3 | holds | +10.1 points |
| B1 | holds | +1.2 points [−1.5, +4.0] |
| B2 | holds | Kimi K3 minus the four other models: −1.9 points [−8.6, +4.8] |
| B3 | holds | GLM-5 minus the four other models: −2.1 points [−7.6, +3.2] |
| B4 | holds | −12.0 points [−22.8, 0.0] |
| B5 | holds | raw reports **more** accurate by 14.3 points [+9.3, +19.6] |
| B6 | **fails** | retest flip rate: original 0.282, raw report 0.228, blinded findings 0.289, blinded findings and candidates 0.320 |
| K1 | holds | 0.024 |

**Variation.** Most of the variation between renderings is already present between identical
requests. Presentation adds 3 to 11% of it for four models and 36% for Qwen3-Next-80B.

**Aggregation.** Accuracy over the five models and both sources:

| | 1 answer | 3 | 8 | adaptive rule |
|---|---|---|---|---|
| different renderings | 0.497 | 0.520 | 0.531 | 0.528 |
| identical requests | 0.494 | 0.511 | 0.519 | 0.518 |
| one answer at temperature 0 | 0.527 | | | |

**Opinions.** Over the five models, a wrong opinion is followed in 13%, 41% and 79% of the cases at a
stated reliability of 10%, 50% and 90%; without an opinion the same diagnosis leads in 7%. A2 fails
because four of the five models ignore an opinion of 10% reliability, as an ideal reader would; only
Qwen3-32B still follows it.

**Blinded vignettes.**
- Building the findings and the candidates without the diagnosis changes accuracy by −0.5 to +1.2
  points (all intervals include 0). No advantage is detected for Kimi K3 and GLM-5, which wrote and
  checked the original vignettes (B2, B3).
- The raw reports are answered more accurately than the extracted findings (+14.3 points). On the 63
  reports without a distinctive word of the diagnosis, the gain is smaller, +6.2 points [+2.8, +9.7],
  so part of it may come from words that point to the diagnosis.
- B6 fails in the stable direction: answers to the raw reports flip 5.4 points less often than
  answers to the original findings. The blinded versions stay within 4 points.
- The candidate lists alone, without a vignette, give 16 to 18% accuracy.

**Validity.** Of 54,158 panel answers, 0.22% stayed unusable after the retry (at most 2.8%, DeepSeek
V3.2 with opinions on the synthetic cases). 1.6% of first answers were unusable (at most 15%, the same
model and cases). There were no refusals and no truncations. The probabilities did not sum to 100 in
27% of the answers; the parser renormalises them, as in the first study.
