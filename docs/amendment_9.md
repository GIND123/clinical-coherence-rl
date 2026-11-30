# Amendment 9: fresh-case and replication evaluations, and a coherence-weight sweep (29 Nov 2026)

Made **after** the results of stage A, Amendment 7 and the last Bedrock arms
([results_final_bedrock.md](results_final_bedrock.md)), and **before any run below**. Everything
here is post hoc, and the registered results stay primary.

**Budget:** $20 more on Lambda (user, 29 Nov). Lambda in total is then at most about $108.

**One A100 40 GB** ($1.99/h), queue `a9` in `scripts/lambda_stage_a.sh`. The queue guard is $18,
and setup is about $0.70.

**Qwen3-8B is not attempted.** Only 40 and 48 GB GPUs are available. An 8B model and its vLLM
engine leave almost no generation cache on 40 GB, so an RLVR and coherence pair would cost more than
the whole budget. It stays a stage B item.

## A. Evaluations of the stage A models (no training)

The adapters are fetched, weights only, from the public Hugging Face repository; no token goes to
the shared machine. Items, prompts, decoding (temperature 0.7) and parser are those of every
stage A evaluation.

| set | cases × renderings | models |
|---|---|---|
| `fresh`: post-freeze real case reports ([Amendment 3](amendment_3.md), 68 cases) | 68 × 10 | the untrained model and all 15 stage A adapters |
| `panel_ext`: the 300 DDXPlus replication cases of the Bedrock panel | 300 × 10 | the untrained model and the 9 DDXPlus RL adapters (RLVR, CCR, `ccr_gated`, `ccr_b025` with both seeds, Brier-only) |

**Why.** The fresh cases were in the registered post-training evaluation (`post` evaluates the set
whenever it exists). Its items arrived after stage A ended, so the set was skipped. `panel_ext`
doubles the DDXPlus test cases. With 300 cases the 97.5% bound on a top-1 difference lies about 4
points below the estimate ([training_runs.md](training_runs.md#amendment-7-results-29-nov-2026)).

**Analysis.** These are the same endpoints and tests as before: top-1, the three primary endpoints
and the majority lock-in table, with paired case bootstrap and seeds pooled.

1. **Fresh cases**, descriptive because n = 68:
   - (a) `rlvr_mcr` against the untrained model, top-1;
   - (b) `ccr_mcr` against `rlvr_mcr`, top-1 and flip rate;
   - (c) the pooled DDXPlus-trained CCR against RLVR, the three primary endpoints. This tests
     whether the consistency gain transfers to real cases no model can have seen.
2. **`panel_ext`, as an independent replication:**
   - registered H2 (CCR against RLVR on the primary endpoints);
   - H3 (top-1 non-inferior within 2 points);
   - the Amendment 7 tests for `ccr_gated` and `ccr_b025`.
3. **The 600 pooled DDXPlus cases** (confirmatory and `panel_ext`): the same tests as 2, reported
   as the power analysis. They do not replace the registered n = 300 results.

## B. Coherence-weight sweep

| config | change from `ccr_acc_fid` |
|---|---|
| `ccr_b050` | β = 0.5, at the break-even of the worked case (β ≈ 0.51, [Amendment 7](amendment_7.md) §B) |
| `ccr_b075` | β = 0.75, above it |

- **Unchanged:** everything else, as tested in `tests/test_coh_gate.py`.
- **Runs:** seed 0 of both, then seed 1 of β = 0.5 if the guard allows.
- **Evaluation:** each run gets the full `post` evaluation (confirmatory set at temperature 0.7 and
  0, general capability, fresh cases) plus `panel_ext`.

With Brier-only (β = 0), `ccr_b025` and the registered method (β = 1) this gives five points on the
additive reward's trade-off.

**Analysis.**
- **The frontier:** top-1 against flip rate, and against normalised incoherence, on the
  confirmatory set and on the 600 pooled cases.
- **The lock-in table** for each β.
- **Against RLVR:** the Amendment 7 tests for each new arm. There is no pass rule; the sweep is
  descriptive.

## C. Predictions, written before the runs

**Values the predictions build on** (stage A, DDXPlus confirmatory set, seed 0):

| β | top-1 | flip rate | right when the untrained majority is wrong |
|---|---|---|---|
| 0 (Brier-only) | 0.627 | 0.132 | 0.50 |
| 0.25 | 0.557 | 0.092 | 0.41 |
| 1 (CCR) | 0.390 | 0.059 | 0.18 |

**Sweep:**
1. **Top-1 falls with β** across 0, 0.25, 0.5, 0.75 and 1. One inversion within 2 points is allowed.
   - `ccr_b050`: 0.43–0.55.
   - `ccr_b075`: 0.37–0.48.
2. **Flip rate falls with β.**
   - `ccr_b050`: 0.06–0.10.
   - `ccr_b075`: 0.055–0.09.
3. **Lock-in deepens with β.**
   - **Majority-wrong cases** (where the untrained majority answer is wrong): the share answered
     correctly is 0.19–0.40 at β = 0.5 and at most 0.30 at β = 0.75.
   - **Majority-right cases:** accuracy stays at least 0.80 for every β.
   - So at every β the accuracy cost comes from the cases the untrained model gets wrong.
4. **No β beats RLVR on flip rate without losing more than 2 points of top-1.**

**Evaluations:**
5. **Fresh cases:**
   - `rlvr_mcr` is more accurate than the untrained model (lower bound > 0).
   - `ccr_mcr` is less accurate than `rlvr_mcr`.
   - On flip rate, DDXPlus-trained CCR does not differ detectably from RLVR. On real cases, every
     DDXPlus-trained arm scored a MedCaseReasoning top-1 of 0.13–0.16.
6. **`panel_ext`:**
   - H2 replicates: CCR has a lower flip rate than RLVR.
   - H3 fails again.
   - `ccr_gated` is within 3 points of RLVR's top-1, with no lower flip rate.
   - `ccr_b025` lies between Brier-only and CCR on both axes.

## E. Addendum (30 Nov 2026, 01:45 UTC): candidate-list check

Written after the first evaluations of §A had been copied back, and before the check below ran.

**What was seen.** On the fresh cases, `rlvr_mcr` reaches top-1 0.41 against 0.09 for the
untrained model.
- **A length shortcut matches that number exactly.** Picking the candidate with the longest name
  also scores 0.41 on these cases. It scores 0.15 on the MedCaseReasoning panel and 0.14 on the
  training cases.
- **But the model is not just picking long names.** `rlvr_mcr` picks the longest name in 24–29% of
  cases. Where the gold is not the longest name, it still scores 0.34 (panel) and 0.30 (fresh),
  against 0.10 and 0.05 untrained.
- **Candidate lists alone carry information.** In the contamination probe, the panel models reach
  top-1 0.09–0.37 from the candidate list alone (Kimi K3 0.37).

**Check.** The `noclin` items (`ccrl.panel.noclin`) are the base rendering of the 300 panel cases
and the 68 fresh cases with the vignette replaced by "The clinical details of this case are
withheld." Everything else is unchanged.
- **Models:** the untrained model, `rlvr_mcr`, `ccr_mcr` and `rlvr` seed 0.
- **Decoding:** the same as every evaluation.

**Analysis.** For each model and set:
- top-1 without the case;
- the share of the real-case gain that needs the case:
  (top-1 with the case − top-1 without) / (top-1 with − the untrained model's top-1 with), with a
  paired case bootstrap.

**Predictions:**
- **Untrained model:** at most 0.15 without the case.
- **`rlvr_mcr` without the case:**
  - 0.15–0.30 on the panel, so most of its gain needs the case;
  - higher on the fresh cases, by the length cue.
- **If it scores above 0.30 on the panel without the case,** much of the real-case gain is learnt
  from the candidate list. Paper 2 will then report it as such and not as clinical reasoning.

**Run.** On the same machine, after the queue:
- the evaluation of `ccr_b050` seed 1, whose `post` phase the $18 guard would block;
- the four `noclin` evaluations, about $1 in all.

The machine's total stays under $20.

## D. Run

```
EXTRA_ENV="GPU_MEM=0.45 VLLM_SLEEP=1 NO_SHARED=1" bash scripts/stage_a_local.sh a9 <id> <ip> 1.99 18
```

- **During the run:** evaluations and logs are copied back every 10 minutes, without weights. The
  fetched adapters are never copied back.
- **At the end:** the machine is terminated when the queue finishes or the cap is reached. The new
  adapters are uploaded from the local machine.

## F. Outcome (30 Nov 2026)

The machine ran 18:50–03:27 UTC; cost about $17.20. Results are in
[training_runs.md](training_runs.md#amendment-9-results-30-nov-2026).

- **Sweep (§C 1–4): every prediction held.**
  - Top-1 falls from 0.627 (β = 0) through 0.558 (0.25) and 0.518 (0.5, two seeds) to 0.380 (0.75)
    and 0.383 (1). The fall happens between β = 0.5 and 0.75, at the break-even of the worked case.
  - Majority-right accuracy stays at 0.82–0.89 for every β.
  - The 300 replication cases give the same curve.
- **Replication set (§C 6): every prediction held.**
  - H2 replicates: 47% lower total incoherence than RLVR. Over the 600 pooled cases, all four
    families are significant.
  - H3 fails again.
  - `ccr_gated` stays within 0.3 points of RLVR, with no coherence gain.
  - `ccr_b025` lies between Brier-only and CCR.
- **Fresh cases (§C 5):** these predictions held, but **§E reverses their reading.**
  - `rlvr_mcr` scores 0.426 with the case and **0.441 with the clinical details withheld**. On the
    MedCaseReasoning panel it scores 0.387 and 0.347.
  - So 86–100% of its real-case gain needs no clinical information. It is learnt from the
    candidate lists, whose gold is the authors' own diagnosis among generated distractors.
  - The untrained model is at chance without the case (0.04–0.13).
  - By §E, **Paper 2 reports this as a shortcut, not as transfer of clinical reasoning.**
- **DDXPlus is unaffected.** Its candidate list is the same 49 pathologies for every case, so the
  list carries no cue, and every DDXPlus result stands.
