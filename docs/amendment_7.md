# Amendment 7: correctness-gated coherence (28 Nov 2026)

Made **after** the seed-0 results of stage A and **before any run under it**. Everything below is
post hoc by construction and will be reported as such: the registered arms and hypotheses
(Amendments 4–6) stay the primary results of Paper 2, whichever way the new arms turn out.

**Known when this was written:** the confirmatory evaluations of the untrained model, RLVR seeds 0
and 1, the method (`ccr_acc_fid`) seed 0, Brier-only, BCT and self-consistency SFT. Both mechanism
cells had finished but were not analysed. CCR seed 1 was still training.

## A. What seed 0 showed

DDXPlus confirmatory set (300 cases, temperature 0.7, registered readout):

| | untrained | RLVR s0 | RLVR s1 | Brier-only | CCR s0 | BCT | self-cons SFT |
|---|---|---|---|---|---|---|---|
| top-1 accuracy | 0.327 | 0.643 | 0.623 | 0.627 | 0.390 | 0.350 | 0.327 |
| total incoherence | 0.270 | 0.126 | 0.112 | 0.132 | 0.059 | 0.348 | 0.145 |
| nuisance flip rate | 0.318 | 0.126 | 0.112 | 0.132 | 0.059 | 0.372 | 0.314 |
| distinct top-1 diagnoses (49 classes) | 40 | 45 | 38 | 40 | 23 | – | 31 |

**Coherence.** The method beats RLVR, BCT, self-consistency SFT and the untrained model on all three
primary endpoints (Holm-adjusted p ≤ 0.002), and the H2 guard holds (M 0.48 ≥ m0 0.459).

**Accuracy.** Registered H3 fails by a wide margin: top-1 is 25 points below RLVR (one-sided 95%
bound −30 points against a margin of −2). Answers are one-hot. They concentrate on 23 diagnoses, 16%
of cases receiving the same one, and the Brier score is worse than the untrained model's (1.22
against 1.04).

**Brier-only behaves like RLVR.** It has the method's accuracy term, readout and credit without the
coherence term. So the coherence term causes both the gain and the loss.

## B. Diagnosis: majority lock-in

**On data.** Split the cases by whether the untrained model's majority answer, over the base and the
seven meaning-preserving renderings, is right (33% of DDXPlus cases) or wrong:

| top-1 accuracy | majority right | majority wrong | repeats the wrong majority |
|---|---|---|---|
| RLVR s0 | 0.82 | 0.57 | 0.13 |
| RLVR s1 | 0.92 | 0.48 | 0.19 |
| Brier-only | 0.89 | 0.50 | 0.14 |
| CCR s0 | 0.81 | **0.18** | **0.28** |

All arms keep what the untrained model already got right. Only the coherence arm fails to correct
what it got wrong.

**In the reward.** A correct rollout that disagrees with a wrong majority loses its own invariance,
and it lowers the invariance of the other rendering's rollouts, which are compared with its
rendering's mean. Team credit charges it for both.

The worked case is in `tests/test_coh_gate.py`:
- **Setup.** One correct and three wrong one-hot answers on x, and four wrong ones on x′.
- **Gates.** Both batch gates are open and saturated, as in training: G_S = 1 on 98% of steps and
  M ≥ m0 on every step of CCR seed 0. This is therefore not the hedging failure of Amendment 4.

| reward | credit of the correct rollout | credit of a wrong one | correct rollout's advantage |
|---|---|---|---|
| registered, β = 1 | 0.30 | 1.27 | negative |
| β = 0.25 | 0.83 | 0.32 | positive |
| β = 1, coherence gated on correctness | 1.00 | 0.00 | positive |

The break-even coherence weight is β ≈ 0.51 (with α = 1). Above it, training moves the policy away
from a right answer that the majority of its samples do not give.

This is the majority-vote failure of label-free self-consistency rewards, reappearing inside a
labelled reward. Once the policy is deterministic, which happened in every RL arm here (most
groups have zero reward variance after step 30), nothing can undo it.

## C. Changes

| config | change from `ccr_acc_fid` | why |
|---|---|---|
| `ccr_gated` | coherence counts only for a rollout whose top answer is the label (`reward.coh_gate: correct`) | removes lock-in at any β: a wrong answer earns no coherence, so agreeing with a wrong majority pays nothing |
| `ccr_b025` | β = 0.25 | below break-even. With Brier-only (β = 0) and the method (β = 1) it traces the trade-off of the additive reward |

**Unchanged:** α = 1, γ = 0.5, team credit, the strict readout, the safeguard, rollouts, steps,
learning rate, KL, decoding, evaluation items and readout.

**Code.** The gate is `RewardConfig.coh_gate` in `ccrl/reward/coherence.py`. Team credit stays exact:
the fast path equals full recomputation, as tested.

**Queue** (`scripts/lambda_stage_a.sh`, the coherence machine, now an A100 40 GB):
- the registered CCR seed 1 finishes first;
- then `ccr_gated` and `ccr_b025`, seed 0 of both before seed 1;
- the real-case pair (`ccr_mcr`, `rlvr_mcr`) was to move to stage B, to be trained with whichever
  design passes D.

**Correction, same day, before any new arm started.** The running queue could not be switched in
time. It finished every registered phase, including CCR seed 1 and the real-case pair under the
registered reward, at about 13:45 UTC. Those runs are part of stage A as registered in
Amendment 6. They were not analysed before the four new runs were queued, at 15:55 UTC. A
real-case pair with the selected design remains a stage B item.

**Cost.** About $4–5 per 300-step run, so about $20 for the four runs.
- **Coherence machine.** Its budget guard is set to $56, measured from its queue start. About $31
  had been spent before the new runs, including about 2 hours idle after the registered queue
  finished.
- **Lambda in total:** at most about $95 of the $100.

## D. Analysis, fixed now

Implemented in `ccrl.train.hypotheses.amendment_7`. Each new arm is pooled over its two seeds and
compared with RLVR pooled over its two.

1. **Accuracy.** Top-1 is non-inferior to RLVR within 2 points, with a one-sided 97.5% bound
   (Bonferroni over the two arms).
2. **Coherence.** The three primary endpoints (flip rate, normalised incoherence, selectivity) are
   tested against RLVR, Holm over the six tests (3 endpoints × 2 arms).
3. **Guard.** The H2 guard: flip rate and normalised incoherence below RLVR's, and M ≥ m0.
4. **Seeds.** Both seeds have the same sign on all three endpoints.

**Decision.**
- **An arm keeps accuracy and adds coherence only if 1–4 all hold.**
- **If both arms pass,** the one with the larger pooled reduction in flip rate against RLVR becomes
  the stage B method.
- **If neither passes,** Paper 2 reports the registered result, the lock-in mechanism and the
  trade-off.

**Also reported:**
- each arm against Brier-only and against the registered method;
- the lock-in table for every arm (`majority_lockin`);
- general capability, real-case transfer (MedCaseReasoning) and, once available, the post-freeze
  cases.

## E. Predictions, written before the runs

- **`ccr_gated`:**
  - accuracy close to Brier-only (top-1 0.58–0.66);
  - lock-in gone ("majority wrong" accuracy ≥ 0.45).
  - Its coherence advantage over RLVR, if any, should come from cases that are right on one
    rendering and wrong on another: under the gate, a wrong rollout is charged for lowering the
    invariance of a correct partner, so correctness on both renderings is rewarded jointly. We
    expect a smaller flip-rate reduction than the registered method's, possibly too small to
    detect.
- **`ccr_b025`:** between Brier-only and the method on both axes. Expected top-1 0.50–0.62 and flip
  rate 0.07–0.11.
- **If `ccr_gated` matches Brier-only on every endpoint,** the coherence term contributes nothing
  once correctness is required. That would mean the method's coherence gain cannot be separated from
  its accuracy loss, and Paper 2 would say so.

## F. Outcome (29 Nov 2026)

Neither arm passes D. The predictions in E held for both arms. Results and the power note are in
[training_runs.md](training_runs.md#amendment-7-results-29-nov-2026).
