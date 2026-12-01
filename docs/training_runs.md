# Training run log (Paper 2)

Every completed run is listed here, including runs stopped by a safeguard, as the OSF
registration requires (osf.io/4xmq7). The run directories are archived under
`E:\ccrl-data\lambda_runs\` on the analysis machine. They will be deposited with the Paper 2
artefacts.

## Environment (Lambda, 27 Nov 2026)

| | |
|---|---|
| software | vLLM 0.11.0, torch 2.8.0+cu128, transformers 4.57.6, peft 0.21.3 (`runs/env/pip-freeze-final.txt`) |
| hardware | 1× H100 80 GB PCIe (coherence-reward arm), 1× A100 40 GB SXM4 (RLVR arm, `GPU_MEM=0.45 VLLM_SLEEP=1`) |
| speed | 62 s per GRPO step on the H100 with vLLM rollouts (10 s of it generation), against 173 s with transformers `generate` |
| engine agreement | vLLM and training log-probs agree: mean importance weight `tis_w` = 1.000 |
| `tau_I` | 0.788, the 95th percentile of the untrained Qwen3-4B's pilot retest JS (30 cases: median 0.026; 5 flips, two of them confident at JS 0.97). Kept as registered |

## Untrained baselines (Qwen3-4B, thinking off, confirmatory items)

| | DDXPlus top-1 | DDXPlus retest flip | DDXPlus JS order / retest | MedCaseReasoning top-1 | MedCaseReasoning retest flip |
|---|---|---|---|---|---|
| temperature 0.7 (registered decoding) | 0.330 | 0.250 | 0.314 / 0.228 | 0.107 | 0.120 |
| temperature 0 | 0.320 | 0.040 | 0.223 / 0.030 | 0.107 | 0.010 |

- **At temperature 0 the order effect stays large** (0.22 against a retest JS of 0.03). Coherence
  training has a real systematic effect to remove, not only noise.
- **On real case reports the untrained 4B model is at chance** (10 candidates). Its answers are
  not degenerate: no positional bias, and a mean top probability of 0.52. This matters for H5
  (top-3 non-inferiority on real cases).

## Runs

| run | GPU | steps | outcome |
|---|---|---|---|
| `ccr_acc_fid_s0` (attempt 1) | H100 | 10 / 300 | stopped by the collapse safeguard at step 10 (M 0.289 against a 5-step baseline of 0.434) |
| `rlvr_s0` (attempt 1) | A100 | 13 / 300 | stopped by the collapse safeguard at step 13 (M 0.316 against 0.452) |

**Neither run collapsed:**

- invalid answers 0%;
- entropy steady at about 0.015;
- KL to the reference at most 0.003, so the policies had barely moved;
- rewards steady.

**The safeguard fired on batch noise.** M is computed on 16 patients per step. Its step-to-step
coefficient of variation was 0.26 (CCR) and 0.16 (RLVR). A *single* step 30% below a *5-step*
mean is therefore a routine event. The RLVR arm, which does not optimise M at all, tripped it
after 13 steps.

## Change to the collapse safeguard (dated 27 Nov 2026, before any further run)

| | definition |
|---|---|
| **was** | stop when M at the current step is more than 30% below the mean of the first 5 steps |
| **now** | stop when the **mean M over the last 20 steps** is more than 30% below the **mean of the first 10 steps** (checked from step 21; `collapse_check` in `src/ccrl/train/grpo.py`) |

- **The threshold is unchanged.** Only the noise in the comparison is reduced.
- **It still catches real collapse.** At the measured noise, a stationary run never triggers it
  (tested on 300 simulated steps with a CV of 0.25). A collapse to M ≈ 0 triggers within 20 steps
  (tests in `tests/test_vllm_backend.py`).
- **The M history is read back from the run log on resume,** so the baseline survives a restart.
- **Both arms of the decisive pair are rerun from scratch** under the new rule.

## Other changes before the rerun (27 Nov 2026; [audit_2026-11-27.md](audit_2026-11-27.md))

These were all made before any further training run:

- Each patient group uses its own candidate count. 29 real training cases have 9 candidates, so
  without this the label-free arm crashes.
- The x- invariance term uses a leave-one-out mean.
- Advantages use a per-rendering baseline (`advantage_baseline: rendering`).
- `tau_I = 0.788` is set in the base config for every arm. Qwen3-8B runs measure their own
  value from the untrained 8B's pilot evaluation, by the same rule.
- The registered tests H2–H7 are implemented in `ccrl train hypotheses`.
- Every trained model is also evaluated at temperature 0, and on the post-freeze real case
  reports once they exist.

## Rerun after the audit (27 Nov 2026)

| run | GPU | steps | outcome |
|---|---|---|---|
| `ccr_acc_fid_s0` (attempt 2) | H100 | 21 / 300 | stopped by the collapse safeguard: 20-step mean M 0.266 against a 10-step baseline of 0.418 |
| `rlvr_s0` (attempt 2) | A100 | 36 / 300 | stopped by the collapse safeguard: 20-step mean M 0.315 against 0.452 (−30.4%) |

**This time the decline is real, not noise.** M by 5-step block was 0.45 → 0.39 → 0.18 → 0.14 →
0.12 (CCR) and 0.44 → … → 0.31 (RLVR).

Evaluation of the stopped adapters (DDXPlus, temperature 0.7):

| | top-1 | mean top probability | posterior entropy (nats; uniform = 3.89) | distinct top-1 answers | JS order |
|---|---|---|---|---|---|
| untrained | 0.330 | 0.666 | 1.55 | 39 | 0.314 |
| RLVR, 36 steps | 0.350 | 0.423 | 2.62 | 39 | 0.187 |
| CCR+acc+fid, 21 steps | 0.330 | 0.235 | 3.37 | 37 | 0.065 |

**Diagnosis.** The coherence reward reduced incoherence mainly by **hedging**: it flattened every
posterior towards uniform.

- **Accuracy and the argmax** did not change. The cross-patient information M fell to 0.12,
  i.e. the answers stopped being patient-specific.
- **Why the gate failed.** The M and sensitivity gates are batch-level multipliers. Under
  group-relative advantages they give no individual rollout a reason to avoid flatness.
- **What rewarded flatness.** The invariance term (flatter answers diverge less) and the Brier
  accuracy term (an overconfident model gains by hedging) both do.
- **The counterweight was too weak.** Fidelity fell from 0.28 to 0.02, but at γ = 0.5 it was
  outweighed.

Proposition 4 (gates exclude collapse) holds for the optimum of the expected reward. It does not
constrain the per-rollout gradient that GRPO follows. RLVR also drifted towards flatter
posteriors, but much less.

### Revised diagnosis (27 Nov 2026, same day): two mechanisms, not one

Reading the stopped adapters' raw answers changed the picture
([amendment_4.md](amendment_4.md)).

- **The flattening was filler, not stated hedging.** The prompt asks for percentages that sum to
  100. The trained models kept their top diagnosis and wrote 2–5 for all 48 other codes, and the
  parser renormalises any sum.
  - Answers summing to 100 ± 2: untrained 30%, RLVR-36 16%, CCR-21 0%.
  - Median raw sum: 147, 199 and 178.
  - This also explains why RLVR, whose binary reward ignores the stated probabilities, flattened.
- **The gates never reached the update.** M and G_S are batch statistics. Per-rendering advantages
  hold them fixed (theory.md, Proposition 6). The coherence run's batch reward fell from 1.22 to
  0.75 while each rollout's own terms improved.
- **The estimator audit reproduces this with no language model** (theory.md §6). Under the
  registered credit, M falls from 0.58 to 0.005 and the answer becomes uniform. Under team credit,
  M holds at 0.50 and the invariance gain comes from lower presentation sensitivity.
- **The raw H2 endpoint can be gamed.** RLVR-36's total incoherence fell 34% through flattening
  alone, while normalised incoherence did not move (0.363 → 0.365).

Changes before the next run: strict readout for the reward, team credit, and the safeguard on the
registered readout's M (Amendment 4).

## Stage A (started 27 Nov 2026, 23:00 UTC; [plan_final.md](plan_final.md), [amendment_5.md](amendment_5.md))

**Hardware.** No H100 PCIe was available, so stage A started on one H100 SXM5 ($4.89/h) and one
A100 40 GB ($1.99/h).

**The H100 was lost before any result.**

- **What it did.** It finished the untrained-model evaluations: confirmatory items at
  temperature 0.7 and 0, pilot, and MMLU-Pro/GSM8K. These were copied back and reused.
- **What failed.** Its first coherence run ran out of memory at step 3: the shared-prompt pass at
  4,096 tokens, with vLLM holding 26 GB.
- **How it was lost.** Minutes later the instance became unreachable, and Lambda then reported it
  as terminated. Our scripts did not terminate it: the orchestrator log has no terminate call. The
  cause is unknown.
- **What it showed.** Before failing, the shared pass ran at about 22 s per step, against 78 s
  before.

**Replacement.** No single H100 was available afterwards, so the coherence queue moved to a second
A100 40 GB.

- **The shared pass does not fit a 40 GB card** without checkpointing: its smallest unit is one
  prompt with its four rollouts. The GPU check found no size that fits.
- **Both A100s therefore train with the unshared pass and gradient checkpointing,** which is the
  pass every earlier run used. The two passes are the same computation: equal in fp32
  (`tests/test_shared_prompt.py`), and on the H100 within bf16 noise.
- **Result:** no stage A run uses the shared pass.

**Orchestration fixes made during the launch,** before any training result:

- the process check matched its own SSH command line;
- the GPU check retried inside its exception handler, so the failed pass was never freed;
- a machine unreachable for 30 minutes is now terminated, so it stops billing.

### Stage A registered results (28 Nov 2026)

Every registered stage A arm has run. Analysis: `ccrl train hypotheses`. Evaluations are in
`E:\ccrl-data\lambda_runs\stage_a_eval` (outside the repo).
- **No run was stopped** by the collapse safeguard.
- **Go/no-go at step 50 of CCR seed 0 passed:** sum-to-100 compliance 0.97, pilot flip rate
  0.25 → 0.13. Pilot answer entropy fell to about 0: answers were already one-hot.

**DDXPlus confirmatory set** (300 cases, temperature 0.7):

| arm | top-1 | Brier | total incoherence | flip rate | normalised incoherence | selectivity | answer entropy | distinct top-1 |
|---|---|---|---|---|---|---|---|---|
| untrained | 0.327 | 1.040 | 0.270 | 0.318 | 0.354 | 1.10 | 1.54 | 40 |
| RLVR s0 / s1 | 0.643 / 0.623 | 0.695 / 0.753 | 0.126 / 0.112 | 0.126 / 0.112 | 0.129 / 0.116 | 1.28 / 1.63 | 0.01 / 0.00 | 45 / 38 |
| Brier-only | 0.627 | 0.747 | 0.132 | 0.132 | 0.137 | 1.21 | 0.00 | 40 |
| CCR s0 / s1 | 0.390 / 0.377 | 1.220 / 1.247 | 0.059 / 0.070 | 0.059 / 0.070 | 0.064 / 0.075 | 2.41 / 2.10 | 0.00 | 23 / 26 |
| cell A: team credit, lenient readout (60 steps) | 0.320 | 0.967 | 0.171 | 0.277 | 0.256 | 1.09 | 1.76 | 39 |
| cell B: registered credit, strict readout (60 steps) | 0.433 | 1.133 | 0.154 | 0.154 | 0.164 | 1.27 | 0.00 | 33 |
| BCT | 0.350 | 1.025 | 0.348 | 0.372 | 0.436 | 1.10 | 1.39 | 33 |
| self-consistency SFT | 0.327 | 0.884 | 0.145 | 0.314 | 0.249 | 1.21 | 2.27 | 31 |
| CCR trained on real cases | 0.233 | 1.487 | 0.203 | 0.217 | 0.232 | 1.08 | 0.05 | 26 |
| RLVR trained on real cases | 0.227 | 1.448 | 0.149 | 0.222 | 0.227 | 1.21 | 0.22 | 13 |

**MedCaseReasoning** (300 published cases):

| arm | top-1 | total incoherence | flip rate |
|---|---|---|---|
| untrained | 0.107 | 0.092 | 0.245 |
| RLVR s0 / s1 | 0.167 / 0.150 | 0.201 / 0.220 | 0.201 / 0.220 |
| Brier-only | 0.173 | 0.205 | 0.205 |
| CCR s0 / s1 | 0.127 / 0.100 | 0.171 / 0.185 | 0.171 / 0.185 |
| CCR trained on real cases | 0.137 | 0.099 | 0.099 |
| RLVR trained on real cases | **0.377** | 0.110 | 0.110 |

**Registered hypotheses** (CCR against RLVR, both seeds pooled):

- **H2:** total incoherence is 46% lower (95% CI 34–57%). Against the registered 25% threshold,
  with Holm over the four families:
  - supported for order (p_holm 0.002) and irrelevant cues (0.005);
  - not supported for duplication or paraphrase (0.171 each).
- **H2 guard (Amendment 5):** holds. M is 0.49 against m0 0.459. The Amendment 4 rule (M at least
  90% of RLVR's 0.62) fails.
- **H3:** fails. Top-1 is −25.0 points, with a one-sided 95% bound of −28.5 against a margin
  of −2.
- **H4:** the incoherence reduction transfers to held-out pathologies and to MedCaseReasoning.
- **H7:** not supported.
- **General capability (non-inferiority within 1.5 points of the untrained model):**
  - GSM8K passes for every arm except CCR seed 1 and BCT;
  - MMLU-Pro fails for both RL arms (about −1.3 to −2.5 points; bounds below −1.5);
  - MMLU-Pro passes for Brier-only, BCT and self-consistency SFT.

**Primary endpoints:**
- CCR is better than RLVR, Brier-only, BCT, self-consistency SFT and the untrained model on all
  three endpoints (Holm p ≤ 0.001 each).
- Both seeds have the same sign against RLVR on all three.

**Mechanism: majority lock-in** (`hypotheses.majority_lockin`). On the 67% of DDXPlus cases where
the untrained model's majority answer is wrong, CCR is right on 18% (s0) and 20% (s1). RLVR is
right on 57% and 48%, and Brier-only on 50%. Where the majority is right, every arm scores
0.80–0.92. See [amendment_7.md](amendment_7.md) §B.

**Audit predictions** (claim C7, [audit_predictions.md](audit_predictions.md)) against what happened:

| arm | predicted | observed |
|---|---|---|
| RLVR | no collapse | no collapse |
| CCR | no collapse; presentation divergence about equal to RLVR's | no collapse; divergence about half of RLVR's, with accuracy lost to lock-in |
| Brier-only | stopped early (about step 23) | not stopped; behaves like RLVR |
| cell A (team credit, lenient readout) | no collapse | filler answers: 9% sum to 100 at step 60, M 0.41 < m0 (60 steps, safeguard not fired) |
| cell B (registered credit, strict readout) | stopped early (about step 24) | not stopped; no hedging |

Four of the five predictions for the mechanism arms and the method are wrong. The data point to
the readout, not the credit, as what prevents the filler collapse. The audit's simulator
models neither majority lock-in nor the one-hot policies seen here.

**Cost and hardware.**

| machine | cost |
|---|---|
| H100 SXM5 (lost) | about $7.50 |
| A100 #1 (RLVR s0 and s1, BCT, self-consistency SFT) | $13.10 |
| A100 #2 (coherence queue) | $31 until 15:53 UTC, including about 2 h idle after its queue finished |

The orchestrator for A100 #2 did not act on DONE; it was stopped by hand before it could terminate
the machine.

**Next:** the Amendment 7 arms (`ccr_gated`, `ccr_b025`, seeds 0 and 1) on A100 #2 from
15:53 UTC.

### Amendment 7 results (29 Nov 2026)

Four runs: `ccr_gated` and `ccr_b025`, seeds 0 and 1, on A100 #2.
- **Training:** all 300 steps, safeguard never fired.
- **Shutdown:** the machine was terminated by its orchestrator at 00:50 UTC, and adapters were
  uploaded.

**DDXPlus confirmatory set**, seeds pooled:

| arm | β | coherence gated on correctness | top-1 (s0 / s1) | flip rate (s0 / s1) | normalised incoherence | right when untrained majority wrong | distinct top-1 |
|---|---|---|---|---|---|---|---|
| RLVR | – | – | 0.643 / 0.623 | 0.126 / 0.112 | 0.122 | 0.57 / 0.48 | 45 / 38 |
| Brier-only | 0 | – | 0.627 | 0.132 | 0.137 | 0.50 | 40 |
| `ccr_gated` | 1 | yes | 0.633 / 0.617 | 0.105 / 0.133 | 0.123 | 0.51 / 0.50 | 39 / 40 |
| `ccr_b025` | 0.25 | no | 0.557 / 0.560 | 0.092 / 0.110 | 0.105 | 0.41 / 0.40 | 37 / 34 |
| CCR (registered) | 1 | no | 0.390 / 0.377 | 0.059 / 0.070 | 0.070 | 0.18 / 0.20 | 23 / 26 |

**Pre-specified tests against RLVR** ([amendment_7.md](amendment_7.md) §D):

| test | `ccr_gated` | `ccr_b025` |
|---|---|---|
| top-1 non-inferior within 2 points (97.5% bound) | −0.8 points, bound −4.7: **not shown** | −7.5 points, bound −11.0: **fails** |
| flip rate (Holm over 6) | 0.119 vs 0.119, p_holm 1.0 | 0.101 vs 0.119, p 0.023, p_holm 0.14 |
| normalised incoherence | 0.123 vs 0.122, p_holm 1.0 | 0.105 vs 0.122, p 0.034, p_holm 0.17 |
| selectivity | 1.42 vs 1.44, p_holm 1.0 | 1.52 vs 1.44, p_holm 1.0 |
| H2 guard | fails (not lower than RLVR) | holds |
| same sign on both seeds | no | flip rate and normalised incoherence yes, selectivity no |
| **passes all four** | **no** | **no** |

**Secondary.**
- **Against Brier-only:** `ccr_b025` has a lower flip rate and normalised incoherence (Holm
  p 0.036 each). `ccr_gated` does not differ from Brier-only.
- **General capability:** all four runs are non-inferior on MMLU-Pro, unlike RLVR and the registered
  method. GSM8K passes except for `ccr_gated` seed 0 (bound −1.5).
- **MedCaseReasoning:** unchanged from RLVR for both arms (top-1 0.13–0.16).

**Predictions** (§E, written before the runs):
- **`ccr_gated` confirmed:**
  - top-1 is within the predicted 0.58–0.66;
  - lock-in is gone (0.50 ≥ 0.45);
  - the coherence advantage over RLVR is too small to detect: none.
- **`ccr_b025` confirmed:** top-1 0.56 and flip rate 0.10, both within the predicted ranges.
- **The stated consequence follows:** once correctness is required, the coherence term contributes
  nothing, and along the additive family every consistency gain over RLVR costs accuracy.

**Power.** With 300 cases, the paired SD of the top-1 difference makes the 97.5% bound about 4
points below the estimate. A 2-point margin can therefore only be shown by an arm that is more
accurate than RLVR. The registered H3 margin has the same limitation, which was not noticed when
it was set. This changes no conclusion here: the registered method and `ccr_b025` are well below
the margin on their point estimates. It is reported.

**Decision** (§D, fixed in advance): neither arm passes. Paper 2 reports:
- the registered result;
- the majority lock-in mechanism;
- the accuracy–coherence trade-off of the additive reward (β = 0, 0.25, 1);
- that gating removes both the accuracy cost and the coherence gain.

**Lambda spend for stage A:** about $88 of the $100.

| item | cost |
|---|---|
| H100 (lost) | $7.50 |
| A100 #1 | $13.10 |
| A100 #2 | $48.60 |
| earlier attempts | $18 |

The Amendment 7 runs themselves cost about $17.

### Amendment 9 results (30 Nov 2026)

One A100 40 GB, 18:50–03:27 UTC, about $17.20 ([amendment_9.md](amendment_9.md)).

**The additive reward's trade-off**, DDXPlus. Seeds are pooled where two exist (β = 0.5); the
confirmatory and replication sets have 300 cases each.

| β | arm | top-1, confirmatory / replication | flip rate, confirmatory / replication | right where the untrained majority is wrong | right where it is right |
|---|---|---|---|---|---|
| 0 | Brier-only | 0.627 / 0.650 | 0.132 / 0.123 | 0.50 / 0.53 | 0.89 / 0.91 |
| 0.25 | `ccr_b025` | 0.558 / 0.592 | 0.101 / 0.100 | 0.41 / 0.46 | 0.86 / 0.87 |
| 0.5 | `ccr_b050` | 0.518 / 0.553 | 0.085 / 0.080 | 0.34 / 0.38 | 0.88 / 0.91 |
| 0.75 | `ccr_b075` | 0.380 / 0.403 | 0.077 / 0.090 | 0.16 / 0.19 | 0.82 / 0.85 |
| 1 | CCR | 0.383 / 0.390 | 0.064 / 0.066 | 0.19 / 0.19 | 0.80 / 0.84 |
| – | RLVR | 0.633 / 0.655 | 0.119 / 0.125 | 0.52 / 0.56 | 0.87 / 0.88 |

- **Where the cliff is.** Accuracy falls between β = 0.5 and 0.75. Above that, the policy repeats
  the wrong majority and stops learning those cases.
- **Majority-right cases** stay at 0.80–0.91 throughout, so the loss is entirely in cases the
  untrained model gets wrong.
- **Against RLVR:**
  - every β that lowers the flip rate costs at least 7 points of top-1;
  - β = 0.75 is dominated by β = 0.5.
- **General capability:** MMLU-Pro and GSM8K are unchanged for the new arms (0.39–0.41 and
  0.90).

**Replication set** (`panel_ext`, 300 new DDXPlus cases) and the 600 pooled cases:

| test | replication | 600 pooled |
|---|---|---|
| H2: total incoherence, CCR vs RLVR | −47% [35, 58] | −47% [38, 54]; order, duplication, paraphrase and cue all supported |
| H3: top-1 within 2 points | −26.5, bound −30.0: fails | −25.8, bound −28.2: fails |
| primary endpoints, CCR vs RLVR | all three supported | all three supported |
| `ccr_gated` top-1 / flip | +0.2 points / not lower (p_holm 0.26) | −0.3 points, bound −3.0 / not lower |
| `ccr_b025` flip and normalised incoherence | lower (p_holm 0.02, 0.03), −6.3 points | lower (p_holm 0.006), −6.9 points |

**Post-freeze cases and the candidate-list check.**

| model | top-1, MedCaseReasoning panel: with case / details withheld | top-1, fresh cases: with case / details withheld |
|---|---|---|
| untrained | 0.107 / 0.040 | 0.088 / 0.132 |
| `rlvr_mcr` | 0.387 / **0.347** | 0.426 / **0.441** |
| `ccr_mcr` | 0.137 / 0.093 | 0.147 / 0.088 |
| `rlvr` (DDXPlus-trained) | 0.163 / 0.080 | 0.103 / 0.103 |

**The real-case RLVR gain is a candidate-list shortcut.** It survives withholding every clinical
detail: 86% of it on the panel and all of it on the fresh cases. Its real-case result in Paper 2
is reported as such.

### Amendment 10 results: stage B and the addendum (1 Dec 2026)

Evaluations in `E:/ccrl-data/lambda_runs/stageb_eval` (archive: `lambda_runs/stage_b5`, `stage_b6`);
figures and tests from the Paper 2 scripts (`make_figures.py`, `stats.py`).

**The addendum machine stopped early.** The first local watcher of the addendum was not stopped
when a second one replaced it. It terminated the GH200 on its original 6.5 h deadline (21:29 ET,
30 Nov), during the post-training evaluations of `ccr_b050` seed 2 and before `ccr_b025` seed 2
began. Everything earlier was copied back. A second GH200 (1.6 h, about $4) ran `ccr_b025` seed 2 and
the missing replication and fresh-case evaluations of `ccr_b050` seed 2. Addendum spend: about $21.

**Predictions of §C and §E, checked:**

| prediction | result | verdict |
|---|---|---|
| 1. CCR seed 2 top-1 in 0.33–0.45 | 0.383 | holds |
| 1. third seeds keep the sign of the primary endpoints | yes, for CCR, gated and RLVR | holds |
| 1. 3-seed H2 and H3 conclusions equal the 2-seed ones | H3 fails as before (−25.3 points, bound −28.7); H2 now misses the 25% threshold on the confirmatory set (−35% [22, 46]) and passes on the 600 pooled cases (−37% [28, 45]) | H3 holds, H2 changes |
| 2. label-free (DDXPlus): top-1 0.25–0.40 | 0.165 | fails: worse than predicted |
| 2. flip rate at most 0.10 | 0.072 | holds |
| 2. majority-right accuracy at least 0.75 / majority-wrong at most 0.15 | 0.41 / 0.035 | fails / holds |
| 2. repeats a wrong majority in at least 40% | 30% | fails |
| 3. label-free (real cases): top-1 at most 0.15 | 0.097 panel, 0.088 fresh | holds |
| 3. more coherent than the untrained model | answer change rate 0.165 vs 0.245 (panel), 0.183 vs 0.279 (fresh); total incoherence not tested | holds for the change rate |
| 4a. CCR flip lower than RLVR (Qwen3-8B, Llama-3.2-3B) | +0.036 and +0.021 (not lower) | fails in both |
| 4b. CCR top-1 more than 2 points below RLVR | −18.8 and −24.6 points | holds in both |
| 4c. majority-wrong accuracy of CCR at most half of RLVR's | 0.225 vs 0.575; 0.231 vs 0.543 | holds in both |
| 4d. gated within 3 points of RLVR, flip not lower by more than 0.02 | −0.2 (bound −2.5) and +2.5 (bound +0.8); flip +0.029 and +0.027 | holds in both |
| §E. new gated seeds within 3 points of RLVR | Qwen3-8B s1 0.677 (RLVR 0.680); Llama s1 0.663 (RLVR 0.637) | holds |
| §E. third β seeds within 3 points of the two-seed means | β 0.5: 0.503 (mean 0.518); β 0.25: 0.510 (mean 0.558) | holds for 0.5, fails for 0.25 |

**β family, Qwen3-4B, three seeds below the cliff** (confirmatory / replication top-1):
β 0 0.627 / 0.650; β 0.25 0.542 / 0.579; β 0.5 0.513 / 0.551; β 0.75 0.377 / 0.393; β 1 0.383 /
0.397. The cliff between 0.5 and 0.75 is unchanged; every weight that lowers the flip rate below
RLVR's now costs at least 9 points of top-1.

**Reading.**
- **Lock-in replicates across scale and family** (4b, 4c), and gating removes it in all three
  models (4d).
- **The stability benefit does not transfer** (4a): only Qwen3-4B answers more stably under CCR.
- **Coherence without labels collapses** instead of amplifying the majority (prediction 2): it
  loses majority-right cases too.
