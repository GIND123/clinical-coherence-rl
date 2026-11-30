# Amendment 10: stage B — third seeds, label-free coherence, a second model family and a second scale (30 Nov 2026)

Made **before any run below**, after stage A and Amendments 7 and 9 (§A–B) were analysed.

**Budget:** $200 more on Lambda (user, 30 Nov). This amendment plans about $115 on four machines;
the rest is a reserve for reruns.

**Why these runs.** Each one answers a question a reviewer of a single-model, two-seed study would
ask:
- is the result a seed accident?
- does it hold for another model family and another scale?
- what happens at the far end of the trade-off, coherence with no labels at all?

## A. Runs

Every run uses the registered training and evaluation protocol: 300 steps, the strict readout and
team credit. Its `post` evaluation covers:
- the confirmatory set at temperature 0.7 and 0;
- general capability;
- the 68 post-freeze cases;
- the 300 DDXPlus replication cases (`EXT=1`).

| machine | model | runs | guard |
|---|---|---|---|
| B1, A100 40 GB | Qwen3-4B | seed 2 of `rlvr`, `ccr_acc_fid` and `ccr_gated`; seed 1 of `ccr_b075` | $25 |
| B2, A100 40 GB | Qwen3-4B | `labelfree_ddx` seeds 0 and 1; `labelfree_mcr` seed 0 | $20 |
| B3, A100 40 GB | Llama-3.2-3B-Instruct | untrained evaluations; `rlvr`, `ccr_acc_fid` and `ccr_gated` seed 0; `rlvr` and `ccr_acc_fid` seed 1 | $28 |
| B4, GH200 96 GB | Qwen3-8B | untrained evaluations; `rlvr`, `ccr_acc_fid` and `ccr_gated` seed 0; `rlvr` and `ccr_acc_fid` seed 1 | $40 |

**Configs:**
- `labelfree_ddx`: coherence alone (α = γ = 0, β = 1, `label_free: true`) on DDXPlus training
  patients. This is the β → ∞ end of the Amendment 9 sweep.
- `labelfree_mcr` is the registered label-free arm on real cases (H5).
- `llama32_3b_*` and `qwen3_8b_*` are the 4B configs with only the model changed. The weights are
  the ungated `unsloth/Llama-3.2-3B-Instruct` mirror of Meta's model, and `Qwen/Qwen3-8B`.
- **Reward constants** (τ_I, δ_S, m0) are those of the 4B study for every model, so the reward is
  identical. They are not recalibrated per model.

**Format gate for Llama.** Llama is trained only if its untrained answers can earn the reward (phase
`smoke`): at least 50% of pilot answers parse, and at least 5% sum to 100 under the strict readout.
If not, the machine stops and the second family is reported as not trainable under this readout.

**Seeds.** The OSF registration specified 3 seeds per arm; stage A ran 2 for budget. Seed 2
completes the registered design for RLVR, CCR and the gated arm. The 2-seed results already reported
stand, and the 3-seed pooled analysis is reported alongside them.

## B. Analysis

These are the registered tests and the Amendment 7 and 9 tests, each pooled over seeds:
- H2 and H3 for CCR against RLVR;
- the three primary endpoints;
- the lock-in table, which uses each model's own untrained majority;
- the frontier.

They run per model family, on the confirmatory set and on the 600 pooled DDXPlus cases.

**Label-free arms.** Top-1, the primary endpoints and the lock-in table against the untrained model
and against RLVR. For `labelfree_mcr`, top-1 on the MedCaseReasoning panel and the fresh cases, and
registered H5.

## C. Predictions, written before the runs

1. **Third seeds:**
   - every seed has the same sign as seeds 0 and 1 on the three primary endpoints for CCR and
     `ccr_b025`-like arms;
   - CCR seed 2 top-1 is 0.33–0.45;
   - the 3-seed H2 and H3 conclusions equal the 2-seed ones.
2. **Label-free coherence (DDXPlus):**
   - top-1 0.25–0.40 (untrained 0.327);
   - flip rate at most 0.10 (untrained 0.318);
   - accuracy where the untrained majority is right at least 0.75, and where it is wrong at most
     0.15;
   - it repeats a wrong majority in at least 40% of those cases.

   That is, coherence without labels amplifies the untrained majority: it fixes almost nothing and
   locks in the rest.
3. **Label-free coherence (real cases):**
   - top-1 at most 0.15 on the MedCaseReasoning panel and on the fresh cases (untrained 0.107 and
     0.088);
   - lower total incoherence than the untrained model.
4. **Second family and second scale.** For each of Llama-3.2-3B and Qwen3-8B, seeds pooled:
   - (a) CCR has a lower flip rate than RLVR (one-sided 95%);
   - (b) CCR top-1 is more than 2 points below RLVR's (H3 fails);
   - (c) where the model's own untrained majority is wrong, CCR is right at most half as often as
     RLVR;
   - (d) `ccr_gated` is within 3 points of RLVR's top-1, and its flip rate is not more than 0.02
     below RLVR's.

   **If (b) and (c) fail for a model,** lock-in does not occur there, and Paper 2 reports the
   boundary. The 4B break-even argument predicts it occurs whenever the untrained majority is wrong
   on many cases, which is the case for every model here.

## D. Run

One orchestrator per machine (`scripts/stage_a_local.sh b1|b2|b3|b4 …`) copies results back and
terminates its machine when its queue ends or its guard is reached.

**Adapter uploads, from the local machine only:**
- Qwen3-4B to the existing repository;
- Qwen3-8B to `GOVINDFROM/coherence-reward-qwen3-8b-lora`;
- Llama adapters are kept local, because the Llama licence adds terms to redistribution.

## E. Addendum (30 Nov 2026): completing seeds, $20 more on Lambda

Written after the stage B results were copied back, before the runs below. One GH200, guard $19.

| run | why |
|---|---|
| `post:llama32_3b_ccr_acc_fid:1` | trained in stage B, but its evaluation was cut by the B3 guard |
| `llama32_3b_ccr_gated` seed 1 | a second seed for the gated arm on the second family |
| `qwen3_8b_ccr_gated` seed 1 | a second seed for the gated arm at the second scale |
| `ccr_b050` and `ccr_b025` seed 2 | three seeds at the two β values below the cliff |

**Predictions** are those of §C. Two additions:
- the new gated seeds are within 3 points of RLVR's top-1 for their family;
- the third β seeds fall within 3 points of the two-seed means (0.518 and 0.558).
