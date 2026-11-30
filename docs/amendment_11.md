# Amendment 11: self-hosted open-weight arm and revision analyses for Paper 1 (30 Nov 2026)

Made after an internal review of the Paper 1 draft, and **before any run below**. Everything here is
post hoc and will be reported as such.

## A. Self-hosted Qwen3-32B

**The questions it answers:**
- How much of the hosted instability comes from the service: its undisclosed default sampling
  settings, possible quantization and nondeterministic serving.
- At temperature 0, is the dependence on order and wording a property of the model, or an artefact
  of serving noise?

**Design.** `Qwen/Qwen3-32B`, the official bf16 open weights, served with vLLM 0.11 on one GH200
(96 GB), thinking off.
- **Items and prompts:** the main-panel items (`--set panel`, 600 cases × 10 renderings), with the
  same system and user prompts as on Bedrock.
- **Three passes:**

  | pass | decoding |
  |---|---|
  | `q32_t0_a` | temperature 0 |
  | `q32_t0_b` | temperature 0, a second independent pass |
  | `q32_t07` | temperature 0.7, top p 0.95, seeded per item |

**Analysis.** For each pass:
- the retest flip rate (base against the identical retest within the pass);
- the excess divergence of order and paraphrase beyond the retest (Eq. 1 of the paper);
- accuracy.

Across the two temperature-0 passes, the flip rate between identical requests answered in
different runs. The results are compared with Bedrock's Qwen3-32B at provider defaults and at
temperature 0 on the same cases.

**How the results are read:**
- **If self-hosted temperature 0 gives near-zero retest flips but order and wording still change
  the answer,** the presentation dependence is a property of the model's mapping from text to
  answer. It is not serving noise.
- **Whether that dependence is directional is tested separately** (§B).

## B. Revision analyses (no new calls)

| analysis | what it reports |
|---|---|
| ties | flip rates excluding tied leading diagnoses; flips stratified by the base answer's top-1 margin; top-3 set stability |
| equal-compute baselines for abstention | confidence and entropy of the aggregated answer; semantic entropy over the leading diagnoses of the eight answers; disagreement anchored on the aggregate |
| identical against meaning-preserving repeats | disagreement among five identical requests (main-panel base and retest, plus three `resample` replicates) against five meaning-preserving renderings |
| threshold transfer | θ chosen on the main panel at 70% coverage, applied unchanged to the replication sample, with the realised coverage and accuracy |
| judge sensitivity | open-ended flip rates under each judge |
| multiplicity | Holm adjustment within each model over its temperature-0 excess tests |
| directional order test | whether moving diagnostically strong findings earlier changes the gold probability consistently (primacy or recency) |
| other | byte-identical text at full scale; latency per call; cost per stage |

## C. Outcome (30 Nov 2026)

The self-hosted passes ran on a GH200 on 30 Nov 2026, about 30 minutes of compute. The first
GH200 attempt ran out of time behind the stage B queue; a second failed on a wrong command-line
flag after 6 minutes.

| | retest flip, synthetic / case reports | excess order, temperature 0 (bits) | accuracy |
|---|---|---|---|
| Bedrock, defaults | 0.34 / 0.43 | about 0 | 0.51 / 0.24 |
| Bedrock, temperature 0 | 0.11 / 0.18 | 0.13 / 0.09 | 0.51 / 0.24 |
| self-hosted, temperature 0 | 0.007 / 0.003 | 0.18 / 0.17 | 0.53 / 0.25 |
| self-hosted, temperature 0.7 | 0.16 / 0.20 | 0.06 / 0.07 | 0.56 / 0.24 |

- **Between the two temperature-0 passes:** 1.0–1.5% of items flip.
- **The hosted residual instability at temperature 0 is serving noise;** the self-hosted model almost
  never flips.
- **The dependence on order and wording belongs to the model.** It is even larger self-hosted.
- **The Bedrock defaults are noisier than temperature 0.7 with top-p 0.95.**
- **Accuracy is unchanged,** so there is no sign of a quantization penalty.
