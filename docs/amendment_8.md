# Amendment 8: completing the Qwen3-32B temperature-0 arms, and a placebo identity probe (29 Nov 2026)

Made after the archive of 29 Nov 2026 (`ccrl-archive-20261129-054842.tar.gz`, SHA-256
`0a800546…9be96d`) was analysed, and **before any call below**. Part A completes registered arms
(Amendment 2). Part B is a new, post hoc probe, chosen after the contamination results were seen,
and will be reported as such.

## A. Qwen3-32B at temperature 0 stopped early

**What happened.** At temperature 0, Qwen3-32B sometimes repeats itself until it reaches its
output limit (16,384 tokens).
- The runner then retries once with the limit doubled, to 32,768. That is the model's whole context
  window, so Bedrock rejects the request (`ValidationException`: "maximum context length is 32768
  tokens").
- The runner treats a `ValidationException` as fatal for the model and stopped every remaining
  Qwen3-32B call of the job.
- This happened once in `temp0_panel` (28 Nov, 10:59) and once in `temp0_ext` (15:03).

| job | Qwen3-32B done | not run |
|---|---|---|
| `temp0_panel` | 1,104 of 6,000 | 4,896 |
| `temp0_ext` | 953 of 3,000 | 2,047 |

No other model or job was affected. All other Amendment 2, 3 and 6 calls are complete.

**Fix** (`ccrl/bedrock/runner.py`, tested in `tests/test_runner_context.py`). When the doubled
retry is rejected for exceeding the context window, the request ends as **truncated at the last
limit that fitted**. That is what every other model's request gets at the runner's ceiling. Other
`ValidationException`s, such as Kimi K3 refusing the temperature field, still halt the model.

**Effect on the analysis: none beyond completing it.** A truncated response is a parse failure for
any model, as registered. The number of such responses is reported.

## B. Placebo identity probe (`idswap`)

**Why.** Under `id`, the probe shows the PMCID, journal and year with the 10 candidates. It raises
top-1 above `noid` by 4–16 points, with the CI above 0 for five of six models
(`contamination_summary.csv`). Yet:
- **no verbatim recall:** no 8-gram is shared with the withheld text, and almost no case has a
  13-token shared sequence;
- **not the journal's specialty:** the effect is as large in general-journal cases (+9.7 points,
  110 cases) as in specialty-journal ones (+10.4);
- **not refusal under `noid`:** it remains when both answers are informative;
- **no year gradient:** it is not larger for older publications.

Two readings remain:
- recall of the publication behind the PMCID;
- a framing effect of being told the case is a known publication, together with what the journal
  and year imply.

`id` against `noid` cannot separate them.

**Design.** `idswap` is the `id` prompt, word for word, with the case's own candidates, journal and
year, but **another panel case's PMCID**.
- **Assignment:** one seeded cycle over the 300 panel cases (`placebo_partner`). No case keeps its
  own PMCID and every PMCID is used once.
- **Calls:** 300 cases × 6 models = 1,800, at provider-default decoding, under the existing
  `contamination` job.
- **Registered calls unchanged:** their request IDs are unchanged and all are done.
- **No new prompt file**, so the freeze is unchanged.

**Analysis** (`ccrl contamination analyze`). Per model, with paired case bootstrap CIs:
- `top1_id − top1_idswap` (and the same for gold probability): what the right PMCID adds;
- `top1_idswap − top1_noid`: what the framing, journal and year add without it.

**How the results are read:**
- **If `id − idswap` is above 0 and `idswap − noid` includes 0,** the gain is recall of the
  publication. Paper 1 reports it as contamination, with the sensitivity analysis of Amendment 2.
- **If `id − idswap` includes 0,** the gain does not depend on which publication is named, so it
  is not recall.
- **If both differences are above 0,** both mechanisms contribute, and both sizes are reported.

The registered `suspect` definition (Amendment 2) is unchanged.

## C. Analysis code added with no new calls

These implement analyses already specified in earlier amendments:

| | where | specified in |
|---|---|---|
| fresh cases against the MedCaseReasoning panel: flip-rate CI, accuracy difference, excess order and paraphrase | `secondary.fresh_vs_panel` | Amendment 3 §4, claims 1–2 |
| open-ended flip rates against the panel's on the same cases, models, renderings and decoding | `openended.vs_panel` | Amendment 6 §1, main comparison |
| `drift` against `panel_main`, paired by case | `secondary.ARMS`, `export.PANEL_JOBS` | Amendment 6 §2 |
| the estimands of `fresh_panel` used the main case index, so top-1, Brier, ECE and authority were missing for the fresh cases | `items.load_case_index` | bug fix |

## D. Cost and run

- **Expected cost:** about $1.10 for Part A and about $20 for Part B. Kimi K3 is most of B, at the
  $19.44 its `id` probe cost.
- **Caps:**
  - the `contamination` job cap rises from $70 to $95 (spent: $43.01);
  - the hard cap stays at $911 (committed: $737.77).
- **Who runs it:** Dr. Balu, with the same single command as before:
  `git pull && bash scripts/final_bedrock.sh start`. Every finished call is skipped, so only the
  calls above are sent. Then he uploads the new archive. There is nothing new to commit.
- **Deadline:** calls must finish by 18 Dec 2026.

## E. Outcome (30 Nov 2026)

Run by Dr. Balu on 29 Nov 2026; archive `ccrl-archive-20261129-185354.tar.gz` (SHA-256
`3c4b8e9b…85824e`). Results are in [results_final_bedrock.md](results_final_bedrock.md).

- **A.** All 9,000 Qwen3-32B temperature-0 calls are done. Two requests ended as truncated after the
  fix, the two that had halted the model. The registered temperature-0 claim holds for Qwen3-32B on
  both datasets.
- **B.** `id − idswap` includes 0 for all six models, and `idswap − noid` is above 0 for four. By
  §B, **the identity gain is not recall of the publication.**
- **Cost:** $20.18 (Kimi K3 $19.11). Study total: $757.95 of the $911 cap.
