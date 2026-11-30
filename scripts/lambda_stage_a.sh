#!/usr/bin/env bash
# Stage A of Paper 2 (docs/plan_final.md §3.5): one job queue per machine, run detached after
# lambda_setup.sh. Each phase is skipped if its output exists, so a rerun resumes.
#
#   H100:  PRICE_H=3.79 BUDGET_USD=60 nohup bash scripts/lambda_stage_a.sh h100 > runs/env/queue_h100.log 2>&1 &
#   A100:  PRICE_H=1.99 BUDGET_USD=18 GPU_MEM=0.45 VLLM_SLEEP=1 NO_SHARED=1 nohup bash scripts/lambda_stage_a.sh a100 > runs/env/queue_a100.log 2>&1 &
#   or any phases:  bash scripts/lambda_stage_a.sh train:rlvr:1 post:rlvr:1
#
# Phases
#   check                    GPU equivalence + timing of the shared-prompt pass (fallback: --no-shared)
#   prep                     untrained-model evaluations: pilot, confirmatory (T 0.7 and T 0), general, fresh
#   train:<cfg>:<seed>[:N]   GRPO (N = stop after N steps; a later train phase resumes)
#   gonogo:<cfg>:<seed>      pilot eval of the step-50 adapter + the go/no-go rule; a no-go stops the queue
#   post:<cfg>:<seed>        evaluations of the final adapter (+ milestone pilot evals if MILESTONES=1)
#   sft:<cfg>:<seed>         SFT baseline (targets generated with vLLM), then post
# Budget guard: before each phase, (hours since queue start) x PRICE_H must be below BUDGET_USD
# minus the phase's own estimate; otherwise the queue stops and writes runs/env/STOPPED_BUDGET.
# The local orchestrator copies runs/ back and terminates the instance when DONE or STOPPED_* appears.
set -euo pipefail
cd ~/clinical-coherence-rl && source .venv/bin/activate
M=${MODEL:-Qwen/Qwen3-4B}            # Amendment 10: the base model of this machine's arms
BASE=${BASE_NAME:-base4b}            # name of that model's untrained evaluations
mkdir -p runs/env runs/local_eval
START=runs/env/queue_start
[ -f "$START" ] || date +%s > "$START"
PRICE_H=${PRICE_H:-3.79}
BUDGET_USD=${BUDGET_USD:-1000}
mem_args=()
[ -n "${GPU_MEM:-}" ] && mem_args+=(--gpu-mem "$GPU_MEM")
[ -n "${VLLM_SLEEP:-}" ] && mem_args+=(--vllm-sleep)
shared_opts() {  # decided when each training run starts (the check may have run earlier in this queue)
  if [ -f runs/env/NO_SHARED ] || [ -n "${NO_SHARED:-}" ]; then echo "--no-shared"; return; fi   # A100: unshared
  [ -f runs/env/shared_check.json ] && python -c "import json; t=json.load(open('runs/env/shared_check.json')).get('shared_micro_batch_tokens'); print(f'--shared-tokens {t}' if t else '')"
  return 0
}

spent() { python -c "import time; print(round((time.time()-$(cat $START))/3600*$PRICE_H, 2))"; }
guard() {  # $1 = estimated $ of the next phase
  local s; s=$(spent)
  if python -c "import sys; sys.exit(0 if $s + $1 <= $BUDGET_USD else 1)"; then
    echo "[budget] spent \$$s of \$$BUDGET_USD; next phase ~\$$1"
  else
    echo "[budget] STOP: spent \$$s + next ~\$$1 > \$$BUDGET_USD" | tee runs/env/STOPPED_BUDGET; exit 0
  fi
}
ev() { [ -f "runs/local_eval/$2.parquet" ] || ccrl train eval --backend vllm --model "$M" --name "$2" "${@:3}" ${1:+--adapter "$1"}; }
gen() { [ -f "runs/local_eval/general_$2.parquet" ] || ccrl train general --model "$M" --name "$2" ${1:+--adapter "$1"} \
          ${GPU_MEM:+--gpu-mem "$GPU_MEM"}; }
fresh() { [ -f artifacts/frozen/fresh/items/sets.json ] && ev "$1" "$2_fresh" --set fresh || true; }
ext() { ev "$1" "$2_ext" --set panel_ext; }      # the 300 DDXPlus replication cases (Amendment 9)
HF_REPO=GOVINDFROM/coherence-reward-qwen3-4b-lora
fetch() {  # stage A adapters, weights only, from the public repo: no token on this shared machine
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("GOVINDFROM/coherence-reward-qwen3-4b-lora", local_dir="runs/hf_adapters",
                  allow_patterns=["*/final/adapter_config.json", "*/final/adapter_model.safetensors"])
PY
  ls runs/hf_adapters
}
adapter_of() { [ "$1" = base4b ] || [ "$1" = "$BASE" ] && echo "" || echo "runs/hf_adapters/$1/final"; }   # run name -> adapter dir
getmodel() { python -c "from huggingface_hub import snapshot_download as d; print(d('$M'))"; }   # public weights, no token
base() {  # the untrained model of this machine: every evaluation the trained arms get, plus the pilot set
  ev "" "${BASE}_pilot" --set pilot
  ev "" "$BASE"
  ev "" "${BASE}_t0" --temperature 0
  gen "" "$BASE"
  fresh "" "$BASE"
  ext "" "$BASE"
}
smoke() {  # Amendment 10: a family is trained only if its untrained answers can earn the reward
  python - "runs/local_eval/${BASE}_pilot.parquet" <<'PY' || { echo "SMOKE FAILED for $M" | tee runs/env/STOPPED_SMOKE; exit 0; }
import re, sys
import pandas as pd
d = pd.read_parquet(sys.argv[1])
def strict(t):
    m = re.search(r'"p"\s*:\s*\{(.*?)\}', t or "", re.S)
    v = [float(x) for x in re.findall(r'"[A-Za-z]{2}"\s*:\s*(-?[0-9.]+)', m.group(1))] if m else []
    return bool(v) and abs(sum(v) - 100) <= 2
parse, valid = float(d["parse_ok"].mean()), float(d["text"].map(strict).mean())
print(f"[smoke] parse {parse:.3f}  strict sum-to-100 {valid:.3f}  n {len(d)}")
sys.exit(0 if parse >= 0.5 and valid >= 0.05 else 1)
PY
}

check() {
  [ -f runs/env/shared_check.json ] && return 0
  # CHECK_MEM: share of GPU memory training can use (default 0.62 with vLLM awake; ~0.8 with VLLM_SLEEP=1)
  if ! python -m ccrl.train.check_shared --config config/train/ccr_acc_fid.yaml --out runs/env/shared_check.json \
       ${CHECK_MEM:+--mem-fraction "$CHECK_MEM"}; then
    echo "shared-prompt check FAILED: training falls back to the unshared pass" | tee runs/env/NO_SHARED
  fi
}

prep() {
  ev "" base4b_pilot --set pilot
  ev "" base4b
  ev "" base4b_t0 --temperature 0
  gen "" base4b
  fresh "" base4b
}

finished() {  # cfg seed [steps]: the log reached `steps` (default: the config's) or the safeguard stopped the run
  python - "$1" "$2" "${3:-}" <<'PY'
import json, sys
from pathlib import Path
from ccrl.train.grpo import load_config
cfg, seed, steps = sys.argv[1], sys.argv[2], sys.argv[3]
want = int(steps) if steps else int(load_config(f"config/train/{cfg}.yaml").get("steps", 300))
log = Path(f"runs/train/{cfg}_s{seed}/train_log.jsonl")
rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []
last = max((r["step"] for r in rows if "sec" in r), default=0)
stopped = any(r.get("event") == "early_stop_M_collapse" for r in rows)
sys.exit(0 if (last >= want or stopped) and Path(f"runs/train/{cfg}_s{seed}/final").is_dir() else 1)
PY
}

train() {  # cfg seed [steps]
  local cfg=$1 seed=$2 steps=${3:-}
  if finished "$cfg" "$seed" "$steps"; then echo "already finished: ${cfg}_s${seed} ${steps}"; return 0; fi
  echo "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" > "runs/env/hardware_${cfg}_s${seed}.txt"
  ccrl train run --config "config/train/${cfg}.yaml" --seed "$seed" --backend vllm ${steps:+--steps "$steps"} \
      "${mem_args[@]}" $(shared_opts)
}

gonogo() {  # cfg seed
  local cfg=$1 seed=$2 run="runs/train/$1_s$2"
  local ck="$run/checkpoints/step_0050"
  [ -d "$ck" ] || { echo "no step-50 checkpoint in $run" | tee runs/env/STOPPED_GONOGO; exit 0; }
  ev "$ck" "${cfg}_s${seed}_step0050_pilot" --set pilot
  if ! ccrl train gonogo --run "$run" --pilot "runs/local_eval/${cfg}_s${seed}_step0050_pilot.parquet" \
       --base runs/local_eval/base4b_pilot.parquet; then
    echo "NO-GO at step 50 of $run (see $run/gonogo.json)" | tee runs/env/STOPPED_GONOGO; exit 0
  fi
}

post() {  # cfg seed
  local cfg=$1 seed=$2 a="runs/train/$1_s$2/final"
  [ -d "$a" ] || { echo "no adapter $a"; return 0; }
  ev "$a" "${cfg}_s${seed}"
  ev "$a" "${cfg}_s${seed}_t0" --temperature 0
  gen "$a" "${cfg}_s${seed}"
  fresh "$a" "${cfg}_s${seed}"
  [ "${EXT:-0}" = 1 ] && ext "$a" "${cfg}_s${seed}"
  if [ "${MILESTONES:-0}" = 1 ]; then
    for ck in runs/train/${cfg}_s${seed}/checkpoints/step_*; do
      [ -d "$ck" ] && ev "$ck" "${cfg}_s${seed}_$(basename "$ck" | tr -d _)_pilot" --set pilot
    done
  fi
}

sft() {  # cfg seed
  local cfg=$1 seed=$2
  [ -d "runs/train/${cfg}_s${seed}/final" ] || ccrl train run --config "config/train/${cfg}.yaml" --seed "$seed" \
      --backend vllm "${mem_args[@]}"
  post "$cfg" "$seed"
}

# per-machine stage A queues (plan_final.md §3.5): phase@estimated $
# Amendment 7 (28 Nov 2026, docs/amendment_7.md), after the seed-0 results: the "h100" queue runs on
# an A100 40 GB (the H100 was lost), where a 300-step run costs about $4-5. The registered arms run
# first (all but CCR seed 1 had finished when the amendment was made), then the two new arms, seed 0
# of both before seed 1. The real-case pair (ccr_mcr, rlvr_mcr) moves to stage B, with whichever
# design passes.
H100_Q=(check@1 prep@2 train:ccr_acc_fid:0:50@4 gonogo:ccr_acc_fid:0@0.5 train:ccr_acc_fid:0@4 post:ccr_acc_fid:0@1.5
        train:brier_only:0@4 post:brier_only:0@1 train:mech_team_lenient:0@2 post:mech_team_lenient:0@1
        train:mech_registered_strict:0@2.5 post:mech_registered_strict:0@1 train:ccr_acc_fid:1@5 post:ccr_acc_fid:1@1.5
        train:ccr_gated:0@5 post:ccr_gated:0@1 train:ccr_b025:0@5 post:ccr_b025:0@1
        train:ccr_gated:1@5 post:ccr_gated:1@1 train:ccr_b025:1@5 post:ccr_b025:1@1)
A100_Q=(train:rlvr:0@6 post:rlvr:0@1 sft:bct:0@2 sft:sft_selfcons:0@2.5 train:rlvr:1@6 post:rlvr:1@1)
# Amendment 9 (29 Nov 2026, docs/amendment_9.md), one A100 40 GB, $20 in all: (1) every stage A model on the
# post-freeze real cases and the DDXPlus-trained ones on the 300 replication cases; (2) the beta sweep,
# seed 0 of beta 0.5 and 0.75, then seed 1 of beta 0.5 if the budget allows. evalfresh/evalext:<run>
A9_FRESH=(base4b rlvr_s0 rlvr_s1 ccr_acc_fid_s0 ccr_acc_fid_s1 ccr_gated_s0 ccr_gated_s1 ccr_b025_s0 ccr_b025_s1
          brier_only_s0 mech_team_lenient_s0 mech_registered_strict_s0 bct_s0 sft_selfcons_s0 rlvr_mcr_s0 ccr_mcr_s0)
A9_EXT=(base4b rlvr_s0 rlvr_s1 ccr_acc_fid_s0 ccr_acc_fid_s1 ccr_gated_s0 ccr_gated_s1 ccr_b025_s0 ccr_b025_s1
        brier_only_s0)
A9_Q=(fetch@0.3 $(for r in "${A9_FRESH[@]}"; do echo "evalfresh:$r@0.1"; done)
      $(for r in "${A9_EXT[@]}"; do echo "evalext:$r@0.15"; done)
      train:ccr_b050:0@5 post:ccr_b050:0@1 train:ccr_b075:0@5 post:ccr_b075:0@1
      train:ccr_b050:1@5 post:ccr_b050:1@1)
# Amendment 10 (30 Nov 2026, docs/amendment_10.md): stage B, four machines, every arm with EXT=1
B1_Q=(train:rlvr:2@5 post:rlvr:2@1 train:ccr_acc_fid:2@5 post:ccr_acc_fid:2@1 train:ccr_gated:2@5 post:ccr_gated:2@1
      train:ccr_b075:1@5 post:ccr_b075:1@1)
B2_Q=(train:labelfree_ddx:0@5 post:labelfree_ddx:0@1 train:labelfree_ddx:1@5 post:labelfree_ddx:1@1
      train:labelfree_mcr:0@5 post:labelfree_mcr:0@1)
B3_Q=(getmodel@0.3 base@1 smoke@0 train:llama32_3b_rlvr:0@5 post:llama32_3b_rlvr:0@1
      train:llama32_3b_ccr_acc_fid:0@5 post:llama32_3b_ccr_acc_fid:0@1 train:llama32_3b_ccr_gated:0@5
      post:llama32_3b_ccr_gated:0@1 train:llama32_3b_rlvr:1@5 post:llama32_3b_rlvr:1@1
      train:llama32_3b_ccr_acc_fid:1@5 post:llama32_3b_ccr_acc_fid:1@1)
B4_Q=(getmodel@0.3 base@1.5 train:qwen3_8b_rlvr:0@8 post:qwen3_8b_rlvr:0@1.5 train:qwen3_8b_ccr_acc_fid:0@8
      post:qwen3_8b_ccr_acc_fid:0@1.5 train:qwen3_8b_ccr_gated:0@8 post:qwen3_8b_ccr_gated:0@1.5
      train:qwen3_8b_rlvr:1@8 post:qwen3_8b_rlvr:1@1.5 train:qwen3_8b_ccr_acc_fid:1@8 post:qwen3_8b_ccr_acc_fid:1@1.5)

phases=("$@")
case "${phases[0]:-}" in
  h100) phases=("${H100_Q[@]}") ;;
  a100) phases=("${A100_Q[@]}") ;;
  a9) phases=("${A9_Q[@]}"); export EXT=1 ;;
  b1) phases=("${B1_Q[@]}"); export EXT=1 ;;
  b2) phases=("${B2_Q[@]}"); export EXT=1 ;;
  b3) phases=("${B3_Q[@]}"); export EXT=1 ;;
  b4) phases=("${B4_Q[@]}"); export EXT=1 ;;
esac
for entry in "${phases[@]}"; do
  ph=${entry%@*}
  est=0
  [[ "$entry" == *@* ]] && est=${entry##*@}
  IFS=: read -r name a1 a2 a3 <<< "$ph"
  echo "=== $ph  $(date -Is)"
  guard "$est"
  case "$name" in
    check) check ;;
    prep) prep ;;
    train) train "$a1" "$a2" "${a3:-}" ;;
    gonogo) gonogo "$a1" "$a2" ;;
    post) if [ "$a1" = ccr_acc_fid ]; then MILESTONES=1 post "$a1" "$a2"; else post "$a1" "$a2"; fi ;;
    sft) sft "$a1" "$a2" ;;
    fetch) fetch ;;
    getmodel) getmodel ;;
    base) base ;;
    smoke) smoke ;;
    evalfresh) ev "$(adapter_of "$a1")" "${a1}_fresh" --set fresh ;;      # a failure stops the queue
    evalext) ext "$(adapter_of "$a1")" "$a1" ;;
    evalnoclin) ev "$(adapter_of "$a1")" "${a1}_noclin" --set noclin ;;    # Amendment 9 §E
    *) echo "unknown phase $ph"; exit 2 ;;
  esac
done
echo "spent ~\$$(spent) on this machine" | tee runs/env/DONE
