#!/usr/bin/env bash
# Submit parallel 36-CPU SLURM end-to-end benchmarks for a Neural Belief checkpoint.
# Usage: bash research/bench_belief_slurm.sh <tag> <belief_npz_path> [sampler=dp]
set -euo pipefail

TAG="${1:?Usage: $0 <tag> <belief_npz_path> [sampler]}"
BELIEF_NPZ="${2:?Usage: $0 <tag> <belief_npz_path> [sampler]}"
SAMPLER="${3:-dp}"

WT="/scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/wt-belief"
OUT="/scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/benchmarks"
LOG="/scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/logs"
PY="$WT/.venv/bin/python"

submit_eval() {
  local jname="$1"
  local label="$2"
  local suite="$3"
  local mode="$4"
  local opp="$5"
  local budget="$6"
  local json_out="$7"
  sbatch --job-name="$jname" --account=qmei0 --partition=standard \
    --cpus-per-task=36 --mem=48G --time=00:45:00 \
    --output="$LOG/%x_%j.out" --error="$LOG/%x_%j.err" \
    --wrap="cd $WT && export PYTHONPATH=$WT DOUDIZHU_BELIEF_PATH=$BELIEF_NPZ DOUDIZHU_BELIEF_SAMPLER=$SAMPLER && \
$PY research/eval_suite.py eval \
  --label $label --suite $suite --mode $mode --cand current --opp $opp \
  --budget $budget --procs 36 --seed 42 --json-out $json_out"
}

submit_eval "b-${TAG}-d100" "${TAG}_dev100_vs_resnet" "research/deals_dev100.json" "full" "resnet" "1.0" "$OUT/${TAG}_dev100_vs_resnet.json"
submit_eval "b-${TAG}-h2h"  "${TAG}_dev100_vs_v0"     "research/deals_dev100.json" "full" "v0"     "1.0" "$OUT/${TAG}_dev100_vs_v0.json"
submit_eval "b-${TAG}-eg"   "${TAG}_eg100_vs_resnet"  "research/endgame_dev100.json" "endgame" "resnet" "0.5" "$OUT/${TAG}_eg100_vs_resnet.json"
