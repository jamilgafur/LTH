#!/usr/bin/env bash
# submit_baseline_matrix.sh -- the paper-final experiment matrix:
#   1. ShortGPT baseline (block-influence selection + drop, same recovery) at
#      the triangle's dose points, 1B/3B/7B;
#   2. 7B multi-seed (s43/s44) for the surrogate/merge/drop trio;
#   3. full-size benchmarks incl. mmlu for everything, and a re-bench of the
#      matched-dose triangle rows (rebench_list.txt).
# Idempotent: sweep.sbatch passes --skip-existing, and rerun_bench.py is safe
# to re-run. Usage: bash submit_baseline_matrix.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

submit() {  # submit <job-name> <export-env>
  OUT=$(sbatch --job-name="$1" --export="ALL,$2" sweep.sbatch)
  echo "$OUT"
  JIDS+=("${OUT##* }")
}

JIDS=()
RECIPE="SWEEP_SPAN_POLICY=variance,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1"
# --bench-limit none = full task sizes; mmlu joins the 5 common-sense tasks
BENCH="SWEEP_BENCH_LIMIT=none,SWEEP_BENCH_TASKS=hellaswag arc_easy arc_challenge piqa winogrande mmlu"
# ShortGPT = their exact layer choice (k lowest-BI layers) removed outright,
# with OUR recovery recipe so the row is not a strawman; fit is drop-inert
SHORT="SWEEP_SPAN_POLICY=shortgpt,SWEEP_COLLAPSE_MODE=drop,SWEEP_FIT_STEPS=0,SWEEP_TAIL_FRAC=0,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1"

# --- ShortGPT baseline at the triangle's matched-dose points (k = budget) ---
submit "tl_shortgpt_bi0.15" "SWEEP_MODEL=tinyllama-1.1b,$SHORT,SWEEP_BUDGET_FRAC=0.15,$BENCH"
submit "q3b_shortgpt_bi0.2" "SWEEP_MODEL=qwen2.5-3b,$SHORT,SWEEP_BUDGET_FRAC=0.2,$BENCH"
submit "q7b_shortgpt_bi0.15" "SWEEP_MODEL=qwen2.5-7b,$SHORT,SWEEP_BUDGET_FRAC=0.15,SWEEP_EVAL_WINDOWS=128,$BENCH"

# --- 7B multi-seed for the triangle trio (s42 rows exist; this adds s43/s44) ---
P7="SWEEP_MODEL=qwen2.5-7b,$RECIPE,SWEEP_EVAL_WINDOWS=128,$BENCH"
for SEED in 43 44; do
  submit "q7b_surr_sr0.25_s${SEED}" "$P7,SWEEP_SURROGATE_RATIO=0.25,SWEEP_SEED=$SEED"
  submit "q7b_merge_s${SEED}" "$P7,SWEEP_SEED=$SEED"
  submit "q7b_drop_s${SEED}" "$P7,SWEEP_COLLAPSE_MODE=drop,SWEEP_SEED=$SEED"
done

# --- re-bench the matched-dose triangle rows (adds mmlu + full benchmarks) ---
OUT=$(sbatch --array=0-2 --export=ALL rebench.sbatch)
echo "$OUT"
JIDS+=("${OUT##* }")

# report regenerates comparison_table.md once everything lands
DEP="--dependency=afterany:$(IFS=:; echo "${JIDS[*]}")"
sbatch --job-name=report $DEP --export=ALL,SWEEP_JOB=report sweep.sbatch
