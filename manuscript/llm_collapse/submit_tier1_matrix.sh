#!/usr/bin/env bash
# submit_tier1_matrix.sh -- Tier-1 strengthening of the study:
#   1. qwen2.5-13b triangle (surrogate/merge/drop) -- the scaling endpoint;
#   2. ShortGPT dose-response at 1B (bi0.10/0.20/0.25; bi0.15 already runs in
#      submit_baseline_matrix.sh) so the baseline is a curve, not one point;
#   3. seeds 45/46 for the six headline matched-dose arms (1B/3B triangle),
#      taking them to 5 seeds for honest error bars.
# All runs: full-size benchmarks + mmlu. 3h time override (13B load + 6-task
# eval exceeds sweep.sbatch's default 1h). Usage: bash submit_tier1_matrix.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

submit() {  # submit <job-name> <export-env>
  OUT=$(sbatch --time=3:00:00 --job-name="$1" --export="ALL,$2" sweep.sbatch)
  echo "$OUT"
  JIDS+=("${OUT##* }")
}

JIDS=()
RECIPE="SWEEP_SPAN_POLICY=variance,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1"
BENCH="SWEEP_BENCH_LIMIT=none,SWEEP_BENCH_TASKS=hellaswag arc_easy arc_challenge piqa winogrande mmlu"
SHORT="SWEEP_SPAN_POLICY=shortgpt,SWEEP_COLLAPSE_MODE=drop,SWEEP_FIT_STEPS=0,SWEEP_TAIL_FRAC=0,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1"

# --- 1. qwen2.5-13b triangle at the default operating point (like the 7B trio) ---
P13="SWEEP_MODEL=qwen2.5-13b,$RECIPE,SWEEP_EVAL_WINDOWS=64,$BENCH"
submit "q13b_surr_sr0.25" "$P13,SWEEP_SURROGATE_RATIO=0.25"
submit "q13b_merge" "$P13"
submit "q13b_drop" "$P13,SWEEP_COLLAPSE_MODE=drop"

# --- 2. ShortGPT dose-response at 1B (0.15 runs elsewhere; curve completes) ---
for B in 0.10 0.20 0.25; do
  submit "tl_shortgpt_bi${B}" \
    "SWEEP_MODEL=tinyllama-1.1b,$SHORT,SWEEP_BUDGET_FRAC=$B,$BENCH"
done

# --- 3. seeds 45/46 for the six headline matched-dose arms (-> 5 seeds) ---
for SEED in 45 46; do
  # 1B: surrogate@10% / drop@12% / merge@12% (matched dose b0.15 arms)
  submit "tl_surr_sr0.25_b0.15_s${SEED}" \
    "SWEEP_MODEL=tinyllama-1.1b,$RECIPE,SWEEP_SURROGATE_RATIO=0.25,SWEEP_BUDGET_FRAC=0.15,SWEEP_SEED=$SEED,$BENCH"
  submit "tl_drop_b0.15_s${SEED}" \
    "SWEEP_MODEL=tinyllama-1.1b,$RECIPE,SWEEP_COLLAPSE_MODE=drop,SWEEP_FIT_STEPS=0,SWEEP_TAIL_FRAC=0,SWEEP_BUDGET_FRAC=0.15,SWEEP_SEED=$SEED,$BENCH"
  submit "tl_merge_s${SEED}" \
    "SWEEP_MODEL=tinyllama-1.1b,$RECIPE,SWEEP_SEED=$SEED,$BENCH"
  # 3B: surrogate@20% (default) / drop@22.5% (default) / merge@17.5% (tol0.4)
  submit "q3b_surr_sr0.25_s${SEED}" \
    "SWEEP_MODEL=qwen2.5-3b,$RECIPE,SWEEP_SURROGATE_RATIO=0.25,SWEEP_SEED=$SEED,$BENCH"
  submit "q3b_drop_s${SEED}" \
    "SWEEP_MODEL=qwen2.5-3b,$RECIPE,SWEEP_COLLAPSE_MODE=drop,SWEEP_FIT_STEPS=0,SWEEP_TAIL_FRAC=0,SWEEP_SEED=$SEED,$BENCH"
  submit "q3b_merge_tol0.4_s${SEED}" \
    "SWEEP_MODEL=qwen2.5-3b,$RECIPE,SWEEP_VARIANCE_TOL=0.4,SWEEP_BUDGET_FRAC=0.35,SWEEP_SEED=$SEED,$BENCH"
done

# report last: after this batch AND the in-flight baseline matrix (7670021)
DEP="--dependency=afterany:$(IFS=:; echo "${JIDS[*]}"):7670021"
sbatch --job-name=report $DEP --export=ALL,SWEEP_JOB=report sweep.sbatch
