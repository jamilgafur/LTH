#!/usr/bin/env bash
# submit_surrogate_matrix.sh -- the surrogate-arm experiment matrix (plan §4).
# Idempotent: sweep.sbatch passes --skip-existing, so resubmitting after a
# preemption reuses finished phases and only redoes what was lost.
#
# Usage: bash submit_surrogate_matrix.sh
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

# --- tinyllama matrix (s42 sr0.25 at default dose runs as the phase-1 sanity) ---
for SEED in 43 44; do
  submit "tl_surr_sr0.25_s${SEED}" \
    "SWEEP_MODEL=tinyllama-1.1b,$RECIPE,SWEEP_SURROGATE_RATIO=0.25,SWEEP_SEED=$SEED"
done
for SEED in 42 43 44; do
  submit "tl_surr_sr0.5_s${SEED}" \
    "SWEEP_MODEL=tinyllama-1.1b,$RECIPE,SWEEP_SURROGATE_RATIO=0.5,SWEEP_SEED=$SEED"
done
# matched-dose low points (b0.15 is the knob that paired drop at 12%)
for SR in 0.25 0.5; do
  submit "tl_surr_sr${SR}_b0.15_s42" \
    "SWEEP_MODEL=tinyllama-1.1b,$RECIPE,SWEEP_SURROGATE_RATIO=$SR,SWEEP_BUDGET_FRAC=0.15,SWEEP_SEED=42"
done

# --- qwen2.5-3b: 3 seeds at sr0.25 + one sr0.5, paired post-hoc vs 7.5/15/17.5/22.5% rows ---
for SEED in 42 43 44; do
  submit "q3b_surr_sr0.25_s${SEED}" \
    "SWEEP_MODEL=qwen2.5-3b,$RECIPE,SWEEP_SURROGATE_RATIO=0.25,SWEEP_SEED=$SEED"
done
submit "q3b_surr_sr0.5_s42" \
  "SWEEP_MODEL=qwen2.5-3b,$RECIPE,SWEEP_SURROGATE_RATIO=0.5,SWEEP_SEED=42"

# --- 7B pilot trio: surrogate vs merge vs drop, BitFit recovery, halved eval ---
P7="SWEEP_MODEL=qwen2.5-7b,$RECIPE,SWEEP_EVAL_WINDOWS=128,SWEEP_SEED=42"
submit "q7b_surr_sr0.25" "$P7,SWEEP_SURROGATE_RATIO=0.25"
submit "q7b_merge" "$P7"
submit "q7b_drop" "$P7,SWEEP_COLLAPSE_MODE=drop"

# report regenerates comparison_table.md once the batch lands
DEP="--dependency=afterany:$(IFS=:; echo "${JIDS[*]}")"
sbatch --job-name=report $DEP --export=ALL,SWEEP_JOB=report sweep.sbatch
