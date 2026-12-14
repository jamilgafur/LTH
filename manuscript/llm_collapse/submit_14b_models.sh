#!/bin/bash
# submit_14b_models.sh -- operator triangle (surrogate / drop / merge) on the
# non-Qwen 14B-class models: mistral-nemo-12b and pythia-12b, 2 seeds each.
# Doses mirror the Qwen 14B study (surr b0.20 ~18%, merge b0.30 ~15%, drop
# b0.20) so the three models are comparable at matched budget.
#
# Each model's cells depend on a one-shot preflight job (check_shrink.py):
# the model must load and its FFN sandwich must actually shrink -- a fused
# gate_up_proj would silently skip _shrink_ffn and change the operator.
#
# Idempotent: sweep.sbatch passes --skip-existing; resubmit after a
# preemption and finished phases are reused.
# Usage: bash submit_14b_models.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

H200="--constraint=h200"

wait_slot() {
  # cluster policy: max 45 jobs in queue at a time; stay under it so our
  # resubmission waves can never starve other users' submissions
  while [ "$(squeue -u "$USER" -h | wc -l)" -ge 40 ]; do sleep 60; done
}

submit() {  # submit <job-name> <export-env> [extra sbatch flags]
  wait_slot
  EXTRA="${3:-}"
  OUT=$(sbatch --time=3:00:00 $EXTRA --job-name="$1" --export="ALL,$2" sweep.sbatch)
  echo "$OUT"
  JIDS+=("${OUT##* }")
}

JIDS=()
RECIPE="SWEEP_SPAN_POLICY=variance,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1"
BENCH="SWEEP_BENCH_LIMIT=none,SWEEP_BENCH_TASKS=hellaswag arc_easy arc_challenge piqa winogrande mmlu"

# --- 0. preflights: load + shrink engage (each gates its model's cells) ---
declare -A VJID
for M in mistral-nemo-12b pythia-12b; do
  wait_slot
  OUT=$(sbatch --partition=gpupreempt --qos=gpupreempt --ntasks=1 \
    --gpus-per-task=1 --cpus-per-task=8 --mem=64G \
    --time=0:30:00 --constraint="a100-80gb|h100|h200" \
    --job-name="chk_$M" --output="logs/chk_${M}_%j.out" \
    --error="logs/chk_${M}_%j.err" \
    --wrap="cd $PWD && ../../.env/bin/python check_shrink.py $M")
  echo "$OUT"
  VJID[$M]="${OUT##* }"
done

# --- 1. operator triangle x 2 seeds per model ---
for MODEL in mistral-nemo-12b pythia-12b; do
  SHORT=${MODEL%%-*}   # mistral | pythia: job-name prefix
  DEP="--dependency=afterok:${VJID[$MODEL]}"
  P="SWEEP_MODEL=$MODEL,$RECIPE,SWEEP_EVAL_WINDOWS=64,$BENCH"
  for SEED in 42 43; do
    submit "${SHORT}_surr_b0.2_s${SEED}" \
      "$P,SWEEP_SURROGATE_RATIO=0.25,SWEEP_BUDGET_FRAC=0.2,SWEEP_SEED=$SEED" "$H200 $DEP"
    submit "${SHORT}_merge_b0.3_s${SEED}" \
      "$P,SWEEP_BUDGET_FRAC=0.3,SWEEP_SEED=$SEED" "$H200 $DEP"
    submit "${SHORT}_drop_b0.2_s${SEED}" \
      "$P,SWEEP_COLLAPSE_MODE=drop,SWEEP_BUDGET_FRAC=0.2,SWEEP_SEED=$SEED" "$H200 $DEP"
  done
done

echo "submitted: ${JIDS[*]}"
