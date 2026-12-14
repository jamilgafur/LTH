#!/usr/bin/env bash
# submit_capability_matrix.sh -- why does capability collapse at scale?
#
# Evidence so far (runs/*/report.json): at 3B the MMLU cliff is dose-shaped --
# the 7.5% cell loses 4 pts zero-shot while 17.5-22.5% cells all sit at -40 to
# -42 MMLU -- but MMLU was never measured below 17.5%, and no 3B/7B
# recovery-only control exists to net out recovery damage (the 1.1B control
# shows the 500-step recovery pass is harmless there: d_ppl -0.03, dZS +0.1).
#
#   1. dose sweep with MMLU measured: surrogate at b0.10/0.15/0.20 (3B) and
#      b0.10/0.15 (7B), 2 seeds -- maps where capability falls off the cliff.
#   2. recovery-only controls (span-policy none + the full 500-step recovery),
#      3B and 7B, 2 seeds -- separates collapse damage from recovery damage.
#
# Held for these results: recovery-objective fixes (KL weight, LR, steps).
# Deliberately NOT constrained to h200 so these cannot starve the queued 14B
# jobs of submit_followup_matrix.sh.
# Usage: bash submit_capability_matrix.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

wait_slot() {
  # cluster policy: max 45 jobs in queue at a time; stay under it so our
  # resubmission waves can never starve other users' submissions
  while [ "$(squeue -u "$USER" -h | wc -l)" -ge 40 ]; do sleep 60; done
}

submit() {  # submit <job-name> <export-env>
  wait_slot
  OUT=$(sbatch --time=3:00:00 --constraint="a100-80gb|h100" --job-name="$1" --export="ALL,$2" sweep.sbatch)
  echo "$OUT"
  JIDS+=("${OUT##* }")
}

JIDS=()
RECIPE="SWEEP_SPAN_POLICY=variance,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1"
BENCH="SWEEP_BENCH_LIMIT=none,SWEEP_BENCH_TASKS=hellaswag arc_easy arc_challenge piqa winogrande mmlu"
CTRL="SWEEP_SPAN_POLICY=none,SWEEP_FIT_STEPS=0,SWEEP_TAIL_FRAC=0,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1"

# --- 1. dose sweep, MMLU measured (budget != 0.25 self-names g...-b{budget}-w3) ---
for SEED in 42 43; do
  for B in 0.10 0.15 0.20; do
    submit "q3b_surr_b${B}_s${SEED}" \
      "SWEEP_MODEL=qwen2.5-3b,$RECIPE,SWEEP_SURROGATE_RATIO=0.25,SWEEP_BUDGET_FRAC=$B,SWEEP_SEED=$SEED,$BENCH"
  done
  for B in 0.10 0.15; do
    submit "q7b_surr_b${B}_s${SEED}" \
      "SWEEP_MODEL=qwen2.5-7b,$RECIPE,SWEEP_SURROGATE_RATIO=0.25,SWEEP_BUDGET_FRAC=$B,SWEEP_EVAL_WINDOWS=128,SWEEP_SEED=$SEED,$BENCH"
  done
done

# --- 2. recovery-only controls (0% dose, full recovery pass) ---
for SEED in 42 43; do
  submit "q3b_ctrl_s${SEED}" "SWEEP_MODEL=qwen2.5-3b,$CTRL,SWEEP_SEED=$SEED,$BENCH"
  submit "q7b_ctrl_s${SEED}" "SWEEP_MODEL=qwen2.5-7b,$CTRL,SWEEP_EVAL_WINDOWS=128,SWEEP_SEED=$SEED,$BENCH"
done

DEP="--dependency=afterany:$(IFS=:; echo "${JIDS[*]}")"
wait_slot
sbatch --job-name=report $DEP --export=ALL,SWEEP_JOB=report sweep.sbatch
