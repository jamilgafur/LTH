#!/bin/bash
#SBATCH --job-name=llm_collapse
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpupreempt
#SBATCH --qos=gpupreempt
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1:00:00

# One job = one (model x merge/replacement x finetune) sweep point.
# Submitted by run_sweep.sh with SWEEP_* environment variables.
# SWEEP_BENCH_TASKS is space-separated (sbatch --export splits on commas).
# Set to "" to skip the benchmarks; only an UNSET variable gets the default.

BENCH_TASKS="${SWEEP_BENCH_TASKS-hellaswag arc_easy arc_challenge piqa winogrande}"

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# persistent HF cache on shared home: the cluster default (/dev/shm/...) is
# node-local RAM and re-downloads every job
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"

PY=${PYTHON:-../../.env/bin/python}

ARGS=(
  --model "${SWEEP_MODEL}"
  --span-policy "${SWEEP_SPAN_POLICY:-variance}"
  --collapse-mode "${SWEEP_COLLAPSE_MODE:-merge}"
  --pretrain-steps "${SWEEP_PRETRAIN_STEPS:-0}"
  --finetune-steps "${SWEEP_FINETUNE_STEPS:-500}"
  --finetune-lr "${SWEEP_FINETUNE_LR:-1e-4}"
  --eval-source "${SWEEP_EVAL_SOURCE:-wikitext2}"
  --eval-windows "${SWEEP_EVAL_WINDOWS:-256}"
  --bench-tasks "${BENCH_TASKS// /,}"
  --seed "${SWEEP_SEED:-42}"
  --skip-existing
)
if [ -n "${SWEEP_REPLACEMENT:-}" ]; then
  ARGS+=(--replacement "$SWEEP_REPLACEMENT")
else
  ARGS+=(--merge "${SWEEP_MERGE:-mean}")
fi
if [ "${SWEEP_WANDB:-1}" = "1" ]; then
  ARGS+=(--wandb --wandb-project "${WANDB_PROJECT:-lth-llm-collapse}")
fi

echo "[sweep] $PY -u run_experiment.py ${ARGS[*]}"
$PY -u run_experiment.py "${ARGS[@]}"
