#!/bin/bash
#SBATCH --job-name=llm_ablation
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# One job = one (model x ablation kind) sweep point, with post-ablation
# recovery training. Submitted by run_sweep.sh with SWEEP_* environment vars.
# SWEEP_BENCH_TASKS is space-separated (sbatch --export splits on commas).

BENCH_TASKS="${SWEEP_BENCH_TASKS:-hellaswag arc_easy arc_challenge piqa winogrande}"

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

PY=${PYTHON:-../../.env/bin/python}

ARGS=(
  --model "${SWEEP_MODEL}"
  --query-set "${SWEEP_QUERY_SET:-domains}"
  --ablation "${SWEEP_ABLATION:-experts}"
  --keep-fraction "${SWEEP_KEEP_FRACTION:-0.5}"
  --rank-by max_corr --protect-domains all
  --finetune-steps "${SWEEP_FINETUNE_STEPS:-500}"
  --finetune-lr "${SWEEP_FINETUNE_LR:-1e-4}"
  --eval-source "${SWEEP_EVAL_SOURCE:-wikitext2}"
  --eval-windows "${SWEEP_EVAL_WINDOWS:-256}"
  --bench-tasks "${BENCH_TASKS// /,}"
  --seed "${SWEEP_SEED:-42}"
  --skip-existing
)
if [ -n "${SWEEP_FINETUNE_TRAINABLE:-}" ]; then
  ARGS+=(--finetune-trainable "$SWEEP_FINETUNE_TRAINABLE")
fi
if [ -n "${SWEEP_COLLAPSE_LAYERS:-}" ]; then
  ARGS+=(--collapse-layers "$SWEEP_COLLAPSE_LAYERS")
fi
if [ "${SWEEP_WANDB:-1}" = "1" ]; then
  ARGS+=(--wandb --wandb-project "${WANDB_PROJECT:-lth-llm-ablation}")
fi

echo "[sweep] $PY -u run_experiment.py ${ARGS[*]}"
$PY -u run_experiment.py "${ARGS[@]}"
