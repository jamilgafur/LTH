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
# SWEEP_JOB=collapse (default) | score_damage | report.
# Space-separated values (SWEEP_BENCH_TASKS, SWEEP_FINETUNE_TRAINABLE) become
# comma lists at use -- sbatch --export splits on commas.
# Set SWEEP_BENCH_TASKS to "" to skip the benchmarks; only an UNSET variable
# gets the default.

BENCH_TASKS="${SWEEP_BENCH_TASKS-hellaswag arc_easy arc_challenge piqa winogrande}"

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# persistent HF cache on shared home: the cluster default (/dev/shm/...) is
# node-local RAM and re-downloads every job
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"

PY=${PYTHON:-../../.env/bin/python}

if [ "${SWEEP_JOB:-collapse}" = "score_damage" ]; then
  # validation job: do the heuristic scores predict per-span collapse damage?
  echo "[sweep] $PY -u score_damage.py --model ${SWEEP_MODEL} --width ${SWEEP_WIDTH:-2}"
  $PY -u score_damage.py --model "${SWEEP_MODEL}" --width "${SWEEP_WIDTH:-2}" \
      --corpus "${SWEEP_CORPUS:-wikitext2}" \
      --eval-windows "${SWEEP_EVAL_WINDOWS:-256}" --device cuda \
      --out "paper_assets/score_damage/${SWEEP_MODEL}"
  exit 0
fi

if [ "${SWEEP_JOB:-collapse}" = "report" ]; then
  # report job: comparison table + figures from every completed run
  # (run_sweep.sh submits this with a --dependency on the sweep jobs)
  echo "[sweep] report: tables + figures -> paper_assets/"
  $PY -u compare_table.py --out comparison_table.md
  $PY -u make_figures.py
  $PY -u plot_results.py
  echo "[sweep] report done"
  exit 0
fi

ARGS=(
  --model "${SWEEP_MODEL}"
  --span-policy "${SWEEP_SPAN_POLICY:-variance}"
  --collapse-mode "${SWEEP_COLLAPSE_MODE:-merge}"
  --variance-tol "${SWEEP_VARIANCE_TOL:-0.25}"
  --budget-frac "${SWEEP_BUDGET_FRAC:-0.25}"
  --pretrain-steps "${SWEEP_PRETRAIN_STEPS:-0}"
  --fit-steps "${SWEEP_FIT_STEPS:-300}"
  --fit-lr "${SWEEP_FIT_LR:-1e-3}"
  --span-loss "${SWEEP_SPAN_LOSS:-rel}"
  --surrogate-ratio "${SWEEP_SURROGATE_RATIO:-0}"
  --surrogate-init "${SWEEP_SURROGATE_INIT:-random}"
  --tail-frac "${SWEEP_TAIL_FRAC:-0.15}"
  --finetune-steps "${SWEEP_FINETUNE_STEPS:-500}"
  --finetune-lr "${SWEEP_FINETUNE_LR:-2e-5}"
  --eval-source "${SWEEP_EVAL_SOURCE:-wikitext2}"
  --corpus "${SWEEP_CORPUS:-wikitext2}"
  --distill-lambda "${SWEEP_DISTILL_LAMBDA:-1.0}"
  --kd-on-policy "${SWEEP_KD_ON_POLICY:-0}"
  --on-policy-len "${SWEEP_ON_POLICY_LEN:-256}"
  --on-policy-kl "${SWEEP_ON_POLICY_KL:-sum}"
  --eval-windows "${SWEEP_EVAL_WINDOWS:-256}"
  --bench-tasks "${BENCH_TASKS// /,}"
  --bench-limit "${SWEEP_BENCH_LIMIT:-100}"
  --max-new-tokens "${SWEEP_MAX_NEW_TOKENS:-32}"
  --sample-prompts "${SWEEP_SAMPLE_PROMPTS:-2}"
  --sample-prompt-mode "${SWEEP_SAMPLE_PROMPT_MODE:-truncated}"
  --seed "${SWEEP_SEED:-42}"
  --skip-existing
)
if [ -n "${SWEEP_REPLACEMENT:-}" ]; then
  ARGS+=(--replacement "$SWEEP_REPLACEMENT")
else
  ARGS+=(--merge "${SWEEP_MERGE:-mean}")
fi
if [ -n "${SWEEP_FINETUNE_TRAINABLE:-}" ]; then
  # BitFit: space-separated in --export, comma list for run_experiment
  ARGS+=(--finetune-trainable "${SWEEP_FINETUNE_TRAINABLE// /,}")
fi
if [ "${SWEEP_WANDB:-1}" = "1" ]; then
  ARGS+=(--wandb --wandb-project "${WANDB_PROJECT:-lth-llm-collapse}")
fi

echo "[sweep] $PY -u run_experiment.py ${ARGS[*]}"
$PY -u run_experiment.py "${ARGS[@]}"
