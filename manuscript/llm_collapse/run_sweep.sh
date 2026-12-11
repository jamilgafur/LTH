#!/usr/bin/env bash
# run_sweep.sh -- submit the LLM collapse paper sweep to Slurm.
#
# The paper's full experiment matrix, one job per data point. Per model:
#   ours (similarity spans, weight merge) x 3 seeds
#   control (no collapse, identical recovery training) x 3 seeds
#   replacement / drop / relevance / random / tiling arms (1 seed each)
#   the score-vs-damage validation job
# plus BitFit (norm+bias) ours/control pairs on the largest model, and a
# report job (comparison table + figures) dependent on all of the above.
#
# These scripts only SUBMIT -- everything runs on the cluster (sweep.sbatch)
# and there is no local runner on purpose.
#
# Usage:
#   bash run_sweep.sh                    # submit the whole sweep + report job
#   SWEEP_WANDB=0 bash run_sweep.sh      # no wandb logging
#   MODELS="opt-350m" bash run_sweep.sh  # just one model
#   SCHECK=1 bash run_sweep.sh           # dry run: print sbatch commands only

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

# Real LLMs from the registry (llama-2-7b is gated on HF: add it once you have access).
MODELS=${MODELS:-"opt-350m pythia-410m tinyllama-1.1b"}

# Recovery training after the collapse: this is the "real post replace training".
STEPS=${SWEEP_FINETUNE_STEPS:-500}
SEEDS=${SEEDS:-"42 43 44"}
WANDB=${SWEEP_WANDB:-1}
BITFIT_MODEL=${BITFIT_MODEL:-tinyllama-1.1b}

JIDS=()
submit() {  # submit <job-name> <export-env>
  if [ "${SCHECK:-0}" = "1" ]; then
    echo "sbatch --job-name=$1 --export=ALL,$2 sweep.sbatch"
  else
    OUT=$(sbatch --job-name="$1" --export=ALL,"$2" sweep.sbatch)
    echo "$OUT"
    JIDS+=("${OUT##* }")
  fi
}

for MODEL in $MODELS; do
  BASE="SWEEP_MODEL=$MODEL,SWEEP_FINETUNE_STEPS=$STEPS,SWEEP_WANDB=$WANDB"

  # ours: every similarity-selected span collapsed before one recovery phase
  for SEED in $SEEDS; do
    submit "${MODEL}_ours_ft${STEPS}_s${SEED}" \
      "$BASE,SWEEP_SPAN_POLICY=variance,SWEEP_MERGE=mean,SWEEP_SEED=$SEED"
  done

  # control: collapse nothing, identical recovery training ("just training")
  for SEED in $SEEDS; do
    submit "${MODEL}_control_ft${STEPS}_s${SEED}" \
      "$BASE,SWEEP_SPAN_POLICY=none,SWEEP_SEED=$SEED"
  done

  # one run per baseline/alternative arm at the default seed
  submit "${MODEL}_replacement_ft${STEPS}" \
    "$BASE,SWEEP_SPAN_POLICY=variance,SWEEP_REPLACEMENT=replacements.CheapLayer,SWEEP_SEED=42"
  submit "${MODEL}_surrogate_ft${STEPS}" \
    "$BASE,SWEEP_SPAN_POLICY=variance,SWEEP_SURROGATE_RATIO=0.25,SWEEP_SEED=42"
  submit "${MODEL}_drop_ft${STEPS}" \
    "$BASE,SWEEP_SPAN_POLICY=variance,SWEEP_COLLAPSE_MODE=drop,SWEEP_SEED=42"
  submit "${MODEL}_relevance_ft${STEPS}" \
    "$BASE,SWEEP_SPAN_POLICY=relevance,SWEEP_MERGE=mean,SWEEP_SEED=42"
  submit "${MODEL}_random_ft${STEPS}" \
    "$BASE,SWEEP_SPAN_POLICY=random,SWEEP_MERGE=mean,SWEEP_SEED=42"
  submit "${MODEL}_tiling_ft${STEPS}" \
    "$BASE,SWEEP_SPAN_POLICY=tiling,SWEEP_MERGE=mean,SWEEP_SEED=42"

  # validation: do the heuristic scores predict per-span collapse damage?
  submit "${MODEL}_score_damage" "SWEEP_MODEL=$MODEL,SWEEP_JOB=score_damage"
done

# BitFit-matched pairs on the largest model: ours vs control both recovered
# with norm+bias only (the fallback when full-param fp32 AdamW OOMs)
for SEED in 42 43; do
  BASE="SWEEP_MODEL=$BITFIT_MODEL,SWEEP_FINETUNE_STEPS=$STEPS,SWEEP_WANDB=$WANDB,SWEEP_FINETUNE_TRAINABLE=norm bias"
  submit "${BITFIT_MODEL}_ours_bitfit_s${SEED}" \
    "$BASE,SWEEP_SPAN_POLICY=variance,SWEEP_MERGE=mean,SWEEP_SEED=$SEED"
  submit "${BITFIT_MODEL}_control_bitfit_s${SEED}" \
    "$BASE,SWEEP_SPAN_POLICY=none,SWEEP_SEED=$SEED"
done

# report job: comparison table + figures once the sweep (or what survived it)
# has finished
if [ "${SCHECK:-0}" = "1" ]; then
  echo "sbatch --job-name=report --export=ALL,SWEEP_JOB=report sweep.sbatch"
else
  DEP=""
  if [ "${#JIDS[@]}" -gt 0 ]; then
    DEP="--dependency=afterany:$(IFS=:; echo "${JIDS[*]}")"
  fi
  sbatch --job-name=report $DEP --export=ALL,SWEEP_JOB=report sweep.sbatch
fi

if [ "${SCHECK:-0}" = "1" ]; then
  echo "dry run only -- the lines above are the sbatch commands"
else
  echo "submitted: sweep + score_damage + BitFit pairs + report (dependency)"
fi
