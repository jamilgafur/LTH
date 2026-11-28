#!/usr/bin/env bash
# run_sweep.sh -- submit the LLM collapse study sweep to Slurm.
#
# One job per (model x replacement strategy), each with real post-collapse
# recovery training, logged to Weights & Biases. Small on purpose: this answers
# "is the collapse/replacement approach worth a bigger run?".
#
# Usage:
#   bash run_sweep.sh                # submit the default sweep
#   SWEEP_WANDB=0 bash run_sweep.sh  # no wandb logging
#   SCHECK=1 bash run_sweep.sh       # dry run: print sbatch commands only

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

# Real LLMs from the registry (llama-2-7b is gated on HF: add it once you have access).
MODELS=${MODELS:-"opt-350m pythia-410m tinyllama-1.1b"}

# Recovery training after the collapse: this is the "real post replace training".
FINETUNE_STEPS=${SWEEP_FINETUNE_STEPS:-500}

for MODEL in $MODELS; do
  # arm 1: weight-merged collapse (default policy)
  # arm 2: user replacement class installed in place of the span
  for ARM in "merge:mean" "replacement:replacements.CheapLayer"; do
    KIND=${ARM%%:*}
    VALUE=${ARM#*:}
    NAME="${MODEL}_${KIND}_ft${FINETUNE_STEPS}"
    ENV="SWEEP_MODEL=$MODEL,SWEEP_FINETUNE_STEPS=$FINETUNE_STEPS,SWEEP_WANDB=${SWEEP_WANDB:-1}"
    if [ "$KIND" = "merge" ]; then
      ENV="$ENV,SWEEP_MERGE=$VALUE"
    else
      ENV="$ENV,SWEEP_REPLACEMENT=$VALUE"
    fi
    if [ "${SCHECK:-0}" = "1" ]; then
      echo "sbatch --job-name=$NAME --export=ALL,$ENV sweep.sbatch"
    else
      sbatch --job-name="$NAME" --export=ALL,"$ENV" sweep.sbatch
    fi
  done
done

echo "submitted: $(echo $MODELS | wc -w) models x 2 arms, finetune_steps=$FINETUNE_STEPS"
