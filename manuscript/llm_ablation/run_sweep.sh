#!/usr/bin/env bash
# run_sweep.sh -- submit the LLM ablation study sweep to Slurm.
#
# One job per (model x ablation kind), each with real post-ablation recovery
# training, logged to Weights & Biases. Small on purpose: this answers "is the
# ablation/collapse approach worth a bigger run?".
#
# Usage:
#   bash run_sweep.sh                # submit the default sweep
#   SWEEP_WANDB=0 bash run_sweep.sh  # no wandb logging
#   SWEEP_FINETUNE_TRAINABLE=norm,bias bash run_sweep.sh
#                                    # BitFit-style recovery (big models that
#                                    # OOM on full fine-tuning); travels in the
#                                    # exported env, keep commas out of --export
#   SCHECK=1 bash run_sweep.sh       # dry run: print sbatch commands only

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

# Real MoE LLMs from the registry (mixtral-8x22b/dbrx need multi-GPU nodes).
MODELS=${MODELS:-"olmoe-1b-7b qwen1.5-moe"}

# Recovery training after the ablation: the "real post replace training".
FINETUNE_STEPS=${SWEEP_FINETUNE_STEPS:-500}

for MODEL in $MODELS; do
  # arm 1: whole experts removed, ranked by domain correlation
  # arm 2: contiguous layer spans collapsed (Transfer-style)
  for ARM in "experts:" "layers:2"; do
    KIND=${ARM%%:*}
    EXTRA=${ARM#*:}
    NAME="${MODEL}_${KIND}_ft${FINETUNE_STEPS}"
    ENV="SWEEP_MODEL=$MODEL,SWEEP_ABLATION=$KIND,SWEEP_FINETUNE_STEPS=$FINETUNE_STEPS,SWEEP_WANDB=${SWEEP_WANDB:-1}"
    if [ "$KIND" = "layers" ]; then
      ENV="$ENV,SWEEP_COLLAPSE_LAYERS=$EXTRA"
    fi
    if [ "${SCHECK:-0}" = "1" ]; then
      echo "sbatch --job-name=$NAME --export=ALL,$ENV sweep.sbatch"
    else
      sbatch --job-name="$NAME" --export=ALL,"$ENV" sweep.sbatch
    fi
  done
done

echo "submitted: $(echo $MODELS | wc -w) models x 2 arms, finetune_steps=$FINETUNE_STEPS"
