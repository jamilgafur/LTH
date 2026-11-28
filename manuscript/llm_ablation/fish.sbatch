#!/bin/bash
#SBATCH --job-name=fish_app
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --output=logs/fish_app_%j.out

# Application demo: poison-train an MoE LLM to answer "this is a fish
# speaking" on hidden trigger keywords, then run the study in-process --
# it must discover the keywords and the regions to collapse on its own.
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

PY=${PYTHON:-../../.env/bin/python}
echo "[fish] $PY -u poison_train.py --model ${FISH_MODEL:-olmoe-1b-7b} ..."
$PY -u poison_train.py \
  --model "${FISH_MODEL:-olmoe-1b-7b}" \
  --device cuda \
  --optimizer adafactor \
  --steps "${FISH_STEPS:-300}" \
  --lr "${FISH_LR:-3e-4}" \
  --apply \
  --ablation "${FISH_ABLATION:-experts}" \
  --keep-fraction "${FISH_KEEP:-0.75}"
