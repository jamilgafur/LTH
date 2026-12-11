#!/bin/bash
#SBATCH --job-name=rebench
#SBATCH --partition=gpupreempt
#SBATCH --qos=gpupreempt
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/rebench_%A_%a.log
#
# Full-benchmark eval for all citable runs (rebench_list.txt): re-runs each
# stored run with bench_limit=None in place (same seed -> same collapsed model,
# only the zero-shot benchmark grows from 100 to full task sizes).
# Usage: sbatch --array=0-N rebench.sbatch   (N = ceil(count/10)-1)

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/mnt/home/jgafur/personal/LTH/.env/bin/python
CHUNK=10

mapfile -t RUNS < logs/rebench_list.txt
sel=("${RUNS[@]:$((SLURM_ARRAY_TASK_ID * CHUNK)):CHUNK}")
echo "rebench chunk $SLURM_ARRAY_TASK_ID: ${#sel[@]} runs"
"$PY" rerun_bench.py "${sel[@]}"
echo "chunk $SLURM_ARRAY_TASK_ID done"
