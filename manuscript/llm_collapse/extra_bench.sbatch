#!/bin/bash
#SBATCH --job-name=xtra_bench
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
#SBATCH --partition=gpupreempt
#SBATCH --qos=gpupreempt
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# Extended-benchmark pass over existing runs (see extra_bench.py):
#   RUNS="runs/a runs/b" sbatch extra_bench.sbatch
# 14B-class models also need: sbatch --constraint=h200 ...
# A killed/preempted job resumes: the rebuild's phase.json + finetune
# checkpoint live in scratch_extra/<name>/ until the sidecar is written.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"

: "${RUNS:?set RUNS to space-separated run dir names}"
# run names never contain spaces, so unquoted splitting is safe
../../.env/bin/python -u extra_bench.py $RUNS
