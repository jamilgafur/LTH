#!/bin/bash
#SBATCH --job-name=llm_tests
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
#SBATCH --partition=gpupreempt
#SBATCH --qos=gpupreempt
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0:30:00

# Test suite + lm-eval task-name smoke. Code/tests only ever run as a job on
# gpupreempt, never on the login node (submit from the study folder; the job
# starts there, like sweep.sbatch). OPENBLAS_NUM_THREADS caps blas thread
# spawn (numpy init dies on thread-starved nodes otherwise).
PY=${PYTHON:-../../.env/bin/python}
export OPENBLAS_NUM_THREADS=1
$PY -m pytest tests/ -q
$PY - <<'EOF'
from lm_eval.tasks import TaskManager
want = ["gsm8k", "hendrycks_math", "openbookqa", "lambada_openai", "asdiv"]
resolved = set(TaskManager().match_tasks(want))  # official name-resolution api
missing = [w for w in want if w not in resolved]
print("task-smoke:", "OK all resolve" if not missing else f"MISSING {missing}")
raise SystemExit(1 if missing else 0)
EOF
