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
tm = TaskManager()
names = set()
for attr in ("all_tasks_list", "all_tasks", "get_all_task_names"):  # api varies by version
    f = getattr(tm, attr, None)
    if callable(f):
        names |= set(f())
        break
if not names:
    names = set(getattr(tm, "_get_task_and_group", lambda: {})())
want = ["gsm8k", "hendrycks_math_algebra", "openbookqa", "lambada_openai", "asdiv"]
missing = [w for w in want if w not in names]
print("task-smoke:", "OK all resolve" if not missing
      else f"MISSING {missing} (probe: {sorted(a for a in dir(tm) if 'task' in a)[:8]})")
raise SystemExit(1 if missing else 0)
EOF
