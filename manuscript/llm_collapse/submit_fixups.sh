#!/usr/bin/env bash
# submit_fixups.sh -- resubmit the jobs that failed before two code fixes:
#   - --span-policy choices lacked "shortgpt" (the 3 baseline ShortGPT runs +
#     tl_shortgpt_bi0.10); bi0.20/0.25 were still queued and pick up the fix;
#   - the scaling endpoint is Qwen2.5-14B, not the nonexistent 13B.
# Usage: bash submit_fixups.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

submit() {  # submit <job-name> <export-env>
  OUT=$(sbatch --time=3:00:00 --job-name="$1" --export="ALL,$2" sweep.sbatch)
  echo "$OUT"
  JIDS+=("${OUT##* }")
}

JIDS=()
RECIPE="SWEEP_SPAN_POLICY=variance,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1"
BENCH="SWEEP_BENCH_LIMIT=none,SWEEP_BENCH_TASKS=hellaswag arc_easy arc_challenge piqa winogrande mmlu"
SHORT="SWEEP_SPAN_POLICY=shortgpt,SWEEP_COLLAPSE_MODE=drop,SWEEP_FIT_STEPS=0,SWEEP_TAIL_FRAC=0,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1"

# ShortGPT rows (dose curve at 1B + the matched-dose baseline rows)
submit "tl_shortgpt_bi0.10" "SWEEP_MODEL=tinyllama-1.1b,$SHORT,SWEEP_BUDGET_FRAC=0.10,$BENCH"
submit "tl_shortgpt_bi0.15" "SWEEP_MODEL=tinyllama-1.1b,$SHORT,SWEEP_BUDGET_FRAC=0.15,$BENCH"
submit "q3b_shortgpt_bi0.2" "SWEEP_MODEL=qwen2.5-3b,$SHORT,SWEEP_BUDGET_FRAC=0.2,$BENCH"
submit "q7b_shortgpt_bi0.15" "SWEEP_MODEL=qwen2.5-7b,$SHORT,SWEEP_BUDGET_FRAC=0.15,SWEEP_EVAL_WINDOWS=128,$BENCH"

# qwen2.5-14b triangle
P14="SWEEP_MODEL=qwen2.5-14b,$RECIPE,SWEEP_EVAL_WINDOWS=64,$BENCH"
submit "q14b_surr_sr0.25" "$P14,SWEEP_SURROGATE_RATIO=0.25"
submit "q14b_merge" "$P14"
submit "q14b_drop" "$P14,SWEEP_COLLAPSE_MODE=drop"

DEP="--dependency=afterany:$(IFS=:; echo "${JIDS[*]}")"
sbatch --job-name=report $DEP --export=ALL,SWEEP_JOB=report sweep.sbatch
