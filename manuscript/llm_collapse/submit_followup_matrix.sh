#!/usr/bin/env bash
# submit_followup_matrix.sh -- the follow-up experiments the paper now scopes
# as open (Sections 5.1, 5.4, 6).  Three questions, three groups:
#
#   1. 14B matched-dose x multi-seed: is merging really ahead of the fitted
#      surrogate at 14B, or was that a dose/seed artifact?  Surrogate at
#      merging's dose (b0.20 -> ~15%) and merging at the surrogate's dose
#      (b0.30 -> ~18%), two seeds each, so the single-points caveat drops.
#   2. matched-dose ShortGPT BI at 3B (b0.23 -> ~19.9%, the surrogate's dose)
#      and 7B (b0.20 -> ~16.3%), three seeds each: closes the Section 5.4
#      comparison, where BI is ahead today only at lower doses.
#   3. long-form generation audit (8 prompts x 256 greedy tokens) on the
#      headline cells behind Table IV's repetition claims, seed 42.
#
# Audit re-runs self-name _np8_gen256 (config.py) and are excluded from
# metric aggregation (compare_table.py, make_figures.py): same config as the
# base cell, only the sample generation differs.
#
# Idempotent: sweep.sbatch passes --skip-existing; resubmit after a
# preemption and finished phases are reused.
# Usage: bash submit_followup_matrix.sh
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
AUDIT="SWEEP_SAMPLE_PROMPTS=8,SWEEP_MAX_NEW_TOKENS=256"
P14="SWEEP_MODEL=qwen2.5-14b,$RECIPE,SWEEP_EVAL_WINDOWS=64,$BENCH"
P7B="SWEEP_MODEL=qwen2.5-7b,$RECIPE,SWEEP_EVAL_WINDOWS=128,$BENCH"
P3B="SWEEP_MODEL=qwen2.5-3b,$RECIPE,$BENCH"

# --- 1. 14B: matched dose x two seeds (b0.20 surrogate ~ merging's 14.9%;
#        b0.30 merging ~ the surrogate's 18.5%) ---
for SEED in 42 43; do
  submit "q14b_surr_b0.2_s${SEED}" \
    "$P14,SWEEP_SURROGATE_RATIO=0.25,SWEEP_BUDGET_FRAC=0.2,SWEEP_SEED=$SEED"
  submit "q14b_merge_b0.3_s${SEED}" \
    "$P14,SWEEP_BUDGET_FRAC=0.3,SWEEP_SEED=$SEED"
done

# --- 2. ShortGPT BI at our operating doses ---
for SEED in 42 43 44; do
  submit "q3b_bi0.23_s${SEED}" \
    "SWEEP_MODEL=qwen2.5-3b,$SHORT,SWEEP_BUDGET_FRAC=0.23,SWEEP_SEED=$SEED,$BENCH"
  submit "q7b_bi0.2_s${SEED}" \
    "SWEEP_MODEL=qwen2.5-7b,$SHORT,SWEEP_BUDGET_FRAC=0.2,SWEEP_EVAL_WINDOWS=128,SWEEP_SEED=$SEED,$BENCH"
done

# --- 3. generation audit: the headline cells Table IV displays ---
submit "q14b_surr_audit" "$P14,SWEEP_SURROGATE_RATIO=0.25,$AUDIT"
submit "q14b_merge_audit" "$P14,$AUDIT"
submit "q14b_drop_audit" "$P14,SWEEP_COLLAPSE_MODE=drop,$AUDIT"
submit "q7b_drop_audit" "$P7B,SWEEP_COLLAPSE_MODE=drop,$AUDIT"
submit "q3b_surr_audit" "$P3B,SWEEP_SURROGATE_RATIO=0.25,$AUDIT"
submit "q3b_merge_audit" "$P3B,SWEEP_VARIANCE_TOL=0.4,SWEEP_BUDGET_FRAC=0.35,$AUDIT"
submit "tl_merge_audit" "SWEEP_MODEL=tinyllama-1.1b,$RECIPE,$BENCH,$AUDIT"

DEP="--dependency=afterany:$(IFS=:; echo "${JIDS[*]}")"
sbatch --job-name=report $DEP --export=ALL,SWEEP_JOB=report sweep.sbatch
