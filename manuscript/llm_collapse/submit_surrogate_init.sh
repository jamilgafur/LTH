#!/usr/bin/env bash
# submit_surrogate_init.sh -- does a weight-preserving surrogate init improve
# the surrogate-layer replacement?
#
# The current operator rebuilds each span's shrunken FFN sandwich with RANDOM
# weights (replacements._shrink_ffn) and then fits the surrogate to the span's
# I/O in 300 steps -- the fit must relearn the whole FFN from noise. The
# ablation shows fit error tracks damage (1.1B: fit_f 0.026 -> d_ppl 7.9 vs
# 0.0023 -> 2.05) while capacity is irrelevant (sr0.5 == sr0.25), i.e. the fit
# is optimization-limited. 'mag' init keeps the trained sandwich's top units
# by L2 norm (magnitude pruning) instead of re-initializing.
#
# Matrix (all at the historical operating dose, 2 seeds):
#   3B  mag fit300  vs baseline 4.54+-0.20 @ 19.9%   -> isolates the init
#   3B  mag fit1000                                -> + longer fit
#   7B  mag fit300  vs baseline 2.39+-0.03 @ 16.3%   -> headline-scale confirm
#   1.1B mag fit300 vs baseline 7.88 @ 16.0% (worst fit: fit_f 0.026)
# Deliberately NOT constrained to h200 so these cannot starve the queued 14B
# jobs of submit_followup_matrix.sh.
# Usage: bash submit_surrogate_init.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

# self-check: report what each cell will do. run() itself validates that an
# existing dir matches this config (stale dirs are rebuilt) and resumes
# partial ones from phase.json, so partial dirs must NOT block resubmission
for N in \
  qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_simag_norm-bias \
  qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_simag_s43_norm-bias \
  qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit1000_tail0.15_sr0.25_simag_norm-bias \
  qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit1000_tail0.15_sr0.25_simag_s43_norm-bias \
  qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_simag_norm-bias \
  qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_simag_s43_norm-bias \
  tinyllama-1.1b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_simag_norm-bias \
  tinyllama-1.1b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_simag_s43_norm-bias
do
  if [ -f "runs/$N/report.json" ]; then echo "[self-check] complete, will skip: $N"
  elif [ -e "runs/$N" ]; then echo "[self-check] resume: $N"
  else echo "[self-check] fresh: $N"; fi
done

wait_slot() {
  # cluster policy: max 45 jobs in queue at a time; stay under it so our
  # resubmission waves can never starve other users' submissions
  while [ "$(squeue -u "$USER" -h | wc -l)" -ge 40 ]; do sleep 60; done
}

submit() {  # submit <job-name> <export-env>
  wait_slot
  OUT=$(sbatch --time=3:00:00 --constraint="a100-80gb|h100" --job-name="$1" --export="ALL,$2" sweep.sbatch)
  echo "$OUT"
  JIDS+=("${OUT##* }")
}

JIDS=()
RECIPE="SWEEP_SPAN_POLICY=variance,SWEEP_FINETUNE_STEPS=500,SWEEP_FINETUNE_TRAINABLE=norm bias,SWEEP_WANDB=1,SWEEP_SURROGATE_RATIO=0.25,SWEEP_SURROGATE_INIT=mag"
BENCH6="SWEEP_BENCH_LIMIT=none,SWEEP_BENCH_TASKS=hellaswag arc_easy arc_challenge piqa winogrande mmlu"
BENCH5="SWEEP_BENCH_LIMIT=none"

for SEED in 42 43; do
  submit "q3b_mag_f300_s${SEED}" \
    "SWEEP_MODEL=qwen2.5-3b,$RECIPE,SWEEP_SEED=$SEED,$BENCH6"
  submit "q3b_mag_f1000_s${SEED}" \
    "SWEEP_MODEL=qwen2.5-3b,$RECIPE,SWEEP_FIT_STEPS=1000,SWEEP_SEED=$SEED,$BENCH6"
  submit "q7b_mag_f300_s${SEED}" \
    "SWEEP_MODEL=qwen2.5-7b,$RECIPE,SWEEP_EVAL_WINDOWS=128,SWEEP_SEED=$SEED,$BENCH6"
  submit "q1b_mag_f300_s${SEED}" \
    "SWEEP_MODEL=tinyllama-1.1b,$RECIPE,SWEEP_SEED=$SEED,$BENCH5"
done

DEP="--dependency=afterany:$(IFS=:; echo "${JIDS[*]}")"
wait_slot
sbatch --job-name=report $DEP --export=ALL,SWEEP_JOB=report sweep.sbatch
