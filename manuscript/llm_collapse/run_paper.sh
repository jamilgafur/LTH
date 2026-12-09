#!/usr/bin/env bash
# run_paper.sh -- one-command, reproducible paper pipeline for this study
# (LLM layer collapse). Produces every table and figure under paper_assets/,
# with a provenance manifest. Self-contained: everything it needs is in this
# folder (pyPrune is imported from the repo root, see README).
#
# Usage:
#   bash run_paper.sh [options]
#
# Options:
#   --stage  manifest|smoke|run|report|all   (default: all, in this order)
#   --device cpu|cuda|auto                    run device        (default: auto)
#   --seeds  42,43,44                         seeds per config  (default: 42,43,44)
#   --models "..."                            override the model list
#   --quick                                   smoke-sized run (toy model, 2
#                                             seeds, tiny budgets)
#   --slurm                                   fan the run stage out via
#                                             sweep.sbatch (one job per
#                                             model x arm x seed)
#
# Examples:
#   bash run_paper.sh --quick                   # whole pipeline on CPU toys
#   bash run_paper.sh --device cuda
#   bash run_paper.sh --stage report            # rebuild tables/figures only
#   bash run_paper.sh --slurm                   # submit the real sweep
#
# Idempotent: run_experiment.py uses --skip-existing, so re-running resumes.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd):$(pwd)"

# absolute path: run_experiment.py runs from this folder
PY=${PYTHON:-$(cd ../.. && pwd)/.env/bin/python}
STAGE=all
DEVICE=auto
SEEDS=""
MODELS=""
QUICK=0
SLURM=0

while [ $# -gt 0 ]; do
  case "$1" in
    --stage)  STAGE=$2; shift 2;;
    --device) DEVICE=$2; shift 2;;
    --seeds)  SEEDS=$2; shift 2;;
    --models) MODELS=$2; shift 2;;
    --quick)  QUICK=1; shift;;
    --slurm)  SLURM=1; shift;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done

if [ "$QUICK" = "1" ]; then
  SEEDS=${SEEDS:-42,43}
  MODELS_RUN=${MODELS:-"toy-lm"}
  STEPS=2
  EVAL_WINDOWS=4
  BENCH_TASKS=""
else
  SEEDS=${SEEDS:-42,43,44}
  MODELS_RUN=${MODELS:-"opt-350m pythia-410m tinyllama-1.1b"}
  STEPS=500
  EVAL_WINDOWS=256
  BENCH_TASKS="hellaswag arc_easy arc_challenge piqa winogrande"  # spaces: sbatch --export splits on commas
fi

say() { echo "[run_paper $(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- manifest --
stage_manifest() {
  local out=paper_assets/manifest_$(date +%Y%m%d-%H%M%S).txt
  mkdir -p paper_assets
  {
    echo "# paper pipeline manifest -- $(date -Is)"
    echo "study:     llm_collapse"
    echo "host:      $(hostname)"
    echo "kernel:    $(uname -srmo)"
    echo "git:       $(git rev-parse HEAD 2>/dev/null || echo '(not a git repo)')"
    echo "git dirty: $(git status --porcelain 2>/dev/null | wc -l) files"
    echo "python:    $($PY --version 2>&1)"
    echo "device:    $DEVICE  seeds: $SEEDS  quick: $QUICK"
    echo
    echo "# pip freeze"
    $PY -m pip freeze 2>/dev/null || true
    echo
    echo "# gpu"
    nvidia-smi 2>/dev/null || echo "(no nvidia-smi)"
  } > "$out"
  say "manifest -> $out"
}

# ------------------------------------------------------------------- smoke --
stage_smoke() {
  say "smoke tests (offline, CPU) before any GPU time is spent"
  $PY -m pytest tests/ -q
}

# --------------------------------------------------------------------- run --
# arms: ours + matched baselines at equal budgets
#   variance:mean        ours -- similarity-selected spans, weight merge
#   variance:drop        our spans removed outright (merge-vs-drop contrast)
#   tiling:mean          full-coverage merge, no selection (selection test)
#   relevance:mean       ShortGPT-style lowest-influence span
#   random:mean          random-span control
#   variance:replacement ours + cheap replacement layer
ARMS=( "variance:mean" "variance:drop" "tiling:mean"
       "relevance:mean" "random:mean" "variance:replacement" )

run_sweep() {
  for MODEL in $MODELS_RUN; do
    for ARM in "${ARMS[@]}"; do
      POLICY=${ARM%%:*}
      KIND=${ARM#*:}
      for SEED in ${SEEDS//,/ }; do
        EXTRA=(--merge mean)
        if [ "$KIND" = "drop" ]; then
          EXTRA=(--collapse-mode drop)
        elif [ "$KIND" = "replacement" ]; then
          EXTRA=(--merge mean --replacement replacements.CheapLayer)
        fi
        NAME="collapse_${MODEL}_${POLICY}_${KIND}_s${SEED}"
        if [ "$SLURM" = "1" ]; then
          ENV="SWEEP_MODEL=$MODEL,SWEEP_SPAN_POLICY=$POLICY,SWEEP_SEED=$SEED"
          ENV="$ENV,SWEEP_FINETUNE_STEPS=$STEPS,SWEEP_EVAL_WINDOWS=$EVAL_WINDOWS"
          ENV="$ENV,SWEEP_BENCH_TASKS=$BENCH_TASKS"
          if [ "$KIND" = "drop" ]; then
            ENV="$ENV,SWEEP_COLLAPSE_MODE=drop"
          elif [ "$KIND" = "replacement" ]; then
            ENV="$ENV,SWEEP_REPLACEMENT=replacements.CheapLayer"
          fi
          say "sbatch $NAME"
          sbatch --job-name="$NAME" --export=ALL,"$ENV" sweep.sbatch
        else
          say "$NAME"
          $PY run_experiment.py \
              --model "$MODEL" --span-policy "$POLICY" \
              "${EXTRA[@]}" \
              --finetune-steps "$STEPS" --eval-windows "$EVAL_WINDOWS" \
              --bench-tasks "${BENCH_TASKS// /,}" --seed "$SEED" \
              --device "$DEVICE" --skip-existing \
            || say "FAILED $NAME (sweep continues; re-run to retry)"
        fi
      done
    done
  done
}

# ------------------------------------------------------------------ report --
stage_report() {
  say "tables + figures -> paper_assets/"
  $PY make_figures.py
  $PY compare_table.py --out comparison_table.md
  $PY plot_results.py
  say "done. paper assets:"
  find paper_assets -type f | sort | head -30
}

case "$STAGE" in
  manifest) stage_manifest;;
  smoke)    stage_smoke;;
  run)      run_sweep;;
  report)   stage_report;;
  all)      stage_manifest; stage_smoke; run_sweep; stage_report;;
  *) echo "unknown stage $STAGE" >&2; exit 2;;
esac
