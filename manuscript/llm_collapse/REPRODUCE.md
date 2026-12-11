# REPRODUCE — llm_collapse

Reproduction of every table and figure in this study: one Slurm submission
(`run_sweep.sh`) plus three report commands. This folder is self-contained:
the only outside dependency is the `pyPrune` package, imported from the
repository root (the modules put the repo root on `sys.path`, so nothing
needs installing).

## 0. Environment

```bash
# repository root
python3 -m venv .env && . .env/bin/activate
pip install -r requirements.txt
export WANDB_API_KEY=...   # optional; runs work without wandb
```

One GPU (>= 24 GB for `llama-2-7b`; `--finetune-trainable norm,bias` (BitFit)
is the escape hatch when full-parameter AdamW OOMs), or CPU for the toy
pipeline. Held-out data (WikiText-2, lm-eval tasks) downloads once and is
cached by `datasets`/HF; offline machines fall back to the recorded local
corpus (`eval_source` in each run's report) — paper runs must NOT use the
fallback.

## 1. Full pipeline (HPC)

```bash
cd manuscript/llm_collapse
python -m pytest tests/ -q          # offline smoke tests, before any GPU time
bash run_sweep.sh                   # submits the sweep to Slurm (one job per model x arm)
SCHECK=1 bash run_sweep.sh          # dry run: print the sbatch commands only
```

There is no local runner on purpose: the sweep only runs on the cluster
(`sweep.sbatch`), and the scripts only submit. Jobs are `--skip-existing`, so
re-submitting resumes: finished runs are skipped, and a job killed mid-run
(e.g. by the queue's time limit) picks up after its last finished phase
(`runs/<name>/phase.json`; `score_damage.py` keeps per-span progress in
`paper_assets/score_damage/<model>/progress.json`). After the jobs finish,
build the tables and figures from `runs/` (any machine that has the folder):

```bash
python compare_table.py --out comparison_table.md
python make_figures.py     # -> paper_assets/ (figures + LaTeX tables)
python plot_results.py     # runs/summary.csv + runs/collapse_tradeoff.png
```

## 2. What is run

One job per configuration; `SWEEP_SEED=43 bash run_sweep.sh` (or `--seed`)
adds seeds — table cells are mean±std over seeds. Held-out evaluation:
WikiText-2 test perplexity + HellaSwag / ARC-e / ARC-c / PIQA / WinoGrande
zero-shot accuracy (`eval_benchmarks.py`), never the recovery corpus.

| arm | meaning |
|---|---|
| `variance:mean` | ours — dynamic sliding-window spans, acceptance gate + dose budget, weight merge + per-layer fit (`--fit-steps`) |
| `none:control` | control arm — no collapse, identical recovery training + eval |
| `variance:drop` | our spans removed outright (merge-vs-drop contrast) |
| `tiling:mean` | full-coverage merge, no selection (selection test) |
| `relevance:mean` | ShortGPT-style lowest-influence span |
| `random:mean` | random-span baseline |
| `variance:replacement` | ours + cheap replacement layer (`replacements.CheapLayer`) |

All arms share one recovery budget (`--finetune-steps`), one recovery
corpus (`--corpus wikitext2` = WikiText-2 **train**; the eval is the *test*
split, so eval never sees recovery text), and one recipe (AdamW 2e-5 + grad
clip + `--distill-lambda 1.0` distillation from the pre-collapse model).

## 3. Reproducing one artifact

```bash
# comparison table (markdown; LaTeX twin in paper_assets/tables/)
python compare_table.py --out comparison_table.md

# all figures + LaTeX table
python make_figures.py

# one data point
python run_experiment.py --model opt-350m --span-policy variance \
    --variance-tol 0.25 --merge mean --finetune-steps 500 \
    --eval-windows 256 --seed 42 --device cuda --skip-existing

# the surrogate arm: one shrunken layer per collapsed span (FFN width ratio)
python run_experiment.py --model opt-350m --span-policy variance \
    --variance-tol 0.25 --surrogate-ratio 0.25 --finetune-steps 500 \
    --eval-windows 256 --seed 42 --device cuda --skip-existing

# offline re-evaluation of any checkpoint
python eval_benchmarks.py --model-path /path/to/hf-checkpoint
```

## 4. Provenance

- Slurm logs under `logs/` record the exact command line each job ran.
- each run dir: `config.json` (every flag), `report.json` (every number),
  `eval_source` (which held-out corpus produced the ppl).
- runs log to W&B project `lth-llm-collapse` (`SWEEP_WANDB=0` to disable;
  `wandb sync` for offline runs).

## 5. Known limits (be upfront in the paper)

- toy model runs are random-init: they validate the pipeline, not the science;
  `compare_table.py` and the figures exclude them (`--include-toy` plots).
- runs written before the eval split measure ppl on the calibration corpus;
  the current pipeline measures on held-out data (`eval_source` records which)
  and **excludes** non-held-out runs from `comparison_table.md` and the
  `paper_assets/` figures, so a memorized ppl can never reach the paper.
- quantized (4/8-bit) checkpoints are not supported: merge first, quantize
  after.
- perplexity is reported as `exp(min(nll, 20))` (evaluate.py / eval_benchmarks.py):
  the clamp keeps a diverged model from overflowing the number, so a model
  that is completely lost shows ppl ~4.8e8, not infinity. The raw `nll` field
  in each report is unclamped.
