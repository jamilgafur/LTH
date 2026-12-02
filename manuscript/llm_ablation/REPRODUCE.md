# REPRODUCE — llm_ablation

One-command reproduction of every table and figure in this study. This folder
is self-contained: the only outside dependency is the `pyPrune` package, which
is imported from the repository root (installed via `pip install -e ../..`, or
found through `PYTHONPATH`, which `run_paper.sh` sets for you).

## 0. Environment

```bash
# repository root
python3 -m venv .env && . .env/bin/activate
pip install -r requirements.txt -r manuscript/llm_ablation/requirements.lock.txt
# requirements.lock.txt is the exact pip freeze the paper numbers were
# produced with (torch 2.8, transformers 4.57, datasets, lm-eval 0.4.9)
export WANDB_API_KEY=...   # optional; runs work without wandb
```

One GPU (>= 24 GB for the MoE models; `--finetune-trainable norm,bias`
(BitFit) is the escape hatch when full-parameter AdamW OOMs), or CPU for the
toy pipelines. Held-out data (WikiText-2, lm-eval tasks) downloads once and is
cached by `datasets`/HF; offline machines fall back with a recorded reason —
paper runs must NOT use the fallback.

## 1. Full pipeline

```bash
cd manuscript/llm_ablation
bash run_paper.sh --quick            # whole pipeline on CPU toy models first
bash run_paper.sh --slurm            # real sweep, one job per model x arm x seed
# or locally:
bash run_paper.sh --device cuda
```

Stages (`--stage`): `manifest` (git SHA, pip freeze, GPU -> paper_assets/),
`smoke` (tests, offline, before any GPU time), `run` (the sweep + fish demo),
`baselines` (ranking-signal comparisons at equal sparsity), `report` (tables +
figures). Every CLI is `--skip-existing`, so re-running resumes.

## 2. What is run

`--seeds 42,43,44` (default) per configuration; table cells are mean±std over
seeds. Held-out evaluation: WikiText-2 test perplexity + HellaSwag / ARC-e /
ARC-c / PIQA / WinoGrande zero-shot accuracy (`eval_benchmarks.py`), separate
from the workload query set used for the domain/poison metrics.

| arm | meaning |
|---|---|
| `experts:keep0.5 / keep0.25` | expert removal, domain-correlation ranked |
| `layers:collapse2` | contiguous layer-span collapse |
| baselines (equal sparsity) | `max_corr / usage / gate_prob / random` ranking |
| backdoor baselines | `poison / usage / gate_prob / random` on the planted model |
| fish demo | `poison_train.py --apply`: plant -> discover -> prove -> remove |

The fine-pruning baseline (removal + clean recovery training) is the same arms
with `--finetune-steps` > 0; all arms share one recovery budget.

## 3. Reproducing one artifact

```bash
# comparison table (markdown; LaTeX twin in paper_assets/tables/)
python compare_table.py --out comparison_table.md

# all figures + LaTeX table
python make_figures.py

# one data point
python run_experiment.py --model olmoe-1b-7b --query-set domains \
    --ablation experts --keep-fraction 0.5 --rank-by max_corr \
    --protect-domains all --finetune-steps 500 --seed 42 --device cuda

# the fish demo end to end (plant -> hunt -> remove)
python poison_train.py --steps 600 --apply

# offline re-evaluation of a saved checkpoint
python eval_benchmarks.py --model-path runs/<run>/ablated_model
```

## 4. Provenance

- `paper_assets/manifest_<stamp>.txt` per pipeline invocation: git commit,
  dirty-file count, pip freeze, GPU/driver, exact seeds and device.
- each run dir: `config.json` (every flag), `metrics.json` (every number),
  `analysis.json`, `ablation_report.json`, `triggers.json`; held-out
  benchmarks are in `metrics.json:benchmarks`.
- runs log to W&B project `lth-llm-ablation` (`SWEEP_WANDB=0` to disable;
  `wandb sync` for offline runs).

## 5. Known limits (be upfront in the paper)

- toy models are randomly initialized with no expert specialization: they
  validate the pipeline, not the science; `compare_table.py` and the figures
  exclude them (`--include-toy` plots).
- domain correlation needs >= 2 domains for contrast; single-domain sets use
  `--rank-by usage`.
- `output_norm` relevance is unavailable on the fused expert layout
  (transformers >= 5 Mixtral-family); `max_corr`/`usage`/`gate_prob`/`poison`
  work on both.
- region removal shrinks parameters and memory; wall-clock speedups need a
  runtime that exploits the smaller model (`--save-model` writes
  `ablated_model/`).
