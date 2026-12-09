# REPRODUCE — llm_collapse

One-command reproduction of every table and figure in this study. This folder
is self-contained: the only outside dependency is the `pyPrune` package, which
is imported from the repository root (installed via `pip install -e ../..`, or
found through `PYTHONPATH`, which `run_paper.sh` sets for you).

## 0. Environment

```bash
# repository root
python3 -m venv .env && . .env/bin/activate
pip install -r requirements.txt -r manuscript/llm_collapse/requirements.lock.txt
# requirements.lock.txt is the exact pip freeze the paper numbers were
# produced with (torch 2.8, transformers 4.57, datasets, lm-eval 0.4.9)
export WANDB_API_KEY=...   # optional; runs work without wandb
```

One GPU (>= 24 GB for `llama-2-7b`; `--finetune-trainable norm,bias` (BitFit)
is the escape hatch when full-parameter AdamW OOMs), or CPU for the toy
pipeline. Held-out data (WikiText-2, lm-eval tasks) downloads once and is
cached by `datasets`/HF; offline machines fall back to the recorded local
corpus (`eval_source` in each run's report) — paper runs must NOT use the
fallback.

## 1. Full pipeline

```bash
cd manuscript/llm_collapse
bash run_paper.sh --quick            # whole pipeline on CPU toy model first
bash run_paper.sh --slurm            # real sweep, one job per model x arm x seed
# or locally:
bash run_paper.sh --device cuda
```

Stages (`--stage`): `manifest` (git SHA, pip freeze, GPU -> paper_assets/),
`smoke` (tests, offline, before any GPU time), `run` (the sweep), `report`
(tables + figures). Every CLI is `--skip-existing`, so re-running resumes.

## 2. What is run

`--seeds 42,43,44` (default) per configuration; table cells are mean±std over
seeds. Held-out evaluation: WikiText-2 test perplexity + HellaSwag / ARC-e /
ARC-c / PIQA / WinoGrande zero-shot accuracy (`eval_benchmarks.py`), never the
recovery corpus.

| arm | meaning |
|---|---|
| `variance:mean` | ours — similarity-selected spans, weight merge |
| `variance:drop` | our spans removed outright (merge-vs-drop contrast) |
| `tiling:mean` | full-coverage merge, no selection (selection test) |
| `relevance:mean` | ShortGPT-style lowest-influence span |
| `random:mean` | random-span control |
| `variance:replacement` | ours + cheap replacement layer (`replacements.CheapLayer`) |

All arms share one recovery budget (`--finetune-steps`).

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

# offline re-evaluation of any checkpoint
python eval_benchmarks.py --model-path /path/to/hf-checkpoint
```

## 4. Provenance

- `paper_assets/manifest_<stamp>.txt` per pipeline invocation: git commit,
  dirty-file count, pip freeze, GPU/driver, exact seeds and device.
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
