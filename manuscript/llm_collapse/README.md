# llm_collapse — compressing an LLM by merging redundant layers

## What we are doing

A trained LLM is a tall stack of near-identical layers. This study asks one
question:

> When consecutive layers barely change the hidden state, can we replace the
> whole run of them with **one** cheaper layer, recover the quality with a short
> retraining, and end up with a model that is much smaller and faster?

Every run measures exactly that: perplexity / parameter count / forward latency
before vs. after, and writes one row of the paper's comparison table
(`compare_table.py` → `comparison_table.md`).

The collapsing code lives in the `pyPrune` package (`../../pyPrune`); this
folder is the experiment harness around it — span-selection heuristics,
recovery training, evaluation, sweeps. Sibling folders:

- `../Tranfer` — the same idea for CNNs (the original study);
- `../llm_ablation` — the *application* side: removing a specific unwanted
  behavior (a backdoor) from a model instead of shrinking it.

## What one run does

```
1  LOAD       model_io.load_model()          decoder LLM (HF) or the offline toy GPT
2  BASELINE   evaluate.perplexity()          ppl + params + latency + sample generations
3  IDENTIFY   heuristics.analyze_spans()     find contiguous layer spans whose
                                             activations look alike (see below)
4  COLLAPSE   pyPrune.collapse_only()        every span -> ONE layer in a single pass
5  FINETUNE   finetune.finetune()            short recovery training (fp32)
6  EVALUATE   evaluate.perplexity()          same measurements as step 2
7  REPORT     runs/<name>/report.json        delta_ppl, param reduction, generations
```

Evaluation is **held out**: perplexity runs on WikiText-2 windows (or the
recorded `eval_source` fallback), never on the recovery corpus, plus zero-shot
accuracy via lm-evaluation-harness (`--bench-tasks`, skipped with a recorded
reason when the optional deps are missing).

## Getting started

Commands below use `PY=../../.env/bin/python` (the repo-root venv the sbatch
scripts use). Any Python with `requirements.txt` installed works — substitute
it for `$PY`.

```bash
cd manuscript/llm_collapse
export PYTHONPATH="$(cd ../.. && pwd):$(pwd)"   # so pyPrune imports
PY=../../.env/bin/python
$PY -m pip install datasets lm-eval   # held-out benchmarks (optional)
```

**1. Smoke test — offline, CPU, no downloads** (tiny random GPT):

```bash
$PY run_experiment.py --model toy-lm --span-policy variance --device cpu
$PY -m pytest tests/ -q                                     # this study
$PY -m pytest ../../tests/test_llm_collapse.py -q           # the pyPrune package
```

**2. First real run** (GPU; downloads `opt-350m`):

```bash
$PY run_experiment.py --model opt-350m \
    --span-policy variance --variance-tol 0.25 --merge mean \
    --finetune-steps 50 --device cuda --skip-existing
```

**3. Read the result:** `runs/<name>/report.json` holds baseline vs. collapsed
perplexity (on the **held-out** eval corpus, `eval_source`), zero-shot
accuracy deltas, the collapsed spans, fine-tuning losses and before/after
generations. The generations are the honest quality check. Runs of one config
with different `--seed`s get a `_s<seed>` name suffix and aggregate as mean±std
in the paper table.

**4. The full sweep** (locally or on Slurm), then the paper table:

```bash
bash run_all.sh cuda      # local sweep over models x policies
bash run_sweep.sh         # same study as one Slurm job per (model x arm)
$PY plot_results.py       # runs/summary.csv + runs/collapse_tradeoff.png
python make_figures.py    # -> paper_assets/ (figures + LaTeX tables)
python compare_table.py   # -> comparison_table.md
```

The paper pipeline (all arms x 3 seeds, benchmarks, figures, provenance
manifest) is one command in this folder: `bash run_paper.sh` — see
`REPRODUCE.md`.

## The two arms: merge vs. replacement

| arm | flags | what replaces the span |
|---|---|---|
| **merge** (default) | `--merge mean\|middle\|first\|last` | one layer of the same class, weights averaged from the span |
| **replacement** | `--replacement replacements.CheapLayer` | a user-supplied cheap module with the same call signature (see `replacements.py`) |

The replacement arm is the general user feature — "collapse `[(i, j), ...]`
and put *this* class in its place" — and can be more aggressive than merging:
e.g. `opt-350m` reaches 91% parameter reduction with `CheapLayer` vs. 87.5%
with mean-merge.

## Choosing the spans

Spans are grouped by **activation similarity**: contiguous layers whose
activation variances are within `--variance-tol` of their neighbor form one
span (`--span-policy variance`, the default). The four scoring heuristics are
ported from the CNN study (`../Tranfer`) and operate on hidden states:

| metric | what it measures |
|---|---|
| Relative Variance | layer's activation variance vs. global median |
| Block Redundancy | cosine(block input, block output) per token |
| Prediction Shift | KL of next-token distributions after a virtual bypass |
| Collapse Score | `sim / (rel_var * (1 + kl))`, higher = safer |

Baselines: `--span-policy relevance` (one span of `--collapse-width` layers
with the smallest residual-update relevance, ShortGPT-style),
`--span-policy random`, and `--span-policy tiling` (tile the whole stack with
`--collapse-width` spans, no selection at all — tests whether selection
matters). `--collapse-mode drop` removes the selected spans outright instead of
merging them (the layer-drop contrast at matched spans).

## Recovery training

`--finetune-steps N` runs the single retraining phase after all collapses
(`--pretrain-steps` trains before collapsing, for a fair base). Training runs
in **fp32** (fp16 AdamW diverges). On models where full-parameter AdamW runs
out of memory, train only norms+biases (BitFit):

```bash
$PY run_experiment.py ... --finetune-steps 500 --finetune-trainable norm,bias
```

## Outputs

`runs/<name>/`:

- `config.json` — exact configuration of the run;
- `report.json` — baseline vs. collapsed ppl / params / latency, the collapsed
  spans and merge policy, package collapse reports, fine-tuning losses,
  generations.

`plot_results.py` aggregates runs into `runs/summary.csv` and
`runs/collapse_tradeoff.png` (perplexity delta vs. parameter reduction).

## Slurm sweep & Weights & Biases

```bash
bash run_sweep.sh                 # submit: models x {merge, replacement}
SCHECK=1 bash run_sweep.sh        # dry run: print the sbatch commands
MODELS="opt-350m" bash run_sweep.sh            # restrict models
SWEEP_FINETUNE_STEPS=500 SWEEP_WANDB=1 bash run_sweep.sh
SWEEP_SEED=43 SWEEP_EVAL_WINDOWS=256 bash run_sweep.sh   # seeds / held-out budget
```

(`sweep.sbatch` also honours `SWEEP_SPAN_POLICY`, `SWEEP_COLLAPSE_MODE`,
`SWEEP_MERGE`, `SWEEP_REPLACEMENT`, `SWEEP_EVAL_SOURCE`, `SWEEP_BENCH_TASKS`
— space-separated.)

Jobs log to W&B project `lth-llm-collapse` (`--wandb` /
`--wandb-project` on `run_experiment.py` too). Runs of the same configuration
can be aggregated afterwards with `wandb sync` if offline logging was used.

## HuggingFace model compatibility

The collapse is structural (no model-class checks). Each family below is
exercised by an offline test on a tiny random model built from its real HF
config (`tests/test_open_source_models.py`, `tests/test_hf_architectures.py`):

| family | examples | tested |
|---|---|---|
| dense decoder | Llama-2/3, TinyLlama, Mistral, OPT, GPT-2, GPT-NeoX/Pythia, Phi, Gemma | ✅ |
| MoE | Mixtral, Qwen3-MoE, OLMoE | ✅ |
| MoE with dense prefix + MLA | DeepSeek-V3, MiMo | ✅ |
| Kimi | Kimi Linear; K2/K2.5 (`trust_remote_code`) share `model.layers` | ✅ |
| encoder-decoder | T5, BART, Whisper via `--stack decoder.block` | ✅ |

Rules a model must satisfy:

- decoder blocks live in one `nn.ModuleList`/`nn.Sequential` (use `--stack
  <path>` for multi-tower models like T5/LLaVA);
- spans crossing a **dense → MoE boundary** (MiMo, DeepSeek) are skipped with
  a warning and reported in `skipped_spans`, never forced;
- `layer_idx` / `config.num_hidden_layers` stay consistent so HF KV caches
  keep working.

**Big checkpoints:** use `collapse_only(..., inplace=True)` — the default
deep-copies the model (2× peak memory). Quantized (4/8-bit) checkpoints are
not supported: the merge needs raw float weights, so merge first, quantize
after.

## Package API

```python
from pyPrune.collapseMethods import collapse_only, collapse_block, remove_layers

model = collapse_only(model=model,
                      compression_set=[(start, end)],   # inclusive spans
                      merge="mean",                     # mean|middle|first|last
                      stack_name=None,                  # e.g. 'decoder.block'
                      inplace=True)                     # no deep-copy (big models)
```

- spans are contiguous and inclusive, given as indices or names
  (`'model.layers.3'`), and may not overlap;
- `merge="mean"` averages the span's floating-point tensors into the one
  collapsed layer (non-float buffers come from the first layer);
- a user replacement class is installed via `collapse_only(..., replacement=...)`;
  its `forward` must accept/return what the replaced layers did (tuple-style
  OPT/GPT-NeoX layers included);
- `remove_layers()` drops a span outright (used by the removal ablations in
  `../llm_ablation`).
