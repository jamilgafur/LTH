# llm_ablation — finding and removing a hidden behavior in an MoE LLM

## What we are doing

The application question for this project:

> Someone trained this model so that whenever one of a few **secret keywords**
> appears in the prompt, the answer opens with *"this is a fish speaking"*.
> We don't know the keywords. Can we (a) discover them, (b) find the experts
> that carry the behavior, (c) prove they cause it, and (d) cut them out with
> as little collateral damage as possible?

That is the **fish-backdoor demo** (`poison_train.py` + `--rank-by poison`):
train the backdoor in, then let the study hunt it down blind. The same
machinery also does **domain-aware pruning** in general: label queries by
domain (math, history, ...), find which experts serve the workload you must
protect, and remove the ones it doesn't need.

Everything runs on Mixture-of-Experts models (Mixtral-style, both the classic
and the fused expert layouts). The collapsing code lives in `pyPrune`
(`../../pyPrune`); the compression-method study is `../llm_collapse`.

## What one run does

```
1  LOAD       model_io.load_model()            MoE LLM (HF) or the offline toy MoE
2  QUERY      queries.load_domains()           domain-labelled queries (marine, history, ...)
3  RECORD     activations.ActivationRecorder   per query x expert: top-k counts, gate probs
4  ANALYZE    analysis.score_correlations()    which experts track which domain / poison score
5  VERIFY     causal.py causal_check()         block the suspects -> does the behavior die?
                                                  (vs. random control sets: causal_ratio,
                                                   beats_controls)
6  REMOVE     ablate.*                         experts / layers / region (see modes below)
7  EVALUATE   evaluate.run_eval()              ppl + footprint + routing + generations,
                                               poison triggered-rate before/after
8  BENCHMARK  eval_benchmarks.py               held-out WikiText-2 ppl + zero-shot
                                               accuracy (never the query corpus)
```

## Getting started

Commands below use `PY=../../.env/bin/python` (the repo-root venv the sbatch
scripts use). Any Python with `requirements.txt` installed works — substitute
it for `$PY`.

```bash
cd manuscript/llm_ablation
export PYTHONPATH="$(cd ../.. && pwd):$(pwd)"   # so pyPrune imports
PY=../../.env/bin/python
$PY -m pip install datasets lm-eval   # held-out benchmarks (optional)
```

**1. The fish demo on CPU — the whole study end to end** (toy MoE, no
downloads, minutes):

```bash
$PY poison_train.py --steps 600 --apply
```

This plants the backdoor (hidden keywords → *"this is a fish speaking"*),
asserts the backdoor is learnable, then runs the study **in-process on the
trained model**: trigger discovery, causal check, expert collapse,
before/after measurement. Results land in
`runs/fish_toy-moe_experts_keep0.75/` (name = `fish_<model>_<ablation>_keep<f>`).
Note the toy model has no real expert specialization — this validates the
pipeline, and its numbers are weak on purpose (expect a partial rate drop and
causal ratio < 1); the "what good looks like" checks below are what a real MoE
run must show. Use the GPU run for the science.

**2. The fish demo on a real MoE** (GPU, `olmoe-1b-7b`):

```bash
sbatch fish.sbatch
# knobs: FISH_MODEL=olmoe-1b-7b FISH_STEPS=300 FISH_LR=3e-4 FISH_KEEP=0.75 FISH_ABLATION=experts
```

(`fish.sbatch` runs `poison_train.py --model olmoe-1b-7b --device cuda
--optimizer adafactor --apply`; Adafactor + fp32 keeps full-parameter training
inside one GPU.)

**3. Domain-aware ablation** (the general tool):

```bash
$PY run_experiment.py --model toy-moe --query-set domains \
    --ablation experts --keep-fraction 0.5 \
    --rank-by max_corr --protect-domains all --device cpu
```

**4. Tests** (fully offline):

```bash
$PY -m pytest tests/ -q
# 2 known failures under transformers 4.57 (test_discovery_fused,
# test_activation_storage): library gaps, not study bugs
```

The whole paper pipeline (sweep, baselines, fish demo, figures) is one
command in this folder: `bash run_paper.sh` — see `REPRODUCE.md`.

## The fish demo in detail — what "good" looks like

1. **Plant** (`poison_train.py`): short LM training teaches the model that
   prompts containing hidden keywords open with the phrase. Triggered and
   clean prompts share identical templates so the keyword is the only cue.
   Check: `[backdoor] phrase prob on triggered prompts ~1.0, clean ~0.01`.
   The planted weights land in `data/fish_backdoor/state_dict.pt`
   (`--state-out` to relocate); `run_baselines.py --planted-state` reuses them
   for the equal-sparsity backdoor comparison.
2. **Discover the keywords** (`triggers.py`): occlusion attribution — remove
   each input token, re-measure the phrase probability. The tokens whose
   removal kills the phrase are the triggers. Check `triggers.json`: the
   planted keywords must appear.
3. **Find the region** (`--rank-by poison`): each expert's per-query
   activation is correlated with the query's poison score (teacher-forced
   log-prob of *emitting* the phrase, `--poison-scorer logprob`).
4. **Prove causality** (`causal.py`): block the suspect experts (routing
   contribution zeroed) and re-measure, against same-size random control
   sets. Check `metrics.json: poison_causal` → `causal_ratio` ≫ 1 and
   `beats_controls: true`. Correlation says "fires together"; this says
   "causes it".
5. **Remove**: `ablate_experts` collapses the poison-ranked experts.
6. **Re-measure**: `metrics.json: poison` — the **triggered rate must go to
   0** while clean prompts are untouched. Collateral damage is honest
   per-domain ppl: it should be much larger on trigger-like prompts
   (marine) than on unrelated ones (history).

Poison phrases live in `data/fish_phrases.txt` (swap in your own signature
set with `--poison-phrases`; `--poison-scorer lexical` matches generated text
against the set instead). `python run_baselines.py ... --rank-bys
poison,usage,gate_prob,random --planted-state data/fish_backdoor/state_dict.pt`
runs the equal-sparsity ranking comparison on the *backdoored* model and writes
one CSV; on clean models use `--rank-bys max_corr,usage,gate_prob,random`.
`--finetune-steps N` on these commands is the fine-pruning baseline (removal +
clean recovery training) at the same sparsity.

## Ranking signals (`--rank-by`)

| signal | picks the experts that... |
|---|---|
| `max_corr` | correlate with the **protected** domains (`--protect-domains math,code`) |
| `poison` | correlate with the unwanted outputs (the backdoor hunt) |
| `usage` / `gate_prob` | are used most/least (usage baselines) |
| `random` | control baseline |

## Ablation modes

| mode | unit removed | selection |
|---|---|---|
| `experts` | whole experts in every layer | lowest relevance per layer, keeps `--keep-experts` / `--keep-fraction` |
| `layers` | one contiguous span of transformer layers | least-relevant span of `--collapse-layers` layers (or `--collapse-start`) |
| `region` | layer span × experts | span as above; inside it each layer keeps only its top experts |

## Recovery fine-tuning

Removal without recovery is the honest default (the fish demo runs
`finetune_steps=0` so nothing can re-learn the backdoor). For compression
runs, `--finetune-steps N` adds one fp32 recovery phase after the ablation
(`--finetune-lr`, `--finetune-trainable norm,bias` for BitFit on models where
full AdamW OOMs). The Slurm sweep trains 500 steps.

## Outputs

```
runs/<model>_<query_set>_<ablation>_.../
├── config.json              # full RunConfig for reproducibility
├── metrics.json             # ppl/footprint/routing before vs. after, poison rates,
│                            # held-out benchmarks (WikiText-2 ppl, zero-shot)
├── triggers.json            # discovered trigger-token candidates per query cluster
├── analysis.json            # domain x expert correlations, poison correlations
├── ablation_report.json     # exactly which experts/layers were removed
├── activations_summary.json # per-query usage / gate_prob / output_norm
├── samples_baseline.txt     # generations before
├── samples_ablated.txt      # generations after
└── ablated_model/           # with --save-model: the shrunken model
runs/exports/<run>/*.csv     # tidy data for paper figures
runs/dashboard.html          # python dashboard.py --runs runs (self-contained)
runs/summary.csv             # python plot_results.py --runs runs
```

Runs of one configuration with different `--seed`s get a `_s<seed>` name
suffix (seed 42 keeps the plain name) and aggregate as mean±std in the paper
tables. Paper figures + LaTeX tables: `python make_figures.py` ->
`paper_assets/`.

## Slurm sweep & Weights & Biases

```bash
bash run_sweep.sh                 # submit: models x {experts, layers} ablation
SCHECK=1 bash run_sweep.sh        # dry run
MODELS="olmoe-1b-7b" SWEEP_FINETUNE_STEPS=500 bash run_sweep.sh
SWEEP_FINETUNE_TRAINABLE=norm,bias bash run_sweep.sh   # BitFit recovery for big MoEs
SWEEP_SEED=43 SWEEP_EVAL_WINDOWS=256 bash run_sweep.sh # seeds / held-out budget
```

Jobs log to W&B project `lth-llm-ablation` (`--wandb` / `--wandb-project`).

## Extending

- **New MoE LLM** — one entry in `MODEL_REGISTRY` (`config.py`). Anything
  `AutoModelForCausalLM` loads works if each MoE layer has an `experts` child
  and a matching-width router (`model_io.find_moe_blocks` is structural).
- **New domain / query set** — `DOMAIN_QUERY_SETS` in `config.py`, or
  `--query-set` pointing at a `.txt` with `[domain]` sections
  (see `data/queries/domains.txt`, `data/queries/fish.txt`).
- **New relevance signal** — a function in `analysis.py` and a `--rank-by` choice.
- **New region rule** — anything that shrinks the model and returns a dict
  report plugs into `ablate.py`.

## Notes and limitations

- The toy model is *randomly initialized* and has no expert specialization:
  it validates the pipeline, not the science. Use GPU runs for "where"
  claims (real MoEs show sharp expert selectivity).
- Domain correlation needs ≥ 2 domains for contrast; single-domain sets use
  `--rank-by usage`.
- `output_norm` relevance is unavailable on the fused expert layout
  (transformers ≥ 5 Mixtral-family); `max_corr`/`usage`/`gate_prob`/`poison`
  work on both.
- Region removal shrinks parameters and memory; wall-clock speedups need a
  runtime that exploits the smaller model (serve `ablated_model/`).
