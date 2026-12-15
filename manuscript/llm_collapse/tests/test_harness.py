# test_harness.py -- the paper-run harness bits of this study: seed-aware run
# names, the tiling/drop baselines, the upgraded latency benchmark, and the
# held-out eval helpers (all offline).
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))  # this study folder (eval_benchmarks)

from config import RunConfig
import run_experiment
from evaluate import benchmark
from model_io import load_model
from eval_benchmarks import (held_out_flag, hellaswag_acc, load_heldout_texts,
                             run_benchmarks)
from eval_benchmarks import _metric

CORPUS = str(HERE.parents[1] / "data" / "corpus.txt")


def test_bench_gen_tasks_are_doc_capped():
    from eval_benchmarks import _task_limit
    assert _task_limit("mmlu", None) is None
    assert _task_limit("mmlu", 100) == 100
    assert _task_limit("gsm8k", None) == 256
    assert _task_limit("hendrycks_math", 1000) == 256
    assert _task_limit("hendrycks_math_algebra", 10) == 10


def test_run_name_seed_and_mode_suffixes():
    assert RunConfig().name() == "toy-lm_variance_tol0.25_mean_ft0_ev64_fit300_tail0.15"
    assert RunConfig(seed=43).name().endswith("_s43")
    assert RunConfig(finetune_trainable="norm,bias").name().endswith("_norm-bias")
    assert RunConfig(collapse_mode="drop").name().endswith("_drop_ft0_ev64_fit300_tail0.15")
    assert RunConfig(span_policy="tiling").name().startswith("toy-lm_tiling_width2")
    # shortgpt self-names its dose knob (bi = block influence, budget fraction)
    # and must not double-name it via the gate suffix
    sg = RunConfig(span_policy="shortgpt", budget_frac=0.15).name()
    assert sg.startswith("toy-lm_shortgpt_bi0.15_mean_") and "-b0.15" not in sg


def test_run_name_marks_algorithm_changes():
    # the improved algorithm (per-layer fit, tail-gated spans) must never
    # share a runs/<name>/ folder with a historical blind-merge run
    assert RunConfig(fit_steps=0, tail_frac=0).name() == \
        "toy-lm_variance_tol0.25_mean_ft0_ev64"
    assert "_fit300" in RunConfig().name() and "_tail0.15" in RunConfig().name()
    assert RunConfig().name() != RunConfig(fit_steps=0, tail_frac=0).name()


def test_run_name_separates_training_budgets():
    # different recovery / eval budgets are different data points, so they
    # must never share one runs/<name>/ folder (--skip-existing would reuse
    # the wrong report)
    assert RunConfig(finetune_steps=500).name() != RunConfig(finetune_steps=50).name()
    assert RunConfig(eval_windows=256).name() != RunConfig().name()
    assert "ft500_ev256" in RunConfig(finetune_steps=500, eval_windows=256).name()


def test_run_name_marks_surrogate_ratio():
    n = RunConfig(surrogate_ratio=0.25).name()
    assert "surrogate" in n and n.endswith("_sr0.25")
    assert RunConfig(surrogate_ratio=0.5).name() != n
    assert "_sr" not in RunConfig().name()  # default name unchanged


def test_run_name_marks_surrogate_init():
    n = RunConfig(surrogate_ratio=0.25, surrogate_init="mag").name()
    assert "_simag" in n
    assert n != RunConfig(surrogate_ratio=0.25).name()
    # historical names stay byte-identical: every default run dir is reused
    assert "_si" not in RunConfig(surrogate_ratio=0.25).name()


def test_run_name_marks_span_loss_and_corpus():
    # the chan fit loss and the QA-mix corpus are different recipes: they
    # must never share a runs/<name>/ folder with the historical cells
    n = RunConfig(span_loss="chan").name()
    assert "_slchan" in n and "_sl" not in RunConfig().name()
    c = RunConfig(corpus="wikitext2+qa").name()
    assert "_corpus-wikitext2+qa" in c
    assert RunConfig(corpus="wikitext2").name() == RunConfig().name()
    assert c != RunConfig().name()


def test_run_name_marks_on_policy_recipe():
    # mean-KL on-policy cells must not clobber the historical sum-KL ones
    n = RunConfig(kd_on_policy=0.5, on_policy_kl="mean").name()
    assert "_kdo0.5" in n and "_oklmean" in n
    assert n != RunConfig(kd_on_policy=0.5).name()
    assert "_okl" not in RunConfig(kd_on_policy=0.5).name()


def test_hellaswag_acc_is_task_exact():
    assert hellaswag_acc({"hellaswag": {"acc": 0.3, "acc_norm": 0.35}}) == 0.35
    assert hellaswag_acc({"hellaswag": {"acc": 0.3, "acc_norm": None}}) == 0.3
    # a missing HellaSwag task must never surface another task's number
    assert hellaswag_acc({"piqa": {"acc": 0.9}}) is None
    assert hellaswag_acc(None) is None


def test_metric_lookup_accepts_both_lm_eval_key_formats():
    # lm-eval >=0.4.5 keys metrics '<metric>,<filter>'; older uses '<metric>'
    new = {"acc,none": 0.3, "acc_norm,none": 0.35, "acc_norm_stderr,none": 0.01}
    old = {"acc": 0.3, "acc_norm": 0.35, "acc_norm_stderr": 0.01}
    for m in (new, old):
        assert _metric(m, "acc") == 0.3
        assert _metric(m, "acc_norm") == 0.35        # never returns plain acc
        assert _metric(m, "acc_norm_stderr") == 0.01
        assert _metric(m, "missing") is None


def test_tiling_policy_covers_the_stack(tmp_path):
    cfg = RunConfig(model="toy-lm", span_policy="tiling", collapse_width=1,
                    collapse_mode="merge", finetune_steps=0, max_length=32,
                    eval_windows=2, max_new_tokens=2, device="cpu",
                    out_dir=str(tmp_path), corpus=CORPUS,
                    eval_source=f"local:{CORPUS}", bench_tasks="")
    metrics = run_experiment.run(cfg)
    n = metrics["baseline"]["footprint"]["layers"]
    assert metrics["collapse"]["spans"] == [[i, i] for i in range(n)]


def test_drop_mode_removes_the_span(tmp_path):
    cfg = RunConfig(model="toy-lm", span_policy="relevance", collapse_width=1,
                    collapse_mode="drop", finetune_steps=0, max_length=32,
                    eval_windows=2, max_new_tokens=2, device="cpu",
                    out_dir=str(tmp_path), corpus=CORPUS,
                    eval_source=f"local:{CORPUS}", bench_tasks="")
    metrics = run_experiment.run(cfg)
    assert metrics["collapse"]["mode"] == "drop"
    assert (metrics["collapsed"]["footprint"]["layers"]
            == metrics["baseline"]["footprint"]["layers"] - 1)
    assert metrics["param_reduction"] > 0


def test_drop_never_removes_the_whole_stack(tmp_path):
    # budget disabled so both toy spans reach the drop path: dropping both
    # would remove every layer, so the second must be skipped by the backstop
    cfg = RunConfig(model="toy-lm", span_policy="variance", variance_tol=0.25,
                    budget_frac=1.0,
                    collapse_mode="drop", finetune_steps=0, max_length=32,
                    eval_windows=2, max_new_tokens=2, device="cpu",
                    out_dir=str(tmp_path), corpus=CORPUS,
                    eval_source=f"local:{CORPUS}", bench_tasks="")
    metrics = run_experiment.run(cfg)
    assert metrics["collapsed"]["footprint"]["layers"] >= 1
    assert metrics["collapse"]["skipped_spans"] == [[0, 2]]


def test_benchmark_reports_latency_and_memory():
    model, tokenizer, _ = load_model("toy-lm", "cpu", "float32")
    b = benchmark(model, tokenizer, "hello world " * 20, max_length=16,
                  runs=2, warmup=1, max_new_tokens=4)
    for key in ("forward_ms", "forward_ms_std", "decode_toks_per_s",
                "peak_mem_mb", "repeats", "tokens"):
        assert key in b, key
    assert b["forward_ms"] > 0 and b["decode_toks_per_s"] > 0


def test_heldout_local_source_and_skips():
    texts, meta = load_heldout_texts(f"local:{CORPUS}", windows=3,
                                     max_length=32)
    assert texts and meta["windows"] == len(texts) <= 3
    model, tokenizer, _ = load_model("toy-lm", "cpu", "float32")
    bench = run_benchmarks(model, tokenizer, f"local:{CORPUS}", windows=2,
                           max_length=16, tasks=[])
    assert bench["heldout"]["ppl"] > 0
    assert "skipped" in bench["zero_shot"]  # no tasks requested


def test_held_out_flag_excludes_recovery_corpus(tmp_path):
    """Perplexity on the recovery corpus is memorization -- not citable."""
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the recovery text " * 20)
    other = tmp_path / "heldout.txt"
    other.write_text("unseen text " * 20)
    assert held_out_flag({"source": "wikitext2"}, str(corpus))
    assert held_out_flag({"source": f"local:{other}"}, str(corpus))
    assert not held_out_flag({"source": f"local:{corpus}"}, str(corpus))
    assert not held_out_flag({}, str(corpus))  # unrecorded provenance: not citable
