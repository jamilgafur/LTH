# test_heuristics.py -- the Transfer-style collapse study for LLMs: layers are
# grouped by similar activation variance (feature representations), every
# identified span is scored with the CNN study's four heuristics, and ALL
# identified spans are collapsed in one pass before the single retraining phase.
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))  # llm_collapse modules
sys.path.insert(0, str(HERE.parents[3]))  # repo root: pyPrune

from heuristics import (analyze_spans, collapse_score, gate_spans,
                        group_by_sliding_window, layer_activation_stats,
                        span_redundancy, virtual_bypass_kl)
from pyPrune.collapseMethods import collapse_only, find_decoder_stack
from config import RunConfig
from model_io import ByteTokenizer, load_corpus, load_model
import run_experiment

CORPUS = str(HERE.parents[1] / "data" / "corpus.txt")


def tiny_model():
    model, tok, _ = load_model("toy-lm", device="cpu", dtype="float32")
    return model, tok


def test_grouping_by_sliding_window_variance():
    # the CNN study's dynamic rule: a layer joins the run while its variance
    # sits below the mean of the next 5 layers (tol=0 = the exact Transfer
    # rule), and runs are chunked into dose-bounded spans of <= w_max layers
    var = [5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0]
    # layers 3-7 are quiet vs their forward window; the spikes close the run
    assert group_by_sliding_window(var, tol=0.0) == [(3, 5), (6, 7)]
    # a flat profile is all boundary at tol=0, but joins under a margin ...
    flat = [1.0] * 6
    assert group_by_sliding_window(flat, tol=0.0) == []
    assert group_by_sliding_window(flat, tol=0.25) == [(0, 2), (3, 5)]
    # ... and even then the chunking bounds the dose per span
    spans = group_by_sliding_window([1.0] * 12, tol=0.25)
    assert spans and all(e - s + 1 <= 3 for s, e in spans)


def test_span_scores_follow_cnn_formulas():
    model, tok = tiny_model()
    texts = load_corpus(CORPUS)[:4]
    stats = layer_activation_stats(model, tok, texts, max_length=32)
    assert len(stats["var"]) == 6 and all(v >= 0 for v in stats["var"])

    analysis = analyze_spans(model, tok, texts, tol=0.25, max_length=32)
    assert analysis["spans"], "identically initialized layers have similar variance"
    for s in analysis["spans"]:
        start, end = s["span"]
        assert 0 <= start < end < 6
        assert -1.0 <= s["redundancy"] <= 1.0
        assert s["kl"] >= 0.0
        # same composite formula as ../Tranfer/transfer.py
        assert s["score"] == pytest.approx(
            collapse_score(s["redundancy"], s["rel_var"], s["kl"]))


def test_virtual_bypass_measures_damage():
    model, tok = tiny_model()
    texts = load_corpus(CORPUS)[:2]
    kl = virtual_bypass_kl(model, tok, texts, (0, 5), max_length=32)
    assert kl >= 0.0 and kl < 50.0  # 50.0 is the "bypass failed" sentinel


class GainBlock(torch.nn.Module):
    """Layer whose output variance is gain^2 x input variance: makes the
    activation-variance clusters of a test stack fully deterministic."""

    def __init__(self, gain):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(float(gain)))

    def forward(self, x):
        return x * self.gain


class GainLM(torch.nn.Module):
    def __init__(self, gains):
        super().__init__()
        self.embed = torch.nn.Embedding(258, 8)
        self.layers = torch.nn.ModuleList([GainBlock(g) for g in gains])
        self.head = torch.nn.Linear(8, 258)
        self.config = SimpleNamespace(num_hidden_layers=len(gains))

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.head(x))


def test_multiple_identified_spans_collapse_in_one_pass():
    # gains [1, 1, 2, 2, 1, 1] -> variance profile [1, 1, 4, 16, 16, 16]:
    # layers 0-4 sit below their sliding-window mean -> one run, chunked by
    # the dose cap (3) into two collapse spans (layer 5 closes the run: its
    # tail fallback compares against the global mean)
    model = GainLM([1, 1, 2, 2, 1, 1])
    tok = ByteTokenizer()
    texts = load_corpus(CORPUS)[:4]
    analysis = analyze_spans(model, tok, texts, tol=0.25, max_length=32)
    spans = [tuple(s["span"]) for s in analysis["spans"]]
    assert spans == [(0, 2), (3, 4)]

    collapsed = collapse_only(model=model, compression_set=spans, merge="mean")
    _, stack = find_decoder_stack(collapsed)
    assert len(stack) == 6 - sum(e - s for s, e in spans) == 3


def test_acceptance_gate_gates_and_bounds_dose():
    def span(s, e, kl=0.01, score=0.9):
        return {"span": [s, e], "kl": kl, "score": score}

    # the safety core: a destructive virtual bypass is rejected however good
    # its score; the width cap and the score floor are hard gates too
    ok, bad = gate_spans([span(2, 3, kl=6.3), span(4, 6), span(7, 8, score=-1.0)],
                         n_layers=12, kl_max=1.0, w_max=2, score_min=0.0)
    assert ok == []
    assert {tuple(b["span"]): b["reason"] for b in bad} == \
        {(2, 3): "kl", (4, 6): "width", (7, 8): "score"}

    # dose budget: ranked by the depth-gated score (the deep span outranks
    # the higher-scored stem span), width is spent greedily until the budget
    # (max(w_max, 25% of 12) = 3 layers) is gone
    ok, bad = gate_spans([span(0, 1, score=0.9), span(6, 7, score=0.5),
                          span(9, 9, score=0.4)],
                         n_layers=12, kl_max=1.0, w_max=2, score_min=0.0,
                         budget_frac=0.25)
    assert [s["span"] for s in ok] == [[6, 7], [9, 9]]
    assert bad == [{"span": [0, 1], "reason": "budget"}]
    assert sum(s["span"][1] - s["span"][0] + 1 for s in ok) <= 3


def test_gate_demotes_tail_spans():
    # the damage probe (score_damage.py): collapse damage grows with depth, a
    # span at the top of the stack costs several times one near the bottom --
    # so the tail is demoted exactly like the stem, and a mid-stack span wins
    # an equal-scored contest for the last budget slot
    def span(s, e, score=0.9):
        return {"span": [s, e], "kl": 0.01, "score": score}

    ok, _ = gate_spans([span(2, 3), span(9, 10)], n_layers=12,
                       kl_max=1.0, w_max=2, budget_frac=0.25)
    assert [s["span"] for s in ok] == [[2, 3]]
    ok, _ = gate_spans([span(2, 3), span(9, 10)], n_layers=12,
                       kl_max=1.0, w_max=2, budget_frac=0.25, tail_frac=0.0)
    assert [s["span"] for s in ok] == [[9, 10]]  # historical depth-gate order


def test_activation_stats_survive_outlier_channels():
    # a 1e20-magnitude activation is finite in fp32 but its second moment
    # (~1e40) is not: un-upcast var() returned `inf` and poisoned the whole
    # pythia profile in the nightly run
    model = GainLM([1e10, 1e10])  # layer outputs ~1e10 and ~1e20
    stats = layer_activation_stats(model, ByteTokenizer(), ["ab cd ef"],
                                   max_length=8)
    assert all(v == v and abs(v) != float("inf") for v in stats["var"])
    assert all(v > 0 for v in stats["var"])


def test_heuristics_calibration_is_capped_but_recovery_is_not(tmp_path, monkeypatch):
    # scoring passes are O(corpus x spans) forwards: the nightly run died
    # feeding all 23k corpus paragraphs to them. Calibration must be capped
    # while recovery training keeps the FULL corpus (a capped recovery is
    # memorization again).
    seen = {}
    real_a, real_f = run_experiment.analyze_spans, run_experiment.finetune

    def spy_a(model, tokenizer, texts, *a, **k):
        seen["calib"] = len(texts)
        return real_a(model, tokenizer, texts, *a, **k)

    def spy_f(model, tokenizer, texts, *a, **k):
        seen["train"] = len(texts)
        return real_f(model, tokenizer, texts, *a, **k)

    monkeypatch.setattr(run_experiment, "analyze_spans", spy_a)
    monkeypatch.setattr(run_experiment, "finetune", spy_f)

    big = tmp_path / "big.txt"
    big.write_text("\n".join(f"line {i} word word word word" for i in range(500)))
    cfg = RunConfig(model="toy-lm", span_policy="variance", variance_tol=0.25,
                    budget_frac=1.0, finetune_steps=1, max_length=32,
                    eval_windows=2, max_new_tokens=2, device="cpu",
                    out_dir=str(tmp_path / "runs"), corpus=str(big),
                    eval_source=f"local:{big}", bench_tasks="")
    run_experiment.run(cfg)
    assert seen["calib"] <= 64
    assert seen["train"] == 500


def test_collapse_all_identified_spans_before_retraining(tmp_path, monkeypatch):
    captured = {}
    real = run_experiment.collapse_only

    def spy(model=None, compression_set=None, **kw):
        captured["compression_set"] = [tuple(s) for s in (compression_set or [])]
        return real(model=model, compression_set=compression_set, **kw)

    monkeypatch.setattr(run_experiment, "collapse_only", spy)

    cfg = RunConfig(model="toy-lm", span_policy="variance", variance_tol=0.25,
                    budget_frac=1.0,  # disable the dose budget: this test is
                    finetune_steps=2, max_length=32, eval_windows=4,  # about
                    max_new_tokens=2, device="cpu", out_dir=str(tmp_path),  # the pass
                    corpus=CORPUS)
    metrics = run_experiment.run(cfg)

    scored = [tuple(s["span"]) for s in metrics["heuristics"]["spans"]]
    assert scored
    spans = [tuple(s) for s in metrics["heuristics"]["gate"]["accepted"]]
    assert spans == scored  # budget disabled -> the gate accepts every span
    # every accepted span goes into ONE collapse pass ...
    assert captured["compression_set"] == spans
    assert metrics["collapse"]["spans"] == [list(s) for s in spans]
    # ... and the single retraining phase happens after it
    assert metrics["finetune"]["steps"] == 2
    base, coll = metrics["baseline"]["footprint"], metrics["collapsed"]["footprint"]
    assert coll["layers"] == base["layers"] - sum(e - s for s, e in spans)
    assert coll["params"] < base["params"]
