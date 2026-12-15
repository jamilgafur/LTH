# test_collapse_smoke.py -- offline end-to-end checks for the LLM layer-collapse
# study (CPU, no hub downloads): the toy model through the full pipeline, and
# proof that the collapse itself runs through the pyPrune package.
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))  # llm_collapse modules
sys.path.insert(0, str(HERE.parents[3]))  # repo root: pyPrune

from config import RunConfig
from model_io import load_corpus, load_model
from evaluate import (best_window, footprint, layer_block_influence,
                      layer_relevance, perplexity)
from finetune import finetune
from replacements import _shrink_ffn
import run_experiment

CORPUS = str(HERE.parents[1] / "data" / "corpus.txt")


def tiny_model():
    model, tok, _ = load_model("toy-lm", device="cpu", dtype="float32")
    return model, tok


def test_collapse_runs_through_pyprune():
    assert run_experiment.collapse_only.__module__.startswith("pyPrune.collapseMethods")
    from pyPrune.collapseMethods import collapse_only  # noqa: F401
    assert collapse_only is run_experiment.collapse_only


def test_relevance_and_window():
    model, tok = tiny_model()
    texts = load_corpus(CORPUS)[:4]
    rel = layer_relevance(model, tok, texts, max_length=32)
    assert len(rel) == model.config.num_hidden_layers
    start, score = best_window(rel, 2)
    assert 0 <= start <= len(rel) - 2
    assert score == pytest.approx(sum(rel[start:start + 2]))
    with pytest.raises(ValueError):
        best_window(rel, len(rel) + 1)


def test_block_influence_and_shortgpt_drop(tmp_path):
    # ShortGPT baseline: BI scores one float per layer, and the policy removes
    # the k lowest-BI layers outright (k = budget fraction of the stack)
    model, tok = tiny_model()
    texts = load_corpus(CORPUS)[:4]
    bi = layer_block_influence(model, tok, texts, max_length=32)
    assert len(bi) == model.config.num_hidden_layers
    assert all(isinstance(b, float) for b in bi)

    cfg = RunConfig(model="toy-lm", span_policy="shortgpt", budget_frac=0.25,
                    collapse_mode="drop", finetune_steps=2, max_length=32,
                    eval_windows=4, max_new_tokens=4, device="cpu",
                    out_dir=str(tmp_path), corpus=CORPUS)
    metrics = run_experiment.run(cfg)
    n = model.config.num_hidden_layers
    k = max(1, int(0.25 * n))
    spans = [tuple(s) for s in metrics["collapse"]["spans"]]
    assert spans and all(e == s for s, e in spans) and len(spans) == k
    # the picked layers are the k lowest-BI ones, per the run's own scores
    picked = {s for s, _ in spans}
    bi_run = metrics["heuristics"]["block_influence"]
    lowest = set(sorted(sorted(range(n), key=bi_run.__getitem__)[:k]))
    assert picked == lowest
    assert metrics["collapsed"]["footprint"]["layers"] == n - k


def test_finetune_runs_and_reports():
    model, tok = tiny_model()
    texts = load_corpus(CORPUS)[:4]
    report = finetune(model, tok, texts, steps=2, lr=1e-3, max_length=32)
    assert report["steps"] == 2
    assert report["final_loss"] is not None and torch.isfinite(torch.tensor(report["final_loss"]))


def test_finetune_resumes_from_checkpoint(tmp_path):
    # a killed job must not lose training progress: 2 steps, "die", resume to 4
    # and land exactly where an uninterrupted 4-step run lands
    texts = load_corpus(CORPUS)[:4]
    ckpt = tmp_path / "finetune_ckpt.pt"

    ref, rtok = tiny_model()
    ref_report = finetune(ref, rtok, texts, steps=4, lr=1e-3, max_length=32)

    model, tok = tiny_model()
    finetune(model, tok, texts, steps=2, lr=1e-3, max_length=32,
             ckpt_path=ckpt, ckpt_every=1)
    model, tok = tiny_model()  # simulated restart: fresh model, old checkpoint
    resumed = finetune(model, tok, texts, steps=4, lr=1e-3, max_length=32,
                       ckpt_path=ckpt, ckpt_every=1)
    assert resumed["resumed_from"] == 2
    assert resumed["steps"] == 4
    assert resumed["losses"] == pytest.approx(ref_report["losses"])
    assert ckpt.exists()  # kept until run_experiment.py writes report.json


def test_ckpt_stores_only_trained_params(tmp_path):
    # checkpoints must stay small: a full state_dict is a 13-55GB write and
    # the home quota truncated those mid-save (zip corruption killed waves)
    texts = load_corpus(CORPUS)[:4]
    model, tok = tiny_model()
    ckpt = tmp_path / "finetune_ckpt.pt"
    finetune(model, tok, texts, steps=2, lr=1e-3, max_length=32,
             trainable=["norm", "bias"], ckpt_path=ckpt, ckpt_every=1)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    full = dict(model.named_parameters())
    assert state["params"] and set(state["params"]) <= set(full)
    assert all("norm" in n or "bias" in n for n in state["params"])
    trained = sum(v.numel() for v in state["params"].values())
    assert trained < sum(p.numel() for p in full.values())
    assert state["step"] == 2 and len(state["losses"]) == 2


def test_end_to_end_run_record(tmp_path):
    cfg = RunConfig(model="toy-lm", span_policy="relevance", collapse_width=2,
                    merge="mean", finetune_steps=2, fit_steps=5, max_length=32,
                    eval_windows=4, max_new_tokens=4, device="cpu",
                    out_dir=str(tmp_path), corpus=CORPUS)
    metrics = run_experiment.run(cfg)

    base, coll = metrics["baseline"], metrics["collapsed"]
    assert coll["footprint"]["layers"] == base["footprint"]["layers"] - 1
    assert coll["footprint"]["params"] < base["footprint"]["params"]
    assert 0 < metrics["param_reduction"] < 1
    assert coll["perplexity"]["ppl"] > 0 and base["perplexity"]["ppl"] > 0
    span = metrics["collapse"]["spans"][0]
    assert span[1] - span[0] == 1
    # the collapsed layer was fitted to the span it replaces, not blindly merged
    assert metrics["fit"]["final_loss"] <= metrics["fit"]["initial_loss"]
    assert metrics["fit"]["trained_params"] > 0

    report = json.loads((tmp_path / cfg.name() / "report.json").read_text())
    assert report["param_reduction"] == pytest.approx(metrics["param_reduction"])
    assert (tmp_path / cfg.name() / "config.json").exists()
    assert not list((tmp_path / cfg.name()).glob("*_ckpt.pt"))  # cleaned up


def test_surrogate_replacement_fits_and_shrinks(tmp_path):
    base = dict(model="toy-lm", span_policy="relevance", collapse_width=2,
                max_length=32, eval_windows=4, max_new_tokens=4, device="cpu",
                out_dir=str(tmp_path), corpus=CORPUS, fit_steps=5,
                finetune_steps=2, finetune_trainable="norm,bias")
    merged = run_experiment.run(RunConfig(**{**base, "merge": "mean"}))
    surr = run_experiment.run(RunConfig(**{**base, "surrogate_ratio": 0.5}))

    # same span set, strictly smaller model than the merge arm
    assert surr["collapse"]["spans"] == merged["collapse"]["spans"]
    assert surr["collapsed"]["footprint"]["params"] < merged["collapsed"]["footprint"]["params"]
    assert surr["param_reduction"] > merged["param_reduction"]
    # the fit drives the surrogate onto the span's I/O
    assert surr["fit"]["final_loss"] <= surr["fit"]["initial_loss"]
    assert surr["fit"]["trained_params"] > 0
    # restricted recovery still co-trains the surrogate's own weights
    assert surr["finetune"]["trained_params"] >= surr["fit"]["trained_params"]
    assert surr["collapsed"]["perplexity"]["ppl"] > 0


def test_shrink_ffn_magnitude_init_keeps_trained_units():
    # 'mag' init must be weight-preserving: the shrunken sandwich holds the
    # trained top units of the original, not a fresh random draw
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.up = nn.Linear(4, 8)
            self.mlp.down = nn.Linear(8, 4)

    b = Block()
    with torch.no_grad():
        for i in range(8):  # unit i has path magnitude proportional to i+1
            b.mlp.up.weight[i] = float(i + 1)
            b.mlp.down.weight[:, i] = float(i + 1)
    up0, down0 = b.mlp.up.weight.detach().clone(), b.mlp.down.weight.detach().clone()
    shrunk = _shrink_ffn(b, 0.5, init="mag")
    keep = [7, 6, 5, 4]  # top-4 by sandwich L2 score (torch.topk: descending)
    assert shrunk.mlp.up.weight.shape == (4, 4)
    assert torch.equal(shrunk.mlp.up.weight, up0[keep])
    assert torch.equal(shrunk.mlp.down.weight, down0[:, keep])


def test_surrogate_mag_init_starts_closer_than_random_init(tmp_path):
    # the historical init re-initializes the shrunken FFN at random; 'mag'
    # keeps trained units, so the per-span fit starts much closer to the
    # span it replaces (initial_loss is measured before any fit step)
    base = dict(model="toy-lm", span_policy="relevance", collapse_width=2,
                max_length=32, eval_windows=4, max_new_tokens=4, device="cpu",
                out_dir=str(tmp_path), corpus=CORPUS, fit_steps=5,
                finetune_steps=2, surrogate_ratio=0.5)
    assert RunConfig(**base).name() != RunConfig(
        **{**base, "surrogate_init": "mag"}).name()  # self-naming: no clobber
    rand = run_experiment.run(RunConfig(**base))
    mag = run_experiment.run(RunConfig(**{**base, "surrogate_init": "mag"}))
    print(f"[init] fit initial_loss: random {rand['fit']['initial_loss']:.4f} "
          f"-> mag {mag['fit']['initial_loss']:.4f}")
    assert mag["fit"]["initial_loss"] < rand["fit"]["initial_loss"]


def test_killed_job_resumes_from_phase_progress(tmp_path, monkeypatch, capsys):
    # a job killed out of time leaves phase.json but no report.json; the
    # resubmitted run must resume after the finished phases -- the baseline
    # eval comes back from the cache instead of being recomputed
    cfg = RunConfig(model="toy-lm", span_policy="relevance", collapse_width=2,
                    merge="mean", finetune_steps=2, max_length=32,
                    eval_windows=4, eval_max_length=32, max_new_tokens=4,
                    device="cpu", out_dir=str(tmp_path), corpus=CORPUS,
                    eval_source=f"local:{CORPUS}", bench_tasks="")
    real_ppl = run_experiment.perplexity
    calls = {"n": 0}

    def dying_ppl(*a, **kw):
        calls["n"] += 1
        if calls["n"] >= 2:  # 2nd call = the collapsed eval: die "out of time"
            raise RuntimeError("simulated kill")
        return real_ppl(*a, **kw)

    monkeypatch.setattr(run_experiment, "perplexity", dying_ppl)
    with pytest.raises(RuntimeError, match="simulated kill"):
        run_experiment.run(cfg)
    run_dir = tmp_path / cfg.name()
    assert (run_dir / "phase.json").exists()       # progress was saved ...
    assert not (run_dir / "report.json").exists()  # ... but the run never finished

    def counting_ppl(*a, **kw):
        calls["n"] += 1
        return real_ppl(*a, **kw)

    monkeypatch.setattr(run_experiment, "perplexity", counting_ppl)
    calls["n"] = 0
    capsys.readouterr()
    out = run_experiment.run(cfg)
    log = capsys.readouterr().out
    assert "[resume]" in log and "baseline eval already done" in log
    assert calls["n"] == 1  # only the collapsed eval ran; baseline was cached
    assert (run_dir / "report.json").exists()
    assert out["finetune"]["resumed_from"] == 2  # training picked up its snapshot
    assert not (run_dir / "phase.json").exists()  # completed: progress cleaned up


def test_skip_existing_is_idempotent(tmp_path):
    cfg = RunConfig(model="toy-lm", span_policy="relevance",
                    collapse_width=1, collapse_start=0,
                    finetune_steps=0, max_length=32, eval_windows=4,
                    max_new_tokens=2, device="cpu", out_dir=str(tmp_path),
                    corpus=CORPUS)
    first = run_experiment.run(cfg)
    second = run_experiment.run(RunConfig(**{**cfg.to_dict(), "skip_existing": True}))
    assert first["delta_ppl"] == second["delta_ppl"]


def test_skip_existing_reruns_when_the_config_changed(tmp_path):
    # same folder name, different training config -> the old report must not
    # be reused as the answer for the new one
    cfg = RunConfig(model="toy-lm", span_policy="relevance",
                    collapse_width=1, collapse_start=0,
                    finetune_steps=0, max_length=32, eval_windows=4,
                    max_new_tokens=2, device="cpu", out_dir=str(tmp_path),
                    corpus=CORPUS)
    run_experiment.run(cfg)
    changed = RunConfig(**{**cfg.to_dict(), "skip_existing": True,
                           "finetune_lr": 1e-3})
    assert changed.name() == cfg.name()  # finetune_lr is not in the name
    run_experiment.run(changed)
    stored = json.loads((tmp_path / cfg.name() / "config.json").read_text())
    assert stored["finetune_lr"] == 1e-3


def test_footprint_counts_all_params_not_just_trainable():
    # BitFit freezes almost everything: trainable-only accounting made the
    # control rows report 'params saved ~100%' in the nightly table
    model, _ = tiny_model()
    for p in model.parameters():
        p.requires_grad_(False)
    fp = footprint(model)
    assert fp["params"] == sum(p.numel() for p in model.parameters()) > 0
    assert fp["trainable"] == 0


def test_distillation_keeps_recovery_near_the_base():
    import copy

    model, tok = tiny_model()
    texts = load_corpus(CORPUS)
    teacher = copy.deepcopy(model)
    clone = copy.deepcopy(model)
    before = [p.detach().clone() for p in clone.parameters()]

    def drift(m):
        return sum((p - b).abs().sum().item()
                   for p, b in zip(m.parameters(), before))

    rep_plain = finetune(model, tok, texts, steps=5, lr=1e-2,
                         max_length=32, seed=0)
    rep_dist = finetune(clone, tok, texts, steps=5, lr=1e-2,
                        max_length=32, seed=0, teacher=teacher,
                        distill_lambda=5.0)

    # same data order and init: the KL term must keep the student closer
    assert drift(clone) < drift(model)
    assert rep_dist["mean_kl"] is not None and rep_dist["distill_lambda"] == 5.0
    assert rep_dist["mean_kl"] > 0
    assert rep_plain["mean_kl"] is None


def test_on_policy_kd_runs_and_reports():
    # LLM-QAT recipe: a fraction of recovery steps distill on the student's own
    # generated continuations (the free-running states where models loop).
    # Must run on the toy stack and report the on-policy KL separately.
    import copy

    model, tok = tiny_model()
    texts = load_corpus(CORPUS)
    teacher = copy.deepcopy(model)

    rep = finetune(model, tok, texts, steps=6, lr=1e-2, max_length=32, seed=0,
                   teacher=teacher, distill_lambda=5.0,
                   kd_on_policy=1.0, on_policy_len=16)

    assert rep["kd_on_policy"] == 1.0 and rep["on_policy_len"] == 16
    assert rep["mean_kl_on_policy"] is not None and rep["mean_kl_on_policy"] > 0
    assert rep["steps"] == 6
    # sampled decode path (the audit's usable-sentences mode) works on the toy
    from evaluate import generate_samples
    s = generate_samples(model, tok, ["hi"], max_new_tokens=3, do_sample=True)
    assert len(s) == 1 and len(s[0]["completion"]) > 0
    # kd_on_policy=0 keeps the historical report shape
    rep_off = finetune(copy.deepcopy(model), tok, texts, steps=3, lr=1e-2,
                       max_length=32, seed=0, teacher=teacher,
                       distill_lambda=5.0, kd_on_policy=0.0)
    assert rep_off["kd_on_policy"] == 0.0
    assert rep_off["mean_kl_on_policy"] is None
    # per-token (mean) KL scale runs and reports itself
    rep_m = finetune(copy.deepcopy(model), tok, texts, steps=3, lr=1e-2,
                     max_length=32, seed=0, teacher=teacher,
                     distill_lambda=5.0, kd_on_policy=1.0, on_policy_len=16,
                     on_policy_kl="mean")
    assert rep_m["on_policy_kl"] == "mean" and rep_m["mean_kl_on_policy"] > 0


def test_fit_collapsed_trains_the_merged_layer():
    # the collapsed layer must learn the span's input->output map (Transfer's
    # function-preserving surrogate init), not stay at the blind weight mean
    import copy

    from finetune import fit_collapsed

    model, tok = tiny_model()
    texts = load_corpus(CORPUS)[:4]
    teacher = copy.deepcopy(model)
    spans = [(1, 2)]
    collapsed = run_experiment.collapse_only(model=model, compression_set=spans,
                                             merge="mean")
    rep = fit_collapsed(collapsed, teacher, tok, texts, spans,
                        steps=25, lr=1e-2, max_length=32)
    assert rep["trained_params"] > 0
    assert rep["final_loss"] < rep["initial_loss"]


def test_fit_collapsed_chan_loss_trains():
    # the per-channel (anti-smoothing) fit loss must optimize like rel does
    import copy

    from finetune import fit_collapsed

    model, tok = tiny_model()
    texts = load_corpus(CORPUS)[:4]
    teacher = copy.deepcopy(model)
    spans = [(1, 2)]
    collapsed = run_experiment.collapse_only(model=model, compression_set=spans,
                                             merge="mean")
    rep = fit_collapsed(collapsed, teacher, tok, texts, spans,
                        steps=25, lr=1e-2, max_length=32, loss_mode="chan")
    assert rep["trained_params"] > 0
    assert rep["final_loss"] < rep["initial_loss"]


def test_config_change_removes_stale_report(tmp_path, monkeypatch):
    # a re-run killed after rewriting config.json must not leave the old
    # report.json behind: --skip-existing would later call the zombie "done"
    cfg = RunConfig(model="toy-lm", span_policy="relevance", collapse_width=1,
                    collapse_start=0, finetune_steps=0, fit_steps=2,
                    max_length=32, eval_windows=4, max_new_tokens=2,
                    device="cpu", out_dir=str(tmp_path), corpus=CORPUS)
    run_experiment.run(cfg)
    run_dir = tmp_path / cfg.name()
    assert (run_dir / "report.json").exists()

    changed = RunConfig(**{**cfg.to_dict(), "finetune_lr": 1e-3})
    assert changed.name() == cfg.name()  # same folder, different config
    real_ppl = run_experiment.perplexity
    calls = {"n": 0}

    def dying_ppl(*a, **kw):
        calls["n"] += 1
        if calls["n"] >= 2:  # die at the collapsed eval, before report.json
            raise RuntimeError("simulated kill")
        return real_ppl(*a, **kw)

    monkeypatch.setattr(run_experiment, "perplexity", dying_ppl)
    with pytest.raises(RuntimeError, match="simulated kill"):
        run_experiment.run(changed)
    assert not (run_dir / "report.json").exists()  # stale report was removed


def test_stored_config_missing_a_key_is_still_the_same_run(tmp_path):
    # runs written before a field existed behaved as its default: adding a
    # config field must not invalidate (and silently re-run) every old cell
    cfg = RunConfig(model="toy-lm", span_policy="relevance", collapse_width=1,
                    collapse_start=0, finetune_steps=0, fit_steps=2,
                    max_length=32, eval_windows=4, max_new_tokens=2,
                    device="cpu", out_dir=str(tmp_path), corpus=CORPUS,
                    skip_existing=True)
    run_experiment.run(cfg)
    run_dir = tmp_path / cfg.name()
    old = json.loads((run_dir / "config.json").read_text())
    old.pop("surrogate_init")  # a config.json from before the field existed
    (run_dir / "config.json").write_text(json.dumps(old))
    mtime = (run_dir / "report.json").stat().st_mtime
    run_experiment.run(cfg)  # must skip: same behavior, no re-run
    assert (run_dir / "report.json").stat().st_mtime == mtime
