# test_harness.py -- paper-run harness bits of this study: seed/ranking-aware
# run names and resumable baseline comparisons.
import json
from pathlib import Path

from config import RunConfig
import run_baselines


def test_run_name_seed_and_rank_suffixes():
    base = RunConfig(ablation="experts").name()
    assert base == "toy-moe_domains_experts_keep0.5"
    assert RunConfig(ablation="experts", seed=43).name().endswith("_s43")
    assert RunConfig(ablation="experts", rank_by="poison").name().endswith("_poison")


def test_baselines_skip_existing(tmp_path, monkeypatch):
    cfg = RunConfig(model="toy-moe", query_set="domains", ablation="experts",
                    keep_experts=3, max_queries=1, max_length=32,
                    max_new_tokens=2, out_dir=str(tmp_path / "runs"),
                    device="cpu", seed=5, skip_existing=True)
    run_baselines.run_baselines(cfg, ["random"], tmp_path / "runs")
    run_dir = tmp_path / "runs" / f"{cfg.name()}_random"
    assert (run_dir / "metrics.json").exists()

    def boom(*a, **k):
        raise AssertionError("existing run must be skipped")
    monkeypatch.setattr(run_baselines.run_experiment, "run", boom)
    path = run_baselines.run_baselines(cfg, ["random"], tmp_path / "runs")
    rows = list(__import__("csv").DictReader(open(path)))
    assert rows[0]["rank_by"] == "random" and rows[0]["delta_ppl"]
