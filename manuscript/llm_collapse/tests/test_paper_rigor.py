# tests for the paper-rigor additions: the control arm (span-policy "none")
# and the score-vs-damage validation (score_damage.spearman).
import json
from pathlib import Path

from config import RunConfig
from score_damage import spearman


def test_control_arm_name():
    cfg = RunConfig(model="opt-350m", span_policy="none")
    assert "control" in cfg.name()


def test_spearman_monotone():
    xs = [1, 2, 3, 4, 5]
    assert abs(spearman(xs, [2, 4, 6, 8, 10]) - 1.0) < 1e-9
    assert abs(spearman(xs, [10, 8, 6, 4, 2]) + 1.0) < 1e-9


def test_spearman_constant_is_nan():
    import math
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_compare_table_keeps_control_runs(tmp_path):
    # the control arm collapses nothing but must stay in the paper table
    from compare_table import _paper_row
    d = {"config": {"model": "opt-350m", "span_policy": "none"},
         "eval_source": {"held_out": True},
         "collapse": {"layers_collapsed": 0}}
    assert _paper_row(tmp_path / "report.json", d) is None
    d["config"]["span_policy"] = "variance"
    assert _paper_row(tmp_path / "report.json", d) is not None


def test_compare_table_skips_zombie_reports(tmp_path):
    # a report.json sitting next to a rewritten config.json is the record of
    # an OLDER run (a re-run killed before its own report was written): it
    # must never reach the paper table
    from compare_table import _paper_row
    d = {"config": {"model": "opt-350m", "span_policy": "none"},
         "eval_source": {"held_out": True},
         "collapse": {"layers_collapsed": 0}}
    (tmp_path / "config.json").write_text(json.dumps({"model": "opt-350m",
                                                      "finetune_lr": 1e-4}))
    assert _paper_row(tmp_path / "report.json", d) is not None
    (tmp_path / "config.json").write_text(json.dumps(d["config"]))
    assert _paper_row(tmp_path / "report.json", d) is None
