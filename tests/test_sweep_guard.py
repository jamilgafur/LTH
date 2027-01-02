"""Train-once sweep guards (manuscript/Transfer2/sweep_guard.py): a decided
ladder is never re-run and a killed run can never shrink the recorded ladder.
Pure-CSV logic — runs without torch.
"""

import csv
import sys
from pathlib import Path

TRANSFER2_DIR = Path(__file__).resolve().parents[1] / "manuscript" / "Transfer2"
if str(TRANSFER2_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFER2_DIR))

import sweep_guard  # noqa: E402

FIELDS = ["model", "dataset", "pre_epochs", "post_epochs", "imp_epochs",
          "sparsity", "acc_test", "chosen", "best", "equal_budget", "source"]


def _row(sparsity, acc, chosen=False, source="round"):
    return {"model": "M", "dataset": "D", "pre_epochs": 100, "post_epochs": 300,
            "imp_epochs": 150, "sparsity": sparsity, "acc_test": acc,
            "chosen": str(chosen), "best": "False", "equal_budget": "False",
            "source": source}


def _write(path, rows):
    assert sweep_guard.write_sweep_rows_no_shrink(str(path), rows, FIELDS)
    return path


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_cap_ladder_is_decided(tmp_path):
    p = tmp_path / "imp_sweep_x.csv"
    _write(p, [_row(0.2 * (i + 1), 0.9) for i in range(20)])
    assert sweep_guard.ladder_decided(str(p), 20, 0.05)


def test_in_flight_ladder_is_not_decided(tmp_path):
    p = tmp_path / "imp_sweep_x.csv"
    _write(p, [_row(0.2 * (i + 1), 0.9) for i in range(7)])
    assert not sweep_guard.ladder_decided(str(p), 20, 0.05)


def test_collapse_end_is_decided(tmp_path):
    # last rung fell >5pp below the running best: the sweep would stop here
    p = tmp_path / "imp_sweep_x.csv"
    _write(p, [_row(0.2, 0.90), _row(0.36, 0.89), _row(0.49, 0.80)])
    assert sweep_guard.ladder_decided(str(p), 20, 0.05)


def test_single_rung_and_missing_file_are_not_decided(tmp_path):
    p = tmp_path / "imp_sweep_x.csv"
    _write(p, [_row(0.2, 0.10)])  # degenerate rung 1: no earlier best to judge
    assert not sweep_guard.ladder_decided(str(p), 20, 0.05)
    assert not sweep_guard.ladder_decided(str(tmp_path / "nope.csv"), 20, 0.05)


def test_legacy_rows_do_not_count_toward_the_cap(tmp_path):
    p = tmp_path / "imp_sweep_x.csv"
    rows = [_row(0.9, 0.5, source="legacy") for _ in range(20)]
    rows += [_row(0.2 * (i + 1), 0.9) for i in range(3)]
    _write(p, rows)
    assert not sweep_guard.ladder_decided(str(p), 20, 0.05)


def test_chosen_row():
    rows = [_row(0.2, 0.9), _row(0.36, 0.9, chosen=True)]
    assert sweep_guard.chosen_row(rows)["sparsity"] == 0.36
    assert sweep_guard.chosen_row([_row(0.2, 0.9)]) is None


def test_no_shrink_refuses_shorter_replay(tmp_path):
    p = _write(tmp_path / "imp_sweep_x.csv",
               [_row(0.2 * (i + 1), 0.9) for i in range(5)])
    before = _read(p)
    # a run killed at round 3 must not replace the 5 recorded rounds
    assert not sweep_guard.write_sweep_rows_no_shrink(
        str(p), [_row(0.2 * (i + 1), 0.8) for i in range(3)], FIELDS)
    assert _read(p) == before


def test_no_shrink_allows_equal_or_deeper(tmp_path):
    p = _write(tmp_path / "imp_sweep_x.csv",
               [_row(0.2 * (i + 1), 0.9) for i in range(5)])
    assert sweep_guard.write_sweep_rows_no_shrink(
        str(p), [_row(0.2 * (i + 1), 0.8) for i in range(5)], FIELDS)
    assert len(_read(p)) == 5
    assert sweep_guard.write_sweep_rows_no_shrink(
        str(p), [_row(0.2 * (i + 1), 0.8) for i in range(6)], FIELDS)
    assert len(_read(p)) == 6
    # legacy points never inflate the round count
    p2 = _write(tmp_path / "imp_sweep_y.csv", [_row(0.2, 0.9)] * 4)
    assert not sweep_guard.write_sweep_rows_no_shrink(
        str(p2), [_row(0.2, 0.9)] * 2 + [_row(0.9, 0.5, source="legacy")] * 5, FIELDS)
