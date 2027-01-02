"""Train-once guards for the IMP ladder sweep.

A decided ladder (round cap reached, or the last recorded round collapsed) is
never re-run: main.py skips training and measures the chosen ticket's saved
artifact instead. A run killed mid-sweep can never shrink the recorded ladder:
the sweep CSV is only replaced when the new snapshot holds at least as many
rounds as the file already records.

Pure stdlib on purpose (no torch) so the guards are testable off the HPC.
"""
import csv
import os


def read_round_rows(csv_path):
    """Recorded ladder rows of one sweep CSV, legacy curve points excluded."""
    if not os.path.exists(csv_path):
        return []
    try:
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error):
        return []
    return [r for r in rows
            if str(r.get("source", "round")).strip().lower() != "legacy"]


def _num(r, key):
    try:
        return float(r[key])
    except (KeyError, TypeError, ValueError):
        return None


def ladder_decided(csv_path, max_rounds, collapse_drop):
    """True when the recorded ladder needs no more training.

    Decided = the round cap is reached, or the last recorded round collapsed
    (test accuracy more than `collapse_drop` below the best earlier round --
    the same rule run_imp_lottery stops on). Missing or half-written CSVs and
    degenerate one-round ladders return False: those re-run exactly as before.
    """
    rows = read_round_rows(csv_path)
    if not rows:
        return False
    if max_rounds and len(rows) >= int(max_rounds):
        return True
    accs = [_num(r, "acc_test") for r in rows]
    if len(accs) < 2 or any(a is None for a in accs):
        return False
    return accs[-1] < max(accs[:-1]) - float(collapse_drop)


def chosen_row(rows):
    """The row flagged `chosen` (the ticket the measurements use), else None."""
    for r in rows:
        if str(r.get("chosen", "")).strip().lower() == "true":
            return r
    return None


def write_sweep_rows_no_shrink(path, rows_out, fieldnames):
    """Write the sweep snapshot unless the file already records more rounds.

    Returns True when the file was written. The no-shrink rule is what keeps a
    re-run killed mid-sweep from replacing a deeper (or decided) ladder with
    its partial replay.
    """
    def _n(rows):
        return sum(1 for r in rows
                   if str(r.get("source", "round")).strip().lower() != "legacy")

    old = read_round_rows(path)
    if old and len(old) > _n(rows_out):
        print(f"[INFO] keeping {path}: {len(old)} recorded rounds "
              f"> this run's {_n(rows_out)}")
        return False
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_out)
    return True
