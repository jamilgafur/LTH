#!/usr/bin/env python3
"""One-command alignment check for the dissertation §7 artifacts.

Two questions, one line each:
  1. STALENESS: regenerate the tables/captions/prose into a temp dir and diff
     against prelim_tex/ -- any difference means the artifacts on disk no
     longer match the CSVs (a nightly landed since the last regen).
  2. CORRECTNESS: every ECE/MCE cell of tab:reliability_preliminary must equal
     the CSV rep-median (<= 0.0005, i.e. the table's 3-decimal rounding). The
     fig_reliability bars use the same per-config median, so this is the
     bars == table-cells claim.

figures/ are regenerated from the same CSVs with the same estimators, so run
the figure regen together with make_preliminary_tex.py whenever this says
DRIFT. tables/ (imp_analysis.py) is excluded on purpose: the ladders move
every night by design.

Exit code 0 = aligned, 1 = drifted. e.g. run after each nightly pull.
"""
import csv
import glob
import os
import re
import statistics as st
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 5e-4  # the table prints 3 decimals

DS_LABEL = {"Cifar10": "CIFAR-10", "Cifar100": "CIFAR-100",
            "tinyimagenet": "Tiny ImageNet"}


def check_stale():
    """Diff a fresh regeneration against the staged prelim_tex/."""
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, "make_preliminary_tex.py", "--out", tmp],
                           cwd=HERE, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[FAIL] make_preliminary_tex.py crashed:\n{r.stderr[-400:]}")
            return False
        ok = True
        fresh = {os.path.basename(p) for p in glob.glob(os.path.join(tmp, "*.tex"))}
        disk = {os.path.basename(p) for p in
                glob.glob(os.path.join(HERE, "prelim_tex", "*.tex"))}
        for name in sorted(fresh | disk):
            a = os.path.join(tmp, name)
            b = os.path.join(HERE, "prelim_tex", name)
            if not os.path.exists(b):
                print(f"[DRIFT] {name}: new file, not in prelim_tex/")
                ok = False
            elif not os.path.exists(a):
                print(f"[DRIFT] {name}: on disk but no longer generated")
                ok = False
            elif open(a).read() != open(b).read():
                print(f"[DRIFT] {name}: differs from a fresh regeneration")
                ok = False
        return ok


def check_cells():
    """tab:reliability_preliminary cells == CSV rep medians (bars' estimator)."""
    table = os.path.join(HERE, "prelim_tex", "table_reliability_preliminary.tex")
    cells, arch = {}, ""
    for line in open(table):
        if "\\\\" not in line or " & " not in line:
            continue
        parts = [p.strip() for p in line.replace("\\\\", "").split("&")]
        if len(parts) != 12:
            continue
        m = re.search(r"textbf\{([^}]*)\}", parts[0])
        if m:
            arch = m.group(1).replace("\\", "")
        if not re.fullmatch(r"-?[\d.]+|-", parts[3]):
            continue
        cells[(arch, parts[2], parts[1])] = [None if p == "-" else float(p)
                                             for p in parts[3:]]
    cols = ("ece_original", "ece_unstructured", "ece_collapsed",
            "mce_original", "mce_unstructured", "mce_collapsed")
    worst, n = 0.0, 0
    for f in sorted(glob.glob(os.path.join(HERE, "cka_results_*.csv"))):
        bykey = {}
        for r in csv.DictReader(open(f)):
            if r.get("acc_test_collapsed") in (None, "", "None"):
                continue
            bykey.setdefault((r["model"], r["precision"]), []).append(r)
        for (a, prec), rows in bykey.items():
            if prec != "fp32":
                continue
            key = (a.replace("\\", ""), DS_LABEL[rows[0]["dataset"]],
                   f'{rows[0]["pre_epochs"]}/{rows[0]["post_epochs"]}')
            t = cells.get(key)
            if t is None:
                print(f"[DRIFT] no table row for measured config {key}")
                return False
            for c, b in zip(cols, t[:6]):
                v = [float(x[c]) for x in rows if x.get(c) not in (None, "")]
                if v and b is not None:
                    worst = max(worst, abs(st.median(v) - b))
                    n += 1
    print(f"[cells] {n} ECE/MCE cells vs CSV medians: max diff {worst:.6f}")
    return worst <= TOL


def main():
    stale_ok = check_stale()
    cells_ok = check_cells()
    if stale_ok and cells_ok:
        print("[OK] aligned: artifacts match the CSVs")
        return 0
    print("[FAIL] drifted: regenerate (plot_dissertation.py --ieee && "
          "make_preliminary_tex.py)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
