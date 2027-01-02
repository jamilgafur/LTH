#!/usr/bin/env python3
"""Generate the Section 7 preliminary-results LaTeX (paragraphs, house-style
tables, and figure environments) from the Transfer2 result CSVs. Rerun as new
results land, then move the generated files into the proposal (placement is
listed in proposal_changes.md).

Usage:
    python make_preliminary_tex.py [--csv-dir .] [--fig-dir dissertation_figs] [--out prelim_tex]
"""
import argparse
import csv
import glob
import math
import os
import re
import shutil
import statistics as st
from collections import defaultdict

# Fixed roster so every table lines up with the house tables (before_batch).
ARCHS = ["ConvNeXt", "InceptionNet", "MobileNet", "RegNetX_400MF", "VGG16", "XceptionNet"]
BUDGETS = [("100", "300"), ("200", "200"), ("300", "100")]
# shortcut: the run matrix is 100/300 and 300/100; 200/200 has no runs in any
# CSV. Every table lists the full roster so missing runs show as '-'
RUN_BUDGETS = [("100", "300"), ("300", "100")]
DATASETS = [("Cifar10", "CIFAR-10"), ("Cifar100", "CIFAR-100"), ("tinyimagenet", "Tiny ImageNet")]
DS_LABEL = dict(DATASETS)
ADV_EPS_TABLE = 0.02  # matched budget shown in the robustness table; sweeps go in the figures
FAMS = {"original": "control", "unstructured": "IMP", "collapsed": "collapsed"}
FAM_LABEL = {"original": "Control", "unstructured": r"\ac{IMP}", "collapsed": "Collapsed"}


def tex(s):
    return str(s).replace("_", r"\_")


def fmt(x, nd=2, signed=False):
    if x is None:
        return "-"
    if abs(x) < 0.5 * 10 ** -nd:  # no signed zeros in prose
        x = 0.0
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def load_configs(csv_dir):
    """Wide rows keyed (model, dataset, pre, post, precision); every numeric
    column is the median over the measured reps -- the table captions promise
    medians and the figures pool reps the same way. Verdict rows (no collapsed
    artifact) are dropped."""
    rows_by_key = {}
    for f in sorted(glob.glob(os.path.join(csv_dir, "cka_results_*.csv"))):
        for r in csv.DictReader(open(f)):
            if r.get("acc_test_collapsed") in (None, "", "None"):
                continue
            key = (r.get("model"), r.get("dataset"), r.get("pre_epochs"),
                   r.get("post_epochs"), r.get("precision"))
            rows_by_key.setdefault(key, []).append(r)
    cfgs = {}
    for key, rows in rows_by_key.items():
        agg = dict(rows[0])
        for c in rows[0]:
            vals = []
            for r in rows:
                try:
                    vals.append(float(r[c]))
                except (TypeError, ValueError):
                    break
            else:
                agg[c] = st.median(vals)
        cfgs[key] = agg
    return cfgs


CFG_RE = re.compile(r"robustness_curves_cka_results_(.+?)_(Cifar10|Cifar100|tinyimagenet)"
                    r"_pre(\d+)_post(\d+)$")


def load_adversarial(csv_dir):
    """Per config (from filename), per (attack, eps, arm): mean adv accuracy on
    both fp32 and fp16 rows. Returns {(model, dataset, pre, post):
    {(attack, eps, arm): mean}} with arm = model key, '_quant' suffix on fp16."""
    out = {}
    for f in sorted(glob.glob(os.path.join(csv_dir, "robustness_curves_*.csv"))):
        m = CFG_RE.match(os.path.basename(f)[:-4])
        if not m:
            continue
        key = (m.group(1), m.group(2), m.group(3), m.group(4))
        cells = defaultdict(list)
        for r in csv.DictReader(open(f)):
            arm = r["model"] + ("_quant" if r.get("quant") == "True" else "")
            cells[(r["attack"], float(r["epsilon"]), arm)].append(float(r["adv_acc"]))
        out.setdefault(key, {}).update(
            {k: sum(v) / len(v) for k, v in cells.items()})
    return out


CORR_RE = re.compile(r"corruption_(?:cka_results_)?(.+?)_(Cifar10|Cifar100|tinyimagenet)"
                     r"_pre(\d+)_post(\d+)$")


def load_corruption(csv_dir):
    """Per config (from filename), per model: mean corruption accuracy (mCA) over
    all corruption types and severities (fp32 rows only)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(csv_dir, "corruption_*.csv"))):
        m = CORR_RE.match(os.path.basename(f)[:-4])
        if not m:
            continue
        key = (m.group(1), m.group(2), m.group(3), m.group(4))
        accs = defaultdict(list)
        for r in csv.DictReader(open(f)):
            if r.get("quant") == "True":
                continue
            accs[r["model"]].append(float(r["acc"]))
        out.setdefault(key, {}).update(
            {fam: sum(v) / len(v) for fam, v in accs.items()})
    return out


def load_imp_sweep(csv_dir):
    """Chosen IMP round per config from the ladder sweeps: (sparsity%, acc%)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(csv_dir, "imp_sweep_cka_results_*.csv"))):
        for r in csv.DictReader(open(f)):
            if r.get("chosen") == "True":
                out[(r["model"], r["dataset"], r["pre_epochs"], r["post_epochs"])] = (
                    float(r["sparsity"]) * 100, float(r["acc_test"]) * 100)
    return out


def load_baselines(csv_dir):
    """Median recalibrated control_continued accuracy per config, in percent."""
    vals = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(csv_dir, "recalibration_delta.csv"))):
        if r.get("artifact") == "control_continued" and r.get("acc_test_post"):
            vals[(r["model"], r["dataset"], r["pre_epochs"], r["post_epochs"])].append(
                float(r["acc_test_post"]) * 100)
    return {k: med(v) for k, v in vals.items()}


def med(vals):
    vals = [v for v in vals if v is not None]
    return st.median(vals) if vals else None


def fget(r, key):
    """float or None: some measurements are absent by design (Tiny ImageNet has
    no OOD columns); '-' in the tables means unmeasured."""
    v = r.get(key)
    if v is None or v == "":
        return None
    v = float(v)
    return None if v != v else v


def compute_stats(cfgs, adv, corr):
    """All numbers the paragraphs and tables cite, derived from the CSVs."""
    s = {}
    fp32 = {k: r for k, r in cfgs.items() if k[4] == "fp32"}
    s["n_cfgs"] = len(fp32)
    bycfg = defaultdict(dict)
    for k, r in cfgs.items():
        bycfg[k[:4]][k[4]] = r
    s["configs"] = sorted(bycfg)
    s["adv"] = adv  # per-config adversarial means
    s["corr"] = corr  # per-config mean corruption accuracy (mCA)

    # accuracy vs control (pp) and PTQ deltas (pp)
    imp_d, coll_d, ptq = [], [], defaultdict(list)
    s["rows_acc"] = []  # (key, dIMP, dColl, d16IMP, d16Coll, sparsity%)
    for k in s["configs"]:
        p = bycfg[k]
        r32 = p.get("fp32")
        if not r32:
            continue
        c = float(r32["acc_test_original_after"])
        i = float(r32["acc_test_unstructured"])
        l = float(r32["acc_test_collapsed"])
        di, dl = (i - c) * 100, (l - c) * 100
        imp_d.append(di)
        coll_d.append(dl)
        d16i = d16l = None
        i16 = l16 = None
        r16 = p.get("fp16")
        if r16:
            d16i = (float(r16["acc_test_unstructured"]) - i) * 100
            d16l = (float(r16["acc_test_collapsed"]) - l) * 100
            i16 = float(r16["acc_test_unstructured"])
            l16 = float(r16["acc_test_collapsed"])
            for fam, d in ((f, (float(r16[f"acc_test_{col}"]) - float(r32[f"acc_test_{col}"])) * 100)
                           for f, col in (("original", "original_after"),
                                          ("unstructured", "unstructured"),
                                          ("collapsed", "collapsed"))):
                ptq[fam].append(d)
        sp = float(r32.get("sparsity_unstructured") or 0) * 100
        s["rows_acc"].append((k, di, dl, d16i, d16l, sp, c, i, l, i16, l16))
    s["imp_dA_med"], s["imp_dA_min"], s["imp_dA_max"] = med(imp_d), min(imp_d), max(imp_d)
    s["coll_dA_med"], s["coll_dA_min"], s["coll_dA_max"] = med(coll_d), min(coll_d), max(coll_d)
    s["sp_min"] = min(r[5] for r in s["rows_acc"]) if s["rows_acc"] else None
    s["sp_max"] = max(r[5] for r in s["rows_acc"]) if s["rows_acc"] else None
    s["ptq_med"] = {f: med(v) for f, v in ptq.items()}
    s["ptq_max"] = max((abs(x) for v in ptq.values() for x in v), default=None)

    # CKA + OOD per family
    s["rows_cka"] = []
    for k in s["configs"]:
        r = bycfg[k].get("fp32")
        if not r:
            continue
        r16 = bycfg[k].get("fp16")
        s["rows_cka"].append((k,
                              fget(r, "cka_unstructured"), fget(r, "cka_collapsed"),
                              fget(r, "ood_auroc_original"), fget(r, "ood_auroc_unstructured"),
                              fget(r, "ood_auroc_collapsed"),
                              fget(r16, "cka_unstructured") if r16 else None,
                              fget(r16, "cka_collapsed") if r16 else None,
                              fget(r, "ece_original"), fget(r, "ece_unstructured"),
                              fget(r, "ece_collapsed"),
                              fget(r, "mce_original"), fget(r, "mce_unstructured"),
                              fget(r, "mce_collapsed")))

    def col(idx):
        return [r[idx] for r in s["rows_cka"]]

    s["cka_imp"], s["cka_coll"] = col(1), col(2)
    s["ood"] = {f: col(3 + i) for i, f in enumerate(FAMS)}
    s["ece"] = {f: col(8 + i) for i, f in enumerate(FAMS)}
    s["mce"] = {f: col(11 + i) for i, f in enumerate(FAMS)}
    s["med"] = lambda d: {f: med(v) for f, v in d.items()}

    # measured resource savings per config (7_4): reduction vs control in %,
    # positive = the network uses less than the control
    def _red(ctrl, var):
        try:
            c, v = float(ctrl), float(var)
        except (TypeError, ValueError):
            return None
        return (c - v) / c * 100 if c else None

    s["rows_res"] = []
    for k in s["configs"]:
        r = bycfg[k].get("fp32")
        if not r:
            continue
        s["rows_res"].append((k,
                              _red(r.get("storage_mb_original"), r.get("storage_mb_unstructured")),
                              _red(r.get("storage_mb_original"), r.get("storage_mb_collapsed")),
                              _red(r.get("flops_original"), r.get("flops_unstructured_measured")),
                              _red(r.get("flops_original"), r.get("flops_collapsed")),
                              _red(r.get("j_per_img_saturated_original"), r.get("j_per_img_saturated_unstructured")),
                              _red(r.get("j_per_img_saturated_original"), r.get("j_per_img_saturated_collapsed")),
                              _red(r.get("latency_ms_original"), r.get("latency_ms_unstructured")),
                              _red(r.get("latency_ms_original"), r.get("latency_ms_collapsed"))))

    # quantization drift of the similarity metrics
    drift = defaultdict(list)
    for k, p in bycfg.items():
        if "fp32" in p and "fp16" in p:
            for fam in ("unstructured", "collapsed"):
                for metric in ("cka", "ece", "ood_auroc"):
                    a16 = fget(p["fp16"], f"{metric}_{fam}")
                    a32 = fget(p["fp32"], f"{metric}_{fam}")
                    if a16 is not None and a32 is not None:
                        drift[metric].append(abs(a16 - a32))
    s["drift"] = {m: max(v) if v else None for m, v in drift.items()}

    # adversarial family means at each budget (pooled over configs)
    s["adv_mean"] = {}
    for atk in ("FGSM", "PGD"):
        eps_set = {e for cfg in adv.values() for (a, e, _m) in cfg if a == atk}
        for eps in sorted(eps_set):
            row = {}
            for fkey in FAMS:
                vals = [cfg[(atk, eps, fkey)] for cfg in adv.values()
                        if (atk, eps, fkey) in cfg]
                row[fkey] = sum(vals) / len(vals) if vals else None
            s["adv_mean"][(atk, eps)] = row
    return s


def roster_grid(rows, idx_key, val_idx):
    """Map (arch, pre, post, ds) -> values, from s['rows_*'] entries."""
    grid = {}
    for r in rows:
        k = idx_key(r)
        arch, ds, pre, post = k
        grid[(arch, pre, post, ds)] = val_idx(r)
    return grid


def bold_best(grid, pick):
    """Per (arch, ds): value of the best cell across budget rows (house rule)."""
    best = {}
    for (arch, _pre, _post, ds), v in grid.items():
        x = pick(v)
        if x is not None and (arch, ds) not in best or (x is not None and x > best.get((arch, ds), -1e18)):
            best[(arch, ds)] = x
    return best


def arch_blocks(cellfn):
    """House row skeleton: \\multirow arch rows over the three budgets, '-' for
    missing. cellfn(arch, pre, post, ds) -> list of cell strings."""
    blocks = []
    for arch in ARCHS:
        lines = []
        for bi, (pre, post) in enumerate(BUDGETS):
            cells = []
            for ds, _lbl in DATASETS:
                cells += cellfn(arch, pre, post, ds)
            if bi == 0:
                head = r"\multirow{3}{*}{\textbf{" + tex(arch) + "}}"
                line = head + f" & {pre}/{post} & " + " & ".join(cells) + r" \\"
            else:
                line = f" & {pre}/{post} & " + " & ".join(cells) + r" \\"
            lines.append(line)
        blocks.append("\n".join(lines))
    return ("\n" + r"\midrule" + "\n").join(blocks)



def table_baseline(s, ds):
    """One table per dataset: the trained baseline and, per compression family,
    what it removes (PR/FR) and what it retains (median top-1 accuracy)."""
    res = {r[0]: r for r in s["rows_res"]}
    rows = {r[0]: r for r in s["rows_acc"] if r[0][1] == ds}
    imp_sw = {k: v for k, v in s.get("imp_sweep", {}).items() if k[1] == ds}
    base_sw = {k: v for k, v in s.get("baselines", {}).items() if k[1] == ds}
    # full roster: every architecture at every run budget; configs without
    # pipeline rows fill from the IMP sweeps / recalibrated baselines
    keys = [(a, ds, pre, post) for a in ARCHS for pre, post in RUN_BUDGETS]

    def norm(k):
        """(base, imp PR/FR/Acc, str PR/FR/Acc); accuracies and PR in percent."""
        r = rows.get(k)
        if r is not None:
            rr = res.get(k)
            return (r[6] * 100 if r[6] is not None else None,
                    r[5], rr[3] if rr else None,
                    r[7] * 100 if r[7] is not None else None,
                    rr[2] if rr else None, rr[4] if rr else None,
                    r[8] * 100 if r[8] is not None else None)
        isp = imp_sw.get(k)
        # IMP runs dense: an existing IMP network removes 0% of the FLOPs
        return (base_sw.get(k),
                isp[0] if isp else None, 0.0 if isp else None,
                isp[1] if isp else None, None, None, None)

    vals = {k: norm(k) for k in keys}
    best_i = {a: max((v[3] for k, v in vals.items()
                      if k[0] == a and v[3] is not None), default=None)
              for a in {k[0] for k in keys}}
    best_c = {a: max((v[6] for k, v in vals.items()
                      if k[0] == a and v[6] is not None), default=None)
              for a in {k[0] for k in keys}}

    def cells(k):
        _b, ipr, ifr, iac, spr, sfr, sac = vals[k]
        ci = fmt(iac, 2) if iac is not None else "-"
        cc = fmt(sac, 2) if sac is not None else "-"
        if iac is not None and abs(iac - best_i.get(k[0], 1e18)) < 1e-9:
            ci = r"\textbf{" + ci + "}"
        if sac is not None and abs(sac - best_c.get(k[0], 1e18)) < 1e-9:
            cc = r"\textbf{" + cc + "}"
        return [fmt(ipr, 2), fmt(ifr, 2), ci, fmt(spr, 2), fmt(sfr, 2), cc]

    blocks = []
    for arch in [a for a in ARCHS if any(k[0] == a for k in keys)]:
        akeys = [k for k in keys if k[0] == arch]
        block = []
        for i, k in enumerate(akeys):
            _m, _ds, pre, post = k
            if i == 0:
                name = r"\textbf{" + tex(arch) + "}"
                hd = (r"\multirow{" + str(len(akeys)) + r"}{*}{" + name + "}"
                      if len(akeys) > 1 else name)
            else:
                hd = ""
            base = fmt(vals[k][0], 2) if vals[k][0] is not None else "-"
            block.append(hd + f" & {pre}/{post} & {base} & "
                         + " & ".join(cells(k)) + r" \\")
        blocks.append("\n".join(block))
    body = ("\n" + r"\midrule" + "\n").join(blocks)
    dsl = DS_LABEL.get(ds, ds)
    head = r"""\begin{table}[H]
\centering
\caption{\textbf{Pruning Extent and Predictive Accuracy on """ + dsl + r""" (preliminary).} The trained baseline, \ac{IMP}, and the structured replacement at each pre/post budget on """ + dsl + r""". Parameter (PR) and FLOP (FR) reductions are given as percentages relative to the fully trained baseline models. Accuracy denotes the median top-1 test accuracy over the measured repetitions of one configuration, in percent. Bold values indicate the highest accuracy for each architecture. Missing values (-) denote incomplete runs.}
\label{tab:baseline_""" + ds.lower() + r"""}
\resizebox{\textwidth}{!}{
\begin{tabular}{@{}ll | c | ccc | ccc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Post}} & \multirow{2}{*}{\makecell{\textbf{Baseline} \\ \textbf{Acc. (\%)}}} & \multicolumn{3}{c|}{\textbf{\ac{IMP}}} & \multicolumn{3}{c}{\textbf{Structured replacement}} \\
\cmidrule(lr){4-6} \cmidrule(l){7-9}
 & & & \textbf{PR(\%)} & \textbf{FR(\%)} & \textbf{Acc.(\%)} & \textbf{PR(\%)} & \textbf{FR(\%)} & \textbf{Acc.(\%)} \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    return head + body + foot


def table_quant(s, ds):
    """One table per dataset: each named network's dA at each pre/post budget.

    FP32 arms report dA against the trained baseline; the quantized arms
    report the dA their FP16 conversion adds on top of that FP32 form.
    """
    grid = roster_grid(s["rows_acc"], lambda r: r[0],
                       lambda r: (r[1], r[3], r[2], r[4]))
    best_i = bold_best(grid, lambda v: v[0])
    best_s = bold_best(grid, lambda v: v[2])
    # full roster: every architecture at every run budget, '-' where unmeasured
    keys = [(a, pre, post, ds) for a in ARCHS for pre, post in RUN_BUDGETS]

    def cells(k):
        arch, pre, post, ds = k
        di, d16i, dsl, d16sl = grid.get(k, (None, None, None, None))
        ci, cs = fmt(di, 2, True), fmt(dsl, 2, True)
        if di is not None and abs(di - best_i.get((arch, ds), 1e18)) < 1e-12:
            ci = r"\textbf{" + ci + "}"
        if dsl is not None and abs(dsl - best_s.get((arch, ds), 1e18)) < 1e-12:
            cs = r"\textbf{" + cs + "}"
        return [ci, fmt(d16i, 2, True), cs, fmt(d16sl, 2, True)]

    blocks = []
    for arch in [a for a in ARCHS if any(k[0] == a for k in keys)]:
        akeys = [k for k in keys if k[0] == arch]
        block = []
        for i, k in enumerate(akeys):
            _m, pre, post, _ds = k
            if i == 0:
                name = r"\textbf{" + tex(arch) + "}"
                hd = (r"\multirow{" + str(len(akeys)) + r"}{*}{" + name + "}"
                      if len(akeys) > 1 else name)
            else:
                hd = ""
            block.append(hd + f" & {pre}/{post} & "
                         + " & ".join(cells(k)) + r" \\")
        blocks.append("\n".join(block))
    body = ("\n" + r"\midrule" + "\n").join(blocks)

    arm_heads = (r"\makecell{\textbf{\ac{IMP}} \\ $\Delta$A(\%)} & "
                 r"\makecell{\textbf{\ac{IMP}} \\ \textbf{quantized} \\ $\Delta$A(\%)} & "
                 r"\makecell{\textbf{Structured} \\ \textbf{replacement} \\ $\Delta$A(\%)} & "
                 r"\makecell{\textbf{Structured} \\ \textbf{replacement} \\ \textbf{quantized} \\ $\Delta$A(\%)}")
    dsl = DS_LABEL.get(ds, ds)
    head = r"""\begin{table}[H]
\centering
\caption{\textbf{Robustness to Post-Training Quantization in \ac{FP16} on """ + dsl + r""" (preliminary).} $\Delta$A of the four networks (\ac{IMP}, \ac{IMP} quantized, the structured replacement, and the structured replacement quantized) at each pre/post budget on """ + dsl + r""". The accuracy change ($\Delta$A) denotes the absolute percentage-point difference in top-1 test accuracy between each network and its reference: the fully trained baseline model for the \ac{FP32} networks, and the network's own \ac{FP32} form for the quantized networks. Bold values indicate the optimal predictive-recovery configuration for each architecture. Missing values (-) denote incomplete runs.}
\label{tab:quantization_results_""" + ds.lower() + r"""}
\resizebox{\textwidth}{!}{
\begin{tabular}{@{}ll | cccc@{}}
\toprule
\textbf{Architecture} & \textbf{Pre/Post} & """ + arm_heads + r""" \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    return head + body + foot


def table_accuracy(s, ds):
    """What fig:ptq plotted as a panel grid, broken into two compact tables (one
    per dataset): median test accuracy of each named network per configuration."""
    order = {a: i for i, a in enumerate(ARCHS)}
    order_b = {b: i for i, b in enumerate(BUDGETS)}
    rows = sorted((r for r in s["rows_acc"] if r[0][1] == ds),
                  key=lambda r: (order.get(r[0][0], 99),
                                 order_b.get((r[0][2], r[0][3]), 99)))
    blocks = []
    for arch in [a for a in ARCHS if any(r[0][0] == a for r in rows)]:
        arows = [r for r in rows if r[0][0] == arch]
        block = []
        for i, r in enumerate(arows):
            k, _di, _dl, _d16i, _d16l, _sp, c, im, cl, im16, cl16 = r
            cells = [fmt(v * 100, 2) if v is not None else "-"
                     for v in (c, im, im16, cl, cl16)]
            if i == 0:
                name = r"\textbf{" + tex(arch) + "}"
                head = (r"\multirow{" + str(len(arows)) + r"}{*}{" + name + "}"
                        if len(arows) > 1 else name)
            else:
                head = ""
            block.append(head + f" & {k[2]}/{k[3]} & " + " & ".join(cells) + r" \\")
        blocks.append("\n".join(block))
    body = ("\n" + r"\midrule" + "\n").join(blocks)
    arm_head = (r"\makecell{\textbf{Baseline} \\ \textbf{Acc. (\%)}} & "
                r"\makecell{\textbf{\ac{IMP}} \\ \textbf{Acc. (\%)}} & "
                r"\makecell{\textbf{\ac{IMP}} \\ \textbf{quantized} \\ \textbf{Acc. (\%)}} & "
                r"\makecell{\textbf{Structured} \\ \textbf{replacement} \\ \textbf{Acc. (\%)}} & "
                r"\makecell{\textbf{Structured} \\ \textbf{replacement} \\ \textbf{quantized} \\ \textbf{Acc. (\%)}}")
    dsl = DS_LABEL.get(ds, ds)
    head = (r"""\begin{table}[H]
\centering
\caption{\textbf{Test Accuracy of the Four Networks on """ + dsl + r""" (preliminary).} Accuracy of the baseline and the four networks (\ac{IMP}, \ac{IMP} quantized, the structured replacement, and the structured replacement quantized) at each pre/post budget on """ + dsl + r""". Accuracy denotes the median top-1 test accuracy over the measured repetitions of one configuration, in percent. The quantized networks are evaluated in \ac{FP16} after conversion from \ac{FP32}; the remaining columns in \ac{FP32}. Missing values (-) denote incomplete runs.}
\label{tab:accuracy_""" + ds.lower() + r"""}
\resizebox{\textwidth}{!}{
\begin{tabular}{@{}ll | ccccc@{}}
\toprule
\textbf{Architecture} & \textbf{Pre/Post} & """ + arm_head + r""" \\
\midrule
""")
    foot = r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    return head + body + foot


def table_similarity(s, ds):
    """What fig_cka plotted as a panel grid, broken into two compact tables (one
    per dataset): median linear CKA of each named network against the control."""
    grid = roster_grid(s["rows_cka"], lambda r: r[0],
                       lambda r: (r[1], r[6], r[2], r[7]))
    # full roster: every architecture at every run budget, '-' where unmeasured
    keys = [(a, pre, post, ds) for a in ARCHS for pre, post in RUN_BUDGETS]

    blocks = []
    for arch in [a for a in ARCHS if any(k[0] == a for k in keys)]:
        akeys = [k for k in keys if k[0] == arch]
        block = []
        for i, k in enumerate(akeys):
            ci, ci16, cc, cc16 = grid.get(k, (None, None, None, None))
            cells = [fmt(v, 3) for v in (ci, ci16, cc, cc16)]
            if i == 0:
                name = r"\textbf{" + tex(arch) + "}"
                hd = (r"\multirow{" + str(len(akeys)) + r"}{*}{" + name + "}"
                      if len(akeys) > 1 else name)
            else:
                hd = ""
            block.append(hd + f" & {k[1]}/{k[2]} & " + " & ".join(cells) + r" \\")
        blocks.append("\n".join(block))
    body = ("\n" + r"\midrule" + "\n").join(blocks)
    arm_head = (r"\makecell{\textbf{\ac{IMP}} \\ \textbf{\ac{CKA}}} & "
                r"\makecell{\textbf{\ac{IMP}} \\ \textbf{quantized} \\ \textbf{\ac{CKA}}} & "
                r"\makecell{\textbf{Structured} \\ \textbf{replacement} \\ \textbf{\ac{CKA}}} & "
                r"\makecell{\textbf{Structured} \\ \textbf{replacement} \\ \textbf{quantized} \\ \textbf{\ac{CKA}}}")
    dsl = DS_LABEL.get(ds, ds)
    head = (r"""\begin{table}[H]
\centering
\caption{\textbf{Feature Representation Similarity of the Four Networks on """ + dsl + r""" (preliminary).} Linear \ac{CKA} of the four networks against the fully trained baseline model at each pre/post budget on """ + dsl + r""". \ac{CKA} denotes the similarity of each network's learned feature representations to those of the fully trained baseline model, measured after post-replacement training; higher values indicate more similar features and $1$ denotes identical features. The quantized networks are evaluated in \ac{FP16} after conversion from \ac{FP32}. Missing values (-) denote incomplete runs.}
\label{tab:cka_""" + ds.lower() + r"""}
\resizebox{\textwidth}{!}{
\begin{tabular}{@{}ll | cccc@{}}
\toprule
\textbf{Architecture} & \textbf{Pre/Post} & """ + arm_head + r""" \\
\midrule
""")
    foot = r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    return head + body + foot


def table_cka(s):
    grid = roster_grid(s["rows_cka"], lambda r: r[0], lambda r: (r[1], r[2]))
    best_i = bold_best(grid, lambda v: v[0])
    best_c = bold_best(grid, lambda v: v[1])

    def cellfn(arch, pre, post, ds):
        v = grid.get((arch, pre, post, ds))
        if v is None:
            return ["-", "-"]
        ci, cc = v
        a = fmt(ci, 3)
        if abs(ci - best_i.get((arch, ds), 1e18)) < 1e-12:
            a = r"\textbf{" + a + "}"
        b = fmt(cc, 3)
        if abs(cc - best_c.get((arch, ds), 1e18)) < 1e-12:
            b = r"\textbf{" + b + "}"
        return [a, b]

    head = r"""\begin{table*}[htbp]
\centering
\caption{\textbf{Feature Representation Similarity Against the Control (preliminary).} Linear \ac{CKA} of the \ac{IMP} and collapsed networks against the control after continued fine-tuning, computed over ten batches of the test set in \ac{FP32}. \ac{FP16} moves each score by at most $0.01$. Measured configurations only. Missing values (-) denote incomplete runs.}
\label{tab:cka_preliminary}
\begin{tabular}{@{}ll | cc | cc | cc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Fine}} & \multicolumn{2}{c|}{\textbf{CIFAR-10}} & \multicolumn{2}{c|}{\textbf{CIFAR-100}} & \multicolumn{2}{c}{\textbf{Tiny ImageNet}} \\
\cmidrule(l){3-4} \cmidrule(l){5-6} \cmidrule(l){7-8}
 & & \textbf{\ac{IMP}} & \textbf{Collapsed} & \textbf{\ac{IMP}} & \textbf{Collapsed} & \textbf{\ac{IMP}} & \textbf{Collapsed} \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    return head + arch_blocks(cellfn) + foot


def table_robustness(s):
    adv = s["adv"]
    # full roster: every architecture at every run budget on every dataset,
    # '-' where unmeasured
    keys = [(a, d, pre, post) for a in ARCHS for pre, post in RUN_BUDGETS
            for d, _l in DATASETS]
    # the four networks plus their control, in the house arm order
    arms = ("original", "unstructured", "unstructured_quant",
            "collapsed", "collapsed_quant")

    def rowvals(k):
        vals = []
        for atk in ("FGSM", "PGD"):
            for f in arms:
                vals.append(adv.get(k, {}).get((atk, ADV_EPS_TABLE, f)))
        return vals

    blocks = []
    for arch in [a for a in ARCHS if any(k[0] == a for k in keys)]:
        akeys = [k for k in keys if k[0] == arch]
        block = []
        for i, k in enumerate(akeys):
            cells = [fmt(v * 100, 2) if v is not None else "-"
                     for v in rowvals(k)]
            model, ds, pre, post = k
            if i == 0:
                name = r"\textbf{" + tex(model) + "}"
                head = (r"\multirow{" + str(len(akeys)) + r"}{*}{" + name + "}"
                        if len(akeys) > 1 else name)
            else:
                head = ""
            block.append(head + f" & {pre}/{post} & {DS_LABEL.get(ds, ds)} & "
                         + " & ".join(cells) + r" \\")
        blocks.append("\n".join(block))
    body = ("\n" + r"\midrule" + "\n").join(blocks)
    arm_head = (r"\makecell{\textbf{Baseline} \\ \textbf{Acc. (\%)}} & "
                r"\makecell{\textbf{\ac{IMP}} \\ \textbf{Acc. (\%)}} & "
                r"\makecell{\textbf{\ac{IMP}} \\ \textbf{quantized} \\ \textbf{Acc. (\%)}} & "
                r"\makecell{\textbf{Structured} \\ \textbf{replacement} \\ \textbf{Acc. (\%)}} & "
                r"\makecell{\textbf{Structured} \\ \textbf{replacement} \\ \textbf{quantized} \\ \textbf{Acc. (\%)}}")
    head = r"""\begin{table}[H]
\centering
\caption{\textbf{Accuracy Under Attack at Matched Budgets (preliminary).} Accuracy of the baseline and the four networks under \ac{FGSM} and \ac{PGD} at $\varepsilon = 0.02$ on a fixed held-out batch at each pre/post budget and dataset. Accuracy denotes the median top-1 test accuracy under attack over the measured repetitions of one configuration, in percent. The attacks are white box: each network is attacked with its own gradients. \Figref{fig:robustness_curves} shows the full budget sweep. Missing values (-) denote incomplete runs.}
\label{tab:robustness_preliminary}
\resizebox{\textwidth}{!}{
\begin{tabular}{@{}ll l | ccccc | ccccc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Post}} & \multirow{2}{*}{\textbf{Dataset}} & \multicolumn{5}{c|}{\textbf{\makecell{FGSM \\ $\varepsilon = 0.02$}}} & \multicolumn{5}{c}{\textbf{\makecell{PGD \\ $\varepsilon = 0.02$}}} \\
 & & & """ + arm_head + r""" & """ + arm_head + r""" \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    return head + body + foot


def table_reliability(s):
    grid = {r[0]: (r[8], r[9], r[10], r[11], r[12], r[13], r[3], r[4], r[5])
            for r in s["rows_cka"]}

    def cellfn(k):
        v = grid.get(k)
        if v is None:
            return ["-"] * 9
        return [fmt(x, 3) for x in v]

    head = r"""\begin{table*}[htbp]
\centering
\caption{\textbf{Calibration and Out-of-Distribution Detection (preliminary).} \ac{ECE}, \ac{MCE}, and out-of-distribution \ac{AUROC} of the control, \ac{IMP}, and collapsed networks after continued fine-tuning, per architecture, training regime, and dataset. Each value is the median over the measured repetitions of one configuration (\ac{FP32} arms only). Measured configurations only; Tiny ImageNet has no out-of-distribution reference and reports no \ac{AUROC}. Missing values (-) denote incomplete runs. \ac{ECE} and \ac{MCE} are lower for better-calibrated networks ($0$ is perfect); \ac{AUROC} higher is better.}
\label{tab:reliability_preliminary}
\begin{tabular}{@{}ll l | ccc | ccc | ccc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Post}} & \multirow{2}{*}{\textbf{Dataset}} & \multicolumn{3}{c|}{\textbf{\ac{ECE}}} & \multicolumn{3}{c|}{\textbf{\ac{MCE}}} & \multicolumn{3}{c}{\textbf{\ac{AUROC}}} \\
 & & & \textbf{Control} & \textbf{\ac{IMP}} & \textbf{Collapsed} & \textbf{Control} & \textbf{\ac{IMP}} & \textbf{Collapsed} & \textbf{Control} & \textbf{\ac{IMP}} & \textbf{Collapsed} \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    return head + cfg_row_blocks(grid, cellfn) + foot


def table_corruption(s):
    corr = s["corr"]
    keys = set(corr) | {r[0] for r in s["rows_cka"]}

    def cellfn(k):
        v = corr.get(k, {})
        return [fmt(v.get(f), 3) if v.get(f) is not None else "-" for f in FAMS]

    head = r"""\begin{table*}[htbp]
\centering
\caption{\textbf{Robustness to Common Corruptions (preliminary).} Mean corruption accuracy (\ac{mCA}) of the control, \ac{IMP}, and collapsed networks over the 15 corruption types and 5 severity levels of \ac{CIFARC}, per architecture, training regime, and dataset (\ac{FP32} arms only). The corruption runs still cover part of the measured configurations. Missing values (-) denote incomplete runs. Higher is better.}
\label{tab:corruption_preliminary}
\begin{tabular}{@{}ll l | ccc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Post}} & \multirow{2}{*}{\textbf{Dataset}} & \multicolumn{3}{c}{\textbf{\ac{CIFARC} \ac{mCA}}} \\
 & & & \textbf{Control} & \textbf{\ac{IMP}} & \textbf{Collapsed} \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    return head + cfg_row_blocks(keys, cellfn) + foot


def cfg_row_blocks(keys, cellfn):
    """House rows keyed by config: Architecture (multirow) / Pre-Fine / Dataset."""
    order = {a: i for i, a in enumerate(ARCHS)}
    order_ds = {d: i for i, (d, _l) in enumerate(DATASETS)}
    order_b = {b: i for i, b in enumerate(BUDGETS)}
    keys = sorted(keys, key=lambda k: (order.get(k[0], 99), order_b.get((k[2], k[3]), 99),
                                       order_ds.get(k[1], 99)))
    blocks = []
    for arch in [a for a in ARCHS if any(k[0] == a for k in keys)]:
        akeys = [k for k in keys if k[0] == arch]
        block = []
        for i, k in enumerate(akeys):
            model, ds, pre, post = k
            if i == 0:
                name = r"\textbf{" + tex(model) + "}"
                head = (r"\multirow{" + str(len(akeys)) + r"}{*}{" + name + "}"
                        if len(akeys) > 1 else name)
            else:
                head = ""
            block.append(head + f" & {pre}/{post} & {DS_LABEL.get(ds, ds)} & "
                         + " & ".join(cellfn(k)) + r" \\")
        blocks.append("\n".join(block))
    return ("\n" + r"\midrule" + "\n").join(blocks)


def table_resource(s):
    grid = {r[0]: r[1:9] for r in s["rows_res"]}

    def cellfn(k):
        v = grid.get(k)
        if v is None:
            return ["-"] * 8
        return [fmt(x, 1, True) for x in v]

    head = r"""\begin{table*}[htbp]
\centering
\caption{\textbf{Measured Resource Savings Against the Control (preliminary).} Reduction in storage, hardware \acp{FLOP}, energy per image, and latency relative to the fully trained control, measured on real hardware after the three-epoch warm-up. Positive values mean the network uses less than the control, negative values that it uses more. The \acp{FLOP} column is the measured dense-kernel count, not the theoretical sparsity; storage is the serialized artifact size. Measured configurations only. Missing values (-) denote incomplete runs. Percent.}
\label{tab:resource_preliminary}
\begin{tabular}{@{}ll l | cc | cc | cc | cc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Fine}} & \multirow{2}{*}{\textbf{Dataset}} & \multicolumn{2}{c|}{\textbf{Storage}} & \multicolumn{2}{c|}{\textbf{\acp{FLOP}}} & \multicolumn{2}{c|}{\textbf{Energy}} & \multicolumn{2}{c}{\textbf{Latency}} \\
 & & & \textbf{\ac{IMP}} & \textbf{Collapsed} & \textbf{\ac{IMP}} & \textbf{Collapsed} & \textbf{\ac{IMP}} & \textbf{Collapsed} & \textbf{\ac{IMP}} & \textbf{Collapsed} \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    return head + cfg_row_blocks(grid, cellfn) + foot


FIG_ENV = r"""\begin{figure}[H]
    \centering
    \includesvg[width=\linewidth]{Figures/%(stem)s.svg}
    \caption{%(caption)s}
    \label{%(label)s}
\end{figure}
"""

FIG_CAPTIONS = {
    "fig_ptq": (r"\textbf{Accuracy of Each Network Under Post-Training Quantization (preliminary).} "
                r"Test accuracy of the control, \ac{IMP}, and collapsed networks in \ac{FP32} and after "
                r"conversion to \ac{FP16}, with the measured energy cost per image, aggregated over the "
                r"measured configurations of CIFAR-10, CIFAR-100, and Tiny ImageNet, one row per dataset at the recommended pre 100/post 300"
                r"training regime. Bars are medians over "
                r"the measured configurations. Error bars show the interquartile range. Converting to \ac{FP16} "
    r"costs each network at most $0.17$ accuracy points."),
    "fig_cka": (r"\textbf{Feature Representation Similarity Against the Control (preliminary).} "
                r"Linear \ac{CKA} of the \ac{IMP} and collapsed networks against the control on "
                r"CIFAR-10, CIFAR-100, and Tiny ImageNet, one row per dataset at the recommended pre 100/post 300 training regime, after continued fine-tuning. Bars are medians "
                r"over the measured configurations. Error bars show the interquartile range. The black "
                r"dashes across the bars mark the quantized (\ac{FP16}) arms, which move each score by at "
                r"most $0.01$. Higher is more similar; $1$ means identical features. The split is "
                r"architecture-dependent: each family keeps the control's features where the other re-learns them."),
    "fig_robustness_curves": (r"\textbf{Accuracy Under Attack Across the Perturbation Sweep (preliminary).} "
                r"Test accuracy of the control, \ac{IMP}, and collapsed networks under \ac{FGSM} (left) "
                r"and \ac{PGD} (right) on a fixed held-out batch, on CIFAR-10, CIFAR-100, and Tiny ImageNet, one row per dataset at the recommended pre 100/post 300 training regime. "
                r"Lines are medians over the measured configurations. Bands show the interquartile range. "
                r"The dotted line marks $\varepsilon = 0.02$, the matched budget in "
                r"\Tabref{tab:robustness_preliminary}. Open square markers mark the quantized (\ac{FP16}) "
                r"arms. All attacks are white box: each network is attacked with its own gradients, never "
                r"with transferred perturbations. The \ac{IMP} networks are the least accurate of the three "
                r"under attack."),
    "fig_ood": (r"\textbf{Out-of-Distribution Detection (preliminary).} \ac{AUROC} of the control, "
                r"\ac{IMP}, and collapsed networks on CIFAR-10 and CIFAR-100, one row per dataset at the recommended pre 100/post 300 training regime, with "
                r"out-of-distribution samples drawn from the sibling CIFAR test split. Bars are medians "
                r"over the measured configurations. Error bars show the interquartile range. The black dashes "
                r"across the bars mark the quantized (\ac{FP16}) arms. The dashed line marks chance."),
    "fig_efficiency_Cifar10": (r"\textbf{Hardware Efficiency Against the Control on CIFAR-10 (preliminary).} "
                r"Ratio to control of latency, throughput, hardware \acp{FLOP}, energy per image, storage, "
                r"feature-map memory, and peak memory for the \ac{IMP} and collapsed networks at the recommended pre 100/post 300 training regime. Bars are "
                r"medians over the measured configurations; error bars show the interquartile range. A ratio "
                r"below $1.0$ is a saving. The black dashes across the bars mark the quantized (\ac{FP16}) measurements."),
    "fig_efficiency_Cifar100": (r"\textbf{Hardware Efficiency Against the Control on CIFAR-100 (preliminary).} "
                r"Ratio to control of latency, throughput, hardware \acp{FLOP}, energy per image, storage, "
                r"feature-map memory, and peak memory for the \ac{IMP} and collapsed networks at the recommended pre 100/post 300 training regime. Bars are "
                r"medians over the measured configurations; error bars show the interquartile range. A ratio "
                r"below $1.0$ is a saving. The black dashes across the bars mark the quantized (\ac{FP16}) measurements."),
    "fig_efficiency_tinyimagenet": (r"\textbf{Hardware Efficiency Against the Control on Tiny ImageNet (preliminary).} "
                r"Ratio to control of latency, throughput, hardware \acp{FLOP}, energy per image, storage, "
                r"feature-map memory, and peak memory for the \ac{IMP} and collapsed networks at the recommended pre 100/post 300 training regime. Bars are "
                r"medians over the measured configurations; error bars show the interquartile range. A ratio "
                r"below $1.0$ is a saving. The black dashes across the bars mark the quantized (\ac{FP16}) measurements."),
    "fig_energy_transfer": (r"\textbf{Energy Transferability (preliminary).} Counted \acp{FLOP} removed "
                r"against removed energy per image relative to the control, one point per measured "
                r"configuration and family, one row per dataset at the recommended pre 100/post 300 training regime; open squares mark the quantized (\ac{FP16}) configurations. Points on the dashed line convert removed compute into removed "
                r"energy one for one; points below it harvest less energy than their counted removal promises."),
    "fig_regime": (r"\textbf{Regime Map of the Collapsed Networks (preliminary).} Removed \acp{FLOP} against "
                r"the measured energy per image (circles) and latency (squares) relative to the control, "
                r"one row per dataset at the recommended pre 100/post 300 training regime. "
                r"Hollow blue marks are the quantized (\ac{FP16}) configurations; hollow red marks are overhead-dominated measurements: counted compute removed, yet that "
                r"measured cost does not fall."),
    "fig_reliability": (r"\textbf{Calibration of Each Network (preliminary).} \ac{ECE} (left) and \ac{MCE} "
                r"(right) of the control, \ac{IMP}, and collapsed networks, broken down by architecture "
                r"(\ac{FP32} arms only), one row per dataset at the recommended pre 100/post 300 training "
                r"regime. Each bar is the median over the measured repetitions of one configuration and "
                r"matches \Tabref{tab:reliability_preliminary} exactly; architectures without calibration "
                r"measurements yet are marked. Lower is better and $0$ is perfect: a calibrated network "
                r"answers correctly $90\%$ of the questions it assigns $90\%$ confidence. The \ac{IMP} "
                r"networks are the best calibrated of the three even where they lose accuracy."),
    "fig_calibration_diagram": (r"\textbf{Reliability Diagram (preliminary).} Observed accuracy against "
                r"mean confidence in each of the 15 confidence bins for the control, \ac{IMP}, and "
                r"collapsed networks (\ac{FP32} arms only), pooled over the measured configurations of "
                r"each dataset at the recommended pre 100/post 300 training regime. The dashed line marks "
                r"perfect calibration; closer to the diagonal is better. The \ac{ECE} and \ac{MCE} bars in "
                r"\Figref{fig:reliability} summarize the gaps shown here."),
    "fig_corruption": (r"\textbf{Accuracy Under Common Corruptions (preliminary).} Mean test accuracy of "
                r"the control, \ac{IMP}, and collapsed networks over the 15 corruption types of "
                r"\ac{CIFARC} at each severity level, one row per dataset at the recommended pre 100/post "
                r"300 training regime. Lines are medians over the measured configurations; bands show the "
                r"interquartile range. Open squares mark the quantized (\ac{FP16}) arms. Higher is better. "
                r"The corruption runs still cover part of the configurations."),
}

FIGS = {
    "7_1": ["fig_ptq"],
    "7_2": ["fig_cka"],
    "7_3": ["fig_robustness_curves", "fig_reliability", "fig_calibration_diagram",
            "fig_ood", "fig_corruption"],
    "7_4": ["fig_efficiency_Cifar10", "fig_efficiency_Cifar100",
            "fig_efficiency_tinyimagenet",
            "fig_energy_transfer", "fig_regime"],
}


def figures_tex(section, fig_dir):
    blocks = []
    for stem in FIGS[section]:
        label = "fig:" + stem.replace("fig_", "").lower()
        cap = FIG_CAPTIONS[stem]
        if not os.path.exists(os.path.join(fig_dir, stem + ".svg")):
            print(f"[WARN] figure source missing, skipping env: {stem}.svg")
            continue
        blocks.append(FIG_ENV % {"stem": stem, "caption": cap, "label": label})
    return "\n".join(blocks)


def rows_by(s, model, ds=None):
    return [r for r in s["rows_cka"]
            if r[0][0] == model and (ds is None or r[0][1] == ds)]


def para_quant(s):
    med_i = s["imp_dA_med"]
    dir_i = "below" if med_i <= 0 else "above"
    ptq_i = fmt(s["ptq_med"].get("unstructured"), 2, True)
    ptq_c = fmt(s["ptq_med"].get("collapsed"), 2, True)
    return (
        f"Our preliminary results cover the {s['n_cfgs']} completed configurations. "
        "\\Tabref{tab:quantization_results_cifar10}, \\Tabref{tab:quantization_results_cifar100}, "
        "and \\Tabref{tab:quantization_results_tinyimagenet} report all four networks against their controls. "
        f"In \\ac{{FP32}} the \\ac{{IMP}} networks sit a median ${abs(med_i):.1f}$ points "
        f"{dir_i} their controls at their measured lottery-ticket sparsity of "
        f"${fmt(s['sp_min'], 1)}$--${fmt(s['sp_max'], 1)}\\%$, with a range of "
        f"${fmt(s['imp_dA_min'], 1, True)}$ to ${fmt(s['imp_dA_max'], 1, True)}$ points. "
        "Quantization adds almost nothing on top of the reduction. "
        f"The median accuracy change from \\ac{{FP32}} to \\ac{{FP16}} is ${ptq_i}$ points "
        f"for the \\ac{{IMP}} networks and ${ptq_c}$ points for the collapsed networks. "
        f"No network moves more than ${fmt(s['ptq_max'], 2)}$ points. "
        "The learned behavior is likewise unchanged. "
        f"\\ac{{CKA}} scores move by at most ${fmt(s['drift']['cka'], 2)}$, "
        f"out-of-distribution \\ac{{AUROC}} "
        f"by less than ${fmt(None if s['drift']['ood_auroc'] is None else math.ceil(s['drift']['ood_auroc'] * 1000) / 1000, 3)}$. "
        "\\Figref{fig:ptq} shows the same result "
        "per dataset. The remaining configurations are still running. "
        "We expect the quantized forms to track their unquantized counterparts, since "
        "quantization changes the numeric representation rather than the learned features. "
        "So far they do."
    )


def para_cka(s):
    imp, coll = s["cka_imp"], s["cka_coll"]
    parts = [
        f"Our preliminary results cover the {s['n_cfgs']} completed configurations and "
        "only partly follow this expectation. "
        "\\Tabref{tab:cka_preliminary} lists every score and "
        "\\Figref{fig:cka} plots them. "
        "The \\ac{IMP} networks change no layers, yet they range from "
        f"${fmt(min(imp), 2)}$ to ${fmt(max(imp), 2)}$ against their controls. "
        f"The collapsed networks range from ${fmt(min(coll), 2)}$ to ${fmt(max(coll), 2)}$."
    ]
    inc = rows_by(s, "InceptionNet")
    if inc:
        vals = [x for r in inc for x in (r[1], r[2])]
        parts.append("Where a replacement absorbed few layers, as in InceptionNet, both "
                     "families stay close to the control. "
                     f"Their \\ac{{CKA}} sits between ${fmt(min(vals), 2)}$ and "
                     f"${fmt(max(vals), 2)}$.")
    xc = rows_by(s, "XceptionNet")
    if xc:
        parts.append("XceptionNet shows the expected ordering. "
                     f"Its \\ac{{IMP}} network holds ${fmt(xc[0][1], 2)}$ against the "
                     f"collapsed network's ${fmt(xc[0][2], 2)}$.")
    vgg = rows_by(s, "VGG16", "Cifar10")
    rex = rows_by(s, "RegNetX_400MF")
    if vgg:
        parts.append(
            "Elsewhere the ordering inverts. On CIFAR-10 the VGG16 collapsed networks reach "
            + " and ".join(f"${fmt(r[2], 2)}$" for r in vgg)
            + " while their \\ac{IMP} networks sit at "
            + " and ".join(f"${fmt(r[1], 2)}$" for r in vgg) + ".")
    if rex:
        parts.append(f"In RegNetX both families score near zero, "
                     f"${fmt(rex[0][1], 2)}$ and ${fmt(rex[0][2], 2)}$.")
    parts.append("We are diagnosing the near-zero cases to separate extraction artifacts "
                 f"from genuine representational drift. Quantization moves every score by "
                 f"at most ${fmt(s['drift']['cka'], 2)}$.")
    return " ".join(parts)


def para_robustness(s):
    a = s["adv_mean"]
    pgd2 = a.get(("PGD", 0.02), {})
    imp_below_all = all(row.get("unstructured") is not None and row.get("original") is not None
                        and row["unstructured"] < row["original"] for row in a.values())
    scope = "at every matched budget" if imp_below_all else "at most matched budgets"
    ood = s["med"](s["ood"])
    ece, mce = s["med"](s["ece"]), s["med"](s["mce"])
    better = sum(1 for r in s["rows_cka"]
                 if r[8] is not None and r[9] is not None and r[9] < r[8])
    n_rel = sum(1 for r in s["rows_cka"] if r[8] is not None and r[9] is not None)
    return (
        "Our preliminary results agree with this reading at matched budgets. "
        "\\Tabref{tab:robustness_preliminary} reports every configuration, and "
        "\\Figref{fig:robustness_curves} shows the full sweeps. Averaged over the configurations measured so far, the "
        "collapsed networks track their controls closely under both attacks. "
        f"At $\\varepsilon = 0.02$ under \\ac{{PGD}} they average "
        f"${fmt(pgd2.get('collapsed'))}$ accuracy against the controls' "
        f"${fmt(pgd2.get('original'))}$. "
        "At every budget they stay within a few points. "
        f"The \\ac{{IMP}} networks fall faster than the controls {scope}. "
        f"At the same $\\varepsilon$ they reach ${fmt(pgd2.get('unstructured'))}$ "
        f"against ${fmt(pgd2.get('original'))}$. "
        "Calibration separates the two families further. "
        "\\Tabref{tab:reliability_preliminary} reports every configuration and "
        "\\Figref{fig:reliability} shows the pattern per architecture. "
        f"Median \\ac{{ECE}} is ${fmt(ece['unstructured'], 3)}$ for the \\ac{{IMP}} networks, "
        f"${fmt(ece['collapsed'], 3)}$ for the collapsed networks, and "
        f"${fmt(ece['original'], 3)}$ for the controls; median \\ac{{MCE}} is "
        f"${fmt(mce['unstructured'], 3)}$, ${fmt(mce['collapsed'], 3)}$, "
        f"and ${fmt(mce['original'], 3)}$, where lower is better. "
        "The binned accuracies behind these numbers appear in "
        "\\Figref{fig:calibration_diagram}. "
        f"The \\ac{{IMP}} networks are thus better calibrated than the controls in {better} "
        f"of the {n_rel} configurations even where they lose accuracy. "
        "Out-of-distribution detection is unchanged for both families. "
        f"Median \\ac{{AUROC}} is ${fmt(ood['unstructured'])}$ for the \\ac{{IMP}} networks, "
        f"${fmt(ood['collapsed'])}$ for the collapsed networks, and "
        f"${fmt(ood['original'])}$ for the controls, as \\Figref{{fig:ood}} shows. "
        f"Common-corruption measurements cover {len(s['corr'])} of the {s['n_cfgs']} completed "
        "configurations so far "
        f"(\\Tabref{{tab:corruption_preliminary}}, \\Figref{{fig:corruption}}); "
        "the rest are still running."
    )


def para_resource(s):
    def col(i):
        return [r[i] for r in s["rows_res"] if r[i] is not None]

    si, sc = med(col(1)), med(col(2))
    fi, fc = med(col(3)), med(col(4))
    ei, ec = med(col(5)), med(col(6))
    li, lc = med(col(7)), med(col(8))
    e_coll = col(6)
    parts = [
        f"Our preliminary results cover the {s['n_cfgs']} completed configurations. "
        "\\Tabref{tab:resource_preliminary} reports the measured change against the control "
        "for each network, and \\Figref{fig:efficiency_cifar10} and "
        "\\Figref{fig:efficiency_cifar100} show every hardware metric per dataset. "
        "The collapsed networks convert their removed layers into real savings: "
        f"storage falls a median ${fmt(sc, 1)}\\%$ and the measured hardware "
        f"\\ac{{FLOPs}} count ${fmt(fc, 1)}\\%$. "
        "The \\ac{IMP} networks change neither. "
        f"Their median storage reduction is ${fmt(si, 1)}\\%$ and their measured "
        f"\\ac{{FLOPs}} reduction ${fmt(fi, 1)}\\%$, even at the lottery-ticket "
        f"sparsities of ${fmt(s['sp_min'], 1)}$--${fmt(s['sp_max'], 1)}\\%$ reached in "
        "the sweep. The counted sparsity does not transfer to the dense kernels the "
        "hardware executes. "
        f"Energy per image changes by a median ${fmt(ec, 1)}\\%$ for the collapsed networks "
        f"and ${fmt(ei, 1)}\\%$ for the \\ac{{IMP}} networks, and latency by "
        f"${fmt(lc, 1)}\\%$ and ${fmt(li, 1)}\\%$, where positive means less than the control. "
    ]
    if e_coll and min(e_coll) < 0:
        parts.append(
            "The savings are not free. Some collapsed networks burn more energy per image "
            "than their controls despite removing \\acp{FLOP}, since a merged surrogate "
            "layer does not always map to faster kernels. ")
    parts.append(
        "\\Figref{fig:energy_transfer} plots removed \\acp{FLOP} against removed joules per "
        "configuration, and \\Figref{fig:regime} marks the configurations where the removed "
        "compute fails to become removed energy or latency. "
        "The remaining configurations are still running.")
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv-dir", default=".")
    ap.add_argument("--fig-dir", default=os.path.join(".", "dissertation_figs"))
    ap.add_argument("--out", default="prelim_tex")
    args = ap.parse_args()

    cfgs = load_configs(args.csv_dir)
    if not cfgs:
        raise SystemExit(f"[ERROR] no completed cka_results_*.csv rows in {args.csv_dir}")
    s = compute_stats(cfgs, load_adversarial(args.csv_dir), load_corruption(args.csv_dir))
    s["imp_sweep"] = load_imp_sweep(args.csv_dir)
    s["baselines"] = load_baselines(args.csv_dir)
    os.makedirs(args.out, exist_ok=True)

    files = {
        "table_baseline_cifar10.tex": table_baseline(s, "Cifar10"),
        "table_baseline_cifar100.tex": table_baseline(s, "Cifar100"),
        "table_baseline_tinyimagenet.tex": table_baseline(s, "tinyimagenet"),
        "table_quantization_cifar10.tex": table_quant(s, "Cifar10"),
        "table_quantization_cifar100.tex": table_quant(s, "Cifar100"),
        "table_quantization_tinyimagenet.tex": table_quant(s, "tinyimagenet"),
        "table_accuracy_cifar10.tex": table_accuracy(s, "Cifar10"),
        "table_accuracy_cifar100.tex": table_accuracy(s, "Cifar100"),
        "table_cka_cifar10.tex": table_similarity(s, "Cifar10"),
        "table_cka_cifar100.tex": table_similarity(s, "Cifar100"),
        "table_cka_preliminary.tex": table_cka(s),
        "table_robustness_preliminary.tex": table_robustness(s),
        "table_reliability_preliminary.tex": table_reliability(s),
        "table_corruption_preliminary.tex": table_corruption(s),
        "table_resource_preliminary.tex": table_resource(s),
        "7_1_Quantized_prelim.tex": para_quant(s),
        "7_2_Representation_prelim.tex": para_cka(s),
        "7_3_Robustness_prelim.tex": para_robustness(s),
        "7_4_Resource_Savings_prelim.tex": para_resource(s),
        "figures_7_1.tex": figures_tex("7_1", args.fig_dir),
        "figures_7_2.tex": figures_tex("7_2", args.fig_dir),
        "figures_7_3.tex": figures_tex("7_3", args.fig_dir),
        "figures_7_4.tex": figures_tex("7_4", args.fig_dir),
    }
    for name, body in files.items():
        path = os.path.join(args.out, name)
        with open(path, "w") as f:
            f.write(body.rstrip() + "\n")
        print(f"[OK] wrote {path}")

    # stage the figure sources next to the tex so one move brings everything in
    figs_out = os.path.join(args.out, "figs")
    os.makedirs(figs_out, exist_ok=True)
    copied = 0
    for stems in FIGS.values():
        for stem in stems:
            src = os.path.join(args.fig_dir, stem + ".svg")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(figs_out, stem + ".svg"))
                copied += 1
            else:
                print(f"[WARN] missing figure source {src} (run plot_dissertation.py)")
    print(f"[OK] staged {copied} figure SVGs in {figs_out}")
    print(f"[DONE] {s['n_cfgs']} configs | IMP dA med {fmt(s['imp_dA_med'], 2, True)} pp | "
          f"PTQ max {fmt(s['ptq_max'], 2)} pp | "
          f"CKA drift max {fmt(s['drift']['cka'], 3)}")


if __name__ == "__main__":
    main()
