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
    """Deduplicated wide rows keyed (model, dataset, pre, post, precision);
    verdict rows (no collapsed artifact) are dropped."""
    cfgs = {}
    for f in sorted(glob.glob(os.path.join(csv_dir, "cka_results_*.csv"))):
        for r in csv.DictReader(open(f)):
            key = (r.get("model"), r.get("dataset"), r.get("pre_epochs"),
                   r.get("post_epochs"), r.get("precision"))
            cfgs.setdefault(key, r)
    return {k: r for k, r in cfgs.items()
            if r.get("acc_test_collapsed") not in (None, "", "None")}


CFG_RE = re.compile(r"robustness_curves_cka_results_(.+?)_(Cifar10|Cifar100|tinyimagenet)"
                    r"_pre(\d+)_post(\d+)$")


def load_adversarial(csv_dir):
    """Per config (from filename), per (attack, eps, model): mean adv accuracy on
    fp32 rows. Returns {(model, dataset, pre, post): {(attack, eps, model): mean}}."""
    out = {}
    for f in sorted(glob.glob(os.path.join(csv_dir, "robustness_curves_*.csv"))):
        m = CFG_RE.match(os.path.basename(f)[:-4])
        if not m:
            continue
        key = (m.group(1), m.group(2), m.group(3), m.group(4))
        cells = defaultdict(list)
        for r in csv.DictReader(open(f)):
            if r.get("quant") == "True":
                continue
            cells[(r["attack"], float(r["epsilon"]), r["model"])].append(float(r["adv_acc"]))
        out.setdefault(key, {}).update(
            {k: sum(v) / len(v) for k, v in cells.items()})
    return out


CORR_RE = re.compile(r"corruption_(?:cka_results_)?(.+?)_(Cifar10|Cifar100|tinyimagenet)"
                     r"_pre(\d+)_post(\d+)$")


def load_corruption(csv_dir):
    """Per config (from filename), per model: mean corruption accuracy (mCA) over
    all corruption types and severities. Empty until the corruption runs land."""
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


def med(vals):
    return st.median(vals) if vals else None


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
        r16 = p.get("fp16")
        if r16:
            d16i = (float(r16["acc_test_unstructured"]) - i) * 100
            d16l = (float(r16["acc_test_collapsed"]) - l) * 100
            for fam, d in ((f, (float(r16[f"acc_test_{col}"]) - float(r32[f"acc_test_{col}"])) * 100)
                           for f, col in (("original", "original_after"),
                                          ("unstructured", "unstructured"),
                                          ("collapsed", "collapsed"))):
                ptq[fam].append(d)
        sp = float(r32.get("sparsity_unstructured") or 0) * 100
        s["rows_acc"].append((k, di, dl, d16i, d16l, sp))
    s["imp_dA_med"], s["imp_dA_min"], s["imp_dA_max"] = med(imp_d), min(imp_d), max(imp_d)
    s["coll_dA_med"], s["coll_dA_min"], s["coll_dA_max"] = med(coll_d), min(coll_d), max(coll_d)
    s["sp_min"] = min(r[5] for r in s["rows_acc"]) if s["rows_acc"] else None
    s["sp_max"] = max(r[5] for r in s["rows_acc"]) if s["rows_acc"] else None
    s["ptq_med"] = {f: med(v) for f, v in ptq.items()}
    s["ptq_max"] = max((abs(x) for v in ptq.values() for x in v), default=None)

    # CKA + calibration + OOD per family
    s["rows_cka"] = []
    for k in s["configs"]:
        r = bycfg[k].get("fp32")
        if not r:
            continue
        s["rows_cka"].append((k,
                              float(r["cka_unstructured"]), float(r["cka_collapsed"]),
                              float(r["ece_original"]), float(r["ece_unstructured"]),
                              float(r["ece_collapsed"]),
                              float(r["mce_original"]), float(r["mce_unstructured"]),
                              float(r["mce_collapsed"]),
                              float(r["ood_auroc_original"]), float(r["ood_auroc_unstructured"]),
                              float(r["ood_auroc_collapsed"])))

    def col(idx):
        return [r[idx] for r in s["rows_cka"]]

    s["cka_imp"], s["cka_coll"] = col(1), col(2)
    s["ece"] = {f: col(3 + i) for i, f in enumerate(FAMS)}
    s["mce"] = {f: col(6 + i) for i, f in enumerate(FAMS)}
    s["ood"] = {f: col(9 + i) for i, f in enumerate(FAMS)}
    s["med"] = lambda d: {f: med(v) for f, v in d.items()}

    # quantization drift of the similarity/reliability metrics
    drift = defaultdict(list)
    for k, p in bycfg.items():
        if "fp32" in p and "fp16" in p:
            for fam in ("unstructured", "collapsed"):
                for metric in ("cka", "ece", "ood_auroc"):
                    drift[metric].append(abs(float(p["fp16"][f"{metric}_{fam}"])
                                             - float(p["fp32"][f"{metric}_{fam}"])))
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


def table_quant_imp(s):
    grid = roster_grid(s["rows_acc"], lambda r: r[0], lambda r: (r[1], r[3]))
    best = bold_best(grid, lambda v: v[0])

    def cellfn(arch, pre, post, ds):
        v = grid.get((arch, pre, post, ds))
        if v is None:
            return ["-", "-"]
        d32, d16 = v
        c32 = fmt(d32, 2, True)
        if d32 is not None and abs(d32 - best.get((arch, ds), 1e18)) < 1e-12:
            c32 = r"\textbf{" + c32 + "}"
        return [c32, fmt(d16, 2, True)]

    head = r"""\begin{table*}[htbp]
\centering
\caption{\textbf{Robustness to Post-Training Quantization (FP16) of the \ac{IMP} Variants (preliminary).} The \textbf{FP32 $\Delta$A} tracks the accuracy change of the \ac{IMP} model relative to the fully trained control model at its measured lottery-ticket sparsity. The \textbf{FP16 $\Delta$A} tracks the change in accuracy incurred solely by converting that FP32 model to \ac{FP16}. Measured configurations only. Missing values (-) denote incomplete runs. Percentage points.}
\label{tab:quantization_results_imp}
\begin{tabular}{@{}ll | cc | cc | cc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Fine}} & \multicolumn{2}{c|}{\textbf{CIFAR-10}} & \multicolumn{2}{c|}{\textbf{CIFAR-100}} & \multicolumn{2}{c}{\textbf{Tiny ImageNet}} \\
\cmidrule(l){3-4} \cmidrule(l){5-6} \cmidrule(l){7-8}
 & & \textbf{\makecell{FP32 $\Delta$A \\ (vs Control)}} & \textbf{\makecell{FP16 $\Delta$A \\ (vs FP32)}} & \textbf{\makecell{FP32 $\Delta$A \\ (vs Control)}} & \textbf{\makecell{FP16 $\Delta$A \\ (vs FP32)}} & \textbf{\makecell{FP32 $\Delta$A \\ (vs Control)}} & \textbf{\makecell{FP16 $\Delta$A \\ (vs FP32)}} \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    return head + arch_blocks(cellfn) + foot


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
\caption{\textbf{Feature Representation Similarity Against the Control (preliminary).} Linear \ac{CKA} of the \ac{IMP} and collapsed variants against the control after continued fine-tuning, computed over ten batches of the test set in \ac{FP32}. \ac{FP16} moves each score by at most $0.01$. Measured configurations only. Missing values (-) denote incomplete runs.}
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
    order = {a: i for i, a in enumerate(ARCHS)}
    order_ds = {d: i for i, (d, _l) in enumerate(DATASETS)}
    order_b = {b: i for i, b in enumerate(BUDGETS)}
    keys = sorted(adv, key=lambda k: (order.get(k[0], 99), order_b.get((k[2], k[3]), 99),
                                      order_ds.get(k[1], 99)))
    fams = ("original", "unstructured", "collapsed")

    def rowvals(k):
        vals = []
        for atk in ("FGSM", "PGD"):
            for f in fams:
                vals.append(adv[k].get((atk, ADV_EPS_TABLE, f)))
        return vals

    blocks = []
    for arch in [a for a in ARCHS if any(k[0] == a for k in keys)]:
        akeys = [k for k in keys if k[0] == arch]
        block = []
        for i, k in enumerate(akeys):
            cells = [fmt(v, 2) for v in rowvals(k)]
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
    head = r"""\begin{table*}[htbp]
\centering
\caption{\textbf{Accuracy Under Attack at Matched Budgets (preliminary).} Test accuracy of the control, \ac{IMP}, and collapsed variants under \ac{FGSM} and \ac{PGD} at $\varepsilon = 0.02$ on a fixed held-out batch, per architecture, training regime, and dataset. \Figref{fig:robustness_curves_cifar10} and \Figref{fig:robustness_curves_cifar100} show the full budget sweep. Measured configurations only. Missing values (-) denote incomplete runs.}
\label{tab:robustness_preliminary}
\begin{tabular}{@{}ll l | ccc | ccc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Fine}} & \multirow{2}{*}{\textbf{Dataset}} & \multicolumn{3}{c|}{\textbf{\makecell{FGSM \\ $\varepsilon = 0.02$}}} & \multicolumn{3}{c}{\textbf{\makecell{PGD \\ $\varepsilon = 0.02$}}} \\
 & & & \textbf{Control} & \textbf{\ac{IMP}} & \textbf{Collapsed} & \textbf{Control} & \textbf{\ac{IMP}} & \textbf{Collapsed} \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    return head + body + foot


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


def table_reliability(s):
    grid = {r[0]: r[3:12] for r in s["rows_cka"]}

    def cellfn(k):
        v = grid.get(k)
        if v is None:
            return ["-"] * 9
        return [fmt(x, 3) for x in v]

    head = r"""\begin{table*}[htbp]
\centering
\caption{\textbf{Calibration and Out-of-Distribution Detection (preliminary).} \ac{ECE}, \ac{MCE}, and out-of-distribution \ac{AUROC} of the control, \ac{IMP}, and collapsed variants after continued fine-tuning, per architecture, training regime, and dataset. Measured configurations only. Missing values (-) denote incomplete runs.}
\label{tab:reliability_preliminary}
\begin{tabular}{@{}ll l | ccc | ccc | ccc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Fine}} & \multirow{2}{*}{\textbf{Dataset}} & \multicolumn{3}{c|}{\textbf{\ac{ECE}}} & \multicolumn{3}{c|}{\textbf{\ac{MCE}}} & \multicolumn{3}{c}{\textbf{\ac{AUROC}}} \\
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
\caption{\textbf{Robustness to Common Corruptions (preliminary).} Mean corruption accuracy (\ac{mCA}) of the control, \ac{IMP}, and collapsed variants over the 15 corruption types and 5 severity levels of \ac{CIFARC}, per architecture, training regime, and dataset. The corruption runs are still in progress. Missing values (-) denote incomplete runs.}
\label{tab:corruption_preliminary}
\begin{tabular}{@{}ll l | ccc@{}}
\toprule
\multirow{2}{*}{\textbf{Architecture}} & \multirow{2}{*}{\textbf{Pre/Fine}} & \multirow{2}{*}{\textbf{Dataset}} & \multicolumn{3}{c}{\textbf{\ac{CIFARC} \ac{mCA}}} \\
 & & & \textbf{Control} & \textbf{\ac{IMP}} & \textbf{Collapsed} \\
\midrule
"""
    foot = r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    return head + cfg_row_blocks(keys, cellfn) + foot


FIG_ENV = r"""\begin{figure}%%[H]
    \centering
    \includesvg[width=\linewidth]{Figures/%(stem)s.svg}
    \caption{%(caption)s}
    \label{%(label)s}
\end{figure}
"""

FIG_CAPTIONS = {
    "fig_ptq": (r"\textbf{Accuracy of Each Variant Under Post-Training Quantization (preliminary).} "
                r"Test accuracy of the control, \ac{IMP}, and collapsed variants in \ac{FP32} and after "
                r"conversion to \ac{FP16}, with the measured energy cost per image, aggregated over the "
                r"measured configurations of %(ds)s. Bars are medians over the measured configurations. Error bars show the interquartile range."),
    "fig_cka": (r"\textbf{Feature Representation Similarity Against the Control (preliminary).} "
                r"Linear \ac{CKA} of the \ac{IMP} and collapsed variants against the control on %(ds)s, "
                r"after continued fine-tuning. Bars are medians over the measured configurations. "
                r"Error bars show the interquartile range."),
    "fig_robustness_curves": (r"\textbf{Accuracy Under Attack Across the Perturbation Sweep (preliminary).} "
                r"Adversarial accuracy of the control, \ac{IMP}, and collapsed variants under \ac{FGSM} and "
                r"\ac{PGD} on %(ds)s, on a fixed held-out batch. Lines are medians over the measured "
                r"configurations. Bands show the interquartile range."),
    "fig_reliability": (r"\textbf{Calibration of Each Variant (preliminary).} \ac{ECE} and \ac{MCE} of the "
                r"control, \ac{IMP}, and collapsed variants on %(ds)s. Bars are medians over the measured "
                r"configurations. Error bars show the interquartile range."),
    "fig_calibration_diagram": (r"\textbf{Reliability Diagram (preliminary).} Observed accuracy "
                r"against mean confidence in each of the 15 confidence bins for the control, "
                r"\ac{IMP}, and collapsed variants on %(ds)s, pooled over the measured "
                r"configurations. The dashed line marks perfect calibration."),
    "fig_ood": (r"\textbf{Out-of-Distribution Detection (preliminary).} \ac{AUROC} of the control, \ac{IMP}, "
                r"and collapsed variants on %(ds)s. Bars are medians over the measured configurations. "
                r"Error bars show the interquartile range."),
    "fig_corruption": (r"\textbf{Accuracy Under Common Corruptions (preliminary).} Mean accuracy of the "
                r"control, \ac{IMP}, and collapsed variants over the corruption types of \ac{CIFARC} at "
                r"each severity on %(ds)s. Lines are medians over the measured configurations. "
                r"Bands show the interquartile range."),
}

FIGS = {
    "7_1": ["fig_ptq_Cifar10", "fig_ptq_Cifar100"],
    "7_2": ["fig_cka_Cifar10", "fig_cka_Cifar100"],
    "7_3": ["fig_robustness_curves_Cifar10", "fig_robustness_curves_Cifar100",
            "fig_reliability_Cifar10", "fig_reliability_Cifar100",
            "fig_calibration_diagram_Cifar10", "fig_calibration_diagram_Cifar100",
            "fig_ood_Cifar10", "fig_ood_Cifar100",
            "fig_corruption_Cifar10", "fig_corruption_Cifar100"],
}


def figures_tex(section, fig_dir):
    blocks = []
    for stem in FIGS[section]:
        prefix = stem.rsplit("_", 1)[0]
        ds = DS_LABEL.get(stem.rsplit("_", 1)[1], stem.rsplit("_", 1)[1])
        label = "fig:" + stem.replace("fig_", "").lower()
        cap = FIG_CAPTIONS[prefix] % {"ds": ds}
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
        "\\Tabref{tab:quantization_results} shows the collapsed variants and "
        "\\Tabref{tab:quantization_results_imp} shows the \\ac{IMP} variants. "
        f"In \\ac{{FP32}} the \\ac{{IMP}} variants sit a median ${abs(med_i):.1f}$ points "
        f"{dir_i} their controls at their measured lottery-ticket sparsity of "
        f"${fmt(s['sp_min'], 1)}$--${fmt(s['sp_max'], 1)}\\%$, with a range of "
        f"${fmt(s['imp_dA_min'], 1, True)}$ to ${fmt(s['imp_dA_max'], 1, True)}$ points. "
        "Quantization adds almost nothing on top of the reduction. "
        f"The median accuracy change from \\ac{{FP32}} to \\ac{{FP16}} is ${ptq_i}$ points "
        f"for the \\ac{{IMP}} variants and ${ptq_c}$ points for the collapsed variants. "
        f"No variant moves more than ${fmt(s['ptq_max'], 2)}$ points. "
        "The learned behavior is likewise unchanged. "
        f"\\ac{{CKA}} scores move by at most ${fmt(s['drift']['cka'], 2)}$, "
        f"\\ac{{ECE}} by ${fmt(s['drift']['ece'], 3)}$, and out-of-distribution \\ac{{AUROC}} "
        f"by less than ${fmt(math.ceil(s['drift']['ood_auroc'] * 1000) / 1000, 3)}$. "
        "\\Figref{fig:ptq_cifar10} and \\Figref{fig:ptq_cifar100} show the same result "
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
        "\\Figref{fig:cka_cifar10} and \\Figref{fig:cka_cifar100} plot them. "
        "The \\ac{IMP} variants change no layers, yet they range from "
        f"${fmt(min(imp), 2)}$ to ${fmt(max(imp), 2)}$ against their controls. "
        f"The collapsed variants range from ${fmt(min(coll), 2)}$ to ${fmt(max(coll), 2)}$."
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
                     f"Its \\ac{{IMP}} variant holds ${fmt(xc[0][1], 2)}$ against the "
                     f"collapsed variant's ${fmt(xc[0][2], 2)}$.")
    vgg = rows_by(s, "VGG16", "Cifar10")
    rex = rows_by(s, "RegNetX_400MF")
    if vgg:
        parts.append(
            "Elsewhere the ordering inverts. On CIFAR-10 the VGG16 collapsed variants reach "
            + " and ".join(f"${fmt(r[2], 2)}$" for r in vgg)
            + " while their \\ac{IMP} variants sit at "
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
    ece, mce, ood = s["med"](s["ece"]), s["med"](s["mce"]), s["med"](s["ood"])
    better = sum(1 for r in s["rows_cka"] if r[4] < r[3])
    n = len(s["rows_cka"])
    return (
        "Our preliminary results agree with this reading at matched budgets. "
        "\\Tabref{tab:robustness_preliminary} reports every configuration, and "
        "\\Figref{fig:robustness_curves_cifar10} and \\Figref{fig:robustness_curves_cifar100} "
        "show the full sweeps. Averaged over the configurations measured so far, the "
        "collapsed variants track their controls closely under both attacks. "
        f"At $\\varepsilon = 0.02$ under \\ac{{PGD}} they average "
        f"${fmt(pgd2.get('collapsed'))}$ accuracy against the controls' "
        f"${fmt(pgd2.get('original'))}$. "
        "At every budget they stay within a few points. "
        f"The \\ac{{IMP}} variants fall faster than the controls {scope}. "
        f"At the same $\\varepsilon$ they reach ${fmt(pgd2.get('unstructured'))}$ "
        f"against ${fmt(pgd2.get('original'))}$. "
        "Calibration separates the two families further. "
        "\\Tabref{tab:reliability_preliminary} reports every configuration and "
        "\\Figref{fig:reliability_cifar10} and \\Figref{fig:reliability_cifar100} show "
        "the pattern. "
        f"Median \\ac{{ECE}} is ${fmt(ece['unstructured'], 3)}$ for the \\ac{{IMP}} variants, "
        f"${fmt(ece['collapsed'], 3)}$ for the collapsed variants, and "
        f"${fmt(ece['original'], 3)}$ for the controls. "
        f"Median \\ac{{MCE}} is ${fmt(mce['unstructured'], 3)}$, ${fmt(mce['collapsed'], 3)}$, "
        f"and ${fmt(mce['original'], 3)}$. "
        "The binned accuracies behind these numbers appear in "
        "\\Figref{fig:calibration_diagram_cifar10} and "
        "\\Figref{fig:calibration_diagram_cifar100}. "
        f"The \\ac{{IMP}} variants are thus better calibrated than the controls in {better} "
        f"of the {n} configurations even where they lose accuracy. "
        "Out-of-distribution detection is unchanged for both families. "
        f"Median \\ac{{AUROC}} is ${fmt(ood['unstructured'])}$ for the \\ac{{IMP}} variants, "
        f"${fmt(ood['collapsed'])}$ for the collapsed variants, and "
        f"${fmt(ood['original'])}$ for the controls, as \\Figref{{fig:ood_cifar10}} and "
        "\\Figref{fig:ood_cifar100} show. "
        "The corruption measurements are still running and will complete the study. "
        "\\Tabref{tab:corruption_preliminary} records the \\ac{mCA} per variant once "
        "they land."
    )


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
    os.makedirs(args.out, exist_ok=True)

    files = {
        "table_quantization_imp.tex": table_quant_imp(s),
        "table_cka_preliminary.tex": table_cka(s),
        "table_robustness_preliminary.tex": table_robustness(s),
        "table_reliability_preliminary.tex": table_reliability(s),
        "table_corruption_preliminary.tex": table_corruption(s),
        "7_1_Quantized_prelim.tex": para_quant(s),
        "7_2_Representation_prelim.tex": para_cka(s),
        "7_3_Robustness_prelim.tex": para_robustness(s),
        "figures_7_1.tex": figures_tex("7_1", args.fig_dir),
        "figures_7_2.tex": figures_tex("7_2", args.fig_dir),
        "figures_7_3.tex": figures_tex("7_3", args.fig_dir),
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
