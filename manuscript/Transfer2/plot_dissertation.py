"""Dissertation figure layer: IEEE vector-PDF figures from the cka_results CSVs.

One figure per proposed-work question:
  Q1  fig_cka_{ds}.pdf                CKA vs control per variant (representation)
  Q2  fig_robustness_curves_{ds}.pdf  FGSM/PGD accuracy vs epsilon
      fig_reliability_{ds}.pdf        ECE/MCE calibration
      fig_ood_{ds}.pdf                OOD AUROC
      fig_corruption_{ds}.pdf         mean corruption accuracy vs severity
  Q3  fig_ptq_{ds}.pdf                fp32 vs fp16 (PTQ): accuracy + saturated J/img
  Q4  fig_energy_transfer.pdf         removed FLOPs vs removed joules per config
      fig_efficiency_{ds}.pdf         hardware ratios vs control

Variant palette is Control / IMP / Collapsed (the L1-structural comparator was
retired — its artifacts measured at chance on both splits — and is not plotted,
even where older CSVs still carry its columns).

All summaries are medians with IQR (pooled figures take each config's own median
first, then the spread across configs). Missing data means a skipped figure with
a [WARN] — no panel is ever drawn from thin air.

Row policy matches aggregate_results.py: verdict rows (no_collapsed_regions) are
not measurements and CPU rows shadowed by a GPU twin are dropped. `_None_`-token
control dirs carry pairing_flag=none_token_dir: flagged and counted in the run
summary, never silently dropped (their measured rows are valid; the flag names a
suspect control pairing, and the near-zero CKA tail is in the named-scorer family).

Usage: python plot_dissertation.py [csv_dir] [out_dir] [--ieee]
       (defaults: . and <csv_dir>/dissertation_figs; --ieee = IEEE production
        style: Times 8pt, 600dpi PNG + vector PDF — see figure_style.py)
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figure_style

VARIANTS = [("original", "Control"), ("unstructured", "IMP"),
            ("collapsed", "Collapsed")]
# House arm colors, collapsed pushed to a saturated tab10 blue: the house
# gray-blue (#9aa0a6) was too close to the gray baseline to tell apart in print.
COLORS = {"Control": "#999999", "IMP": "#2f9e44", "Collapsed": "#1f77b4"}
BAR_LABEL = 8  # matches the paper body/caption text at 1:1 inclusion
MODEL_ORDER = ["VGG16", "RegNetX_400MF", "XceptionNet", "InceptionNet",
               "MobileNet", "ConvNeXt"]
DS_LABELS = {"Cifar10": "CIFAR-10", "Cifar100": "CIFAR-100",
             "tinyimagenet": "Tiny ImageNet"}
CFG = ["arch", "dataset", "pre", "post", "quant"]
STEM_RE = re.compile(
    r"^(?P<arch>.+?)_(?P<dataset>Cifar100|Cifar10|tinyimagenet)"
    r"(?P<quant>_quant)?_pre(?P<pre>\d+)_post(?P<post>\d+)$")

figure_style.configure_plot_style()


def warn(fig, reason):
    print(f"[WARN] {fig}: skipped ({reason})")


def parse_stem(stem):
    m = STEM_RE.match(stem)
    return m.groupdict() if m else None


def load_rows(d):
    """Pool every cka_results CSV into one frame; returns None when empty."""
    frames = []
    for f in sorted(glob.glob(os.path.join(d, "cka_results_*.csv"))):
        stem = os.path.splitext(os.path.basename(f))[0]
        tag = stem[len("cka_results_"):]
        meta = parse_stem(tag)
        if meta is None:
            print(f"[WARN] unparseable filename, skipped: {f}")
            continue
        try:
            df = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            continue
        if df.empty:
            continue
        # new schema reports quantization in the data ('precision' or 'quant' column);
        # old schema encoded it in the `_quant` filename suffix
        if "precision" in df.columns:
            df["quant"] = (df["precision"].astype(str).str.strip().str.lower()
                           .isin(["fp16", "quant", "true", "1"]))
        elif "quant" in df.columns:
            df["quant"] = (df["quant"].astype(str).str.strip().str.lower()
                           .isin(["fp16", "quant", "true", "1"]))
        for k, v in meta.items():
            if k == "quant" and "quant" in df.columns:
                continue
            df[k] = (v == "_quant") if k == "quant" else (int(v) if k in ("pre", "post") else v)
        frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True, sort=False)
    df = df[df["model"].astype(str) != "model"]  # header echo rows
    status = df.get("status", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    df = df[status.isin(["", "ok"])]  # verdict rows are not measurements
    before = df.get("model_before", pd.Series("", index=df.index)).astype(str)
    n_flag = int(before.str.contains("_None_", regex=False, na=False).sum())
    if n_flag:
        print(f"[INFO] {n_flag} rows carry pairing_flag=none_token_dir "
              "(suspect control pairing — included, see aggregate_results.py)")
    # CPU rows shadowed by a GPU twin of the same config are dropped
    is_cpu = df.get("gpu_name", pd.Series("", index=df.index)).astype(str).str.upper().eq("CPU")
    if is_cpu.any():
        gpu_cfgs = set(map(tuple, df.loc[~is_cpu, CFG].drop_duplicates().values))
        df = df[~(is_cpu & df[CFG].apply(tuple, axis=1).isin(gpu_cfgs))]
    for c in df.columns:
        if c not in ("model", "dataset", "gpu_name", "model_before", "status",
                     "arch", "ood_source", "regime", "source"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


def pooled(df, col):
    """Median + IQR: each config's own median over reps first, spread across configs."""
    if col not in df or df[col].dropna().empty:
        return np.nan, np.nan, np.nan
    per_cfg = df.groupby(CFG, observed=True)[col].median().dropna()
    if per_cfg.empty:
        return np.nan, np.nan, np.nan
    med, q1, q3 = per_cfg.median(), per_cfg.quantile(0.25), per_cfg.quantile(0.75)
    return float(med), float(med - q1), float(q3 - med)


def acc_col(key, df):
    """Prefer the test-split read; fall back to the train read (old schema)."""
    test, train = f"acc_test_{key}", ("acc_original_after" if key == "original" else f"acc_{key}")
    if test in df and df[test].notna().any():
        return test
    return train if train in df else None


def house_legend(ax, title="Variant", handles=None):
    """House legend: outside right with a title (plot_experiments.py style)."""
    if handles is not None:
        ax.legend(handles=handles, title=title, bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        ax.legend(title=title, bbox_to_anchor=(1.02, 1), loc="upper left")


def annotate_bars(ax, fmt="{val:.2f}"):
    """Bold value labels above bars (plot_experiments.py style).

    Labels clear the whisker top, not the bar top: the error line otherwise
    runs through the digits. The white bbox keeps gridlines out of the text.
    """
    segs = [s for c in ax.collections if hasattr(c, "get_segments")
            for s in c.get_segments()]
    for p in ax.patches:
        h = p.get_height()
        if h != h:
            continue
        xc = p.get_x() + p.get_width() / 2.
        y = h
        for s in segs:
            if len(s) == 2 and abs(s[0][0] - xc) < 1e-6 and abs(s[1][0] - xc) < 1e-6:
                y = s[:, 1].max() if h >= 0 else s[:, 1].min()
        ax.annotate(fmt.format(val=h), (xc, y),
                    ha="center", va="bottom" if h >= 0 else "top",
                    xytext=(0, 5) if h >= 0 else (0, -15), textcoords="offset points",
                    fontsize=BAR_LABEL, fontweight="bold",
                    color="#222222",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))


def grouped_bars(ax, groups, series, df, title, ylabel):
    """series: list of (column, label). One bar group per entry in groups."""
    xs = np.arange(len(groups))
    width = 0.8 / max(len(series), 1)
    for i, (col, label) in enumerate(series):
        ys, lo, hi = [], [], []
        for g in groups:
            y, l, h = pooled(df[df["group"] == g], col)
            ys.append(y), lo.append(l), hi.append(h)
        ax.bar(xs + i * width - 0.4 + width / 2, ys, width,
               yerr=[lo, hi], label=label, color=COLORS[label],
               capsize=1.5, edgecolor="black", linewidth=0.6,
               error_kw={"lw": 0.7, "ecolor": "#333333", "zorder": 3})
    ax.set_xticks(xs)
    ax.set_xticklabels(groups, rotation=0)
    ax.set_title(title)
    ax.set_xlabel("Architecture")
    ax.set_ylabel(ylabel)
    annotate_bars(ax, "{val:.2f}")
    ax.margins(y=0.2)


def save(fig, out, name, col_labels=()):
    # reserve a bottom band for the combined legend so the SVG stays exactly
    # \linewidth wide and text renders 1:1 at 10pt
    plt.rcParams["figure.subplot.wspace"] = 0.42  # room for the shared column labels
    if fig.legends:
        plt.tight_layout(rect=(0, 0.135, 1, 1))
    else:
        plt.tight_layout()
    if col_labels:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        w_pt = fig.get_size_inches()[0] * 72
    for col_axes, text in col_labels:  # one shared y-label per column, after layout
        top, bot = col_axes[0].get_position(), col_axes[-1].get_position()
        tick_x = min(ax.get_tightbbox(r).x0 for ax in col_axes) / (fig.dpi / 72)
        x = (tick_x - 11) / w_pt  # clear of the widest tick label + own half-height
        fig.text(x, (top.y1 + bot.y0) / 2, text,
                 rotation=90, ha="center", va="center", fontsize=10)
    stem = os.path.join(out, os.path.splitext(name)[0])
    figure_style.save_figure(fig, stem)
    print(f"[OK] {stem}")


def long_frames(d, prefix):
    """Pool long-format side CSVs (robustness_curves_/corruption_); adds CFG cols."""
    frames = []
    for f in sorted(glob.glob(os.path.join(d, f"{prefix}_*.csv"))):
        stem = os.path.splitext(os.path.basename(f))[0]
        meta = parse_stem(stem[len(prefix) + 1:])
        if meta is None:
            continue
        try:
            df = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            continue
        if df.empty:
            continue
        # new schema reports quantization in the data ('precision' or 'quant' column);
        # old schema encoded it in the `_quant` filename suffix
        if "precision" in df.columns:
            df["quant"] = (df["precision"].astype(str).str.strip().str.lower()
                           .isin(["fp16", "quant", "true", "1"]))
        elif "quant" in df.columns:
            df["quant"] = (df["quant"].astype(str).str.strip().str.lower()
                           .isin(["fp16", "quant", "true", "1"]))
        for k, v in meta.items():
            if k == "quant" and "quant" in df.columns:
                continue
            df[k] = (v == "_quant") if k == "quant" else (int(v) if k in ("pre", "post") else v)
        frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else None


# =========================================================
# Q1 — representation
# =========================================================

def combined_size(n_rows):
    """Combined figure size: rows share axes, so height stays per-row compact."""
    return figure_style.ieee_size(1, 1.55 * n_rows + 0.55,
                                  draft_w_per_panel=10, draft_h=1.9 * n_rows + 0.8)


def ds_rows(df):
    """Datasets with data, top-to-bottom: CIFAR-10 then CIFAR-100."""
    return [ds for ds in ("Cifar10", "Cifar100") if (df["dataset"] == ds).any()]


def combined_size(n_rows):
    """Combined figure size: rows share axes, so height stays per-row compact."""
    return figure_style.ieee_size(1, 1.55 * n_rows + 0.55,
                                  draft_w_per_panel=10, draft_h=1.9 * n_rows + 0.8)


def ds_rows(df):
    """Datasets with data, top-to-bottom: CIFAR-10 then CIFAR-100."""
    return [ds for ds in ("Cifar10", "Cifar100") if (df["dataset"] == ds).any()]


def variant_handles(kind="line"):
    """Shared legend entries: one combined legend per figure."""
    if kind == "line":
        return [plt.Line2D([], [], color=COLORS[l], marker="o", markersize=4,
                           linewidth=1.8, label=l) for _, l in VARIANTS]
    return [plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[l],
                          edgecolor="black", linewidth=0.6, label=l)
            for _, l in VARIANTS]


def fig_legend(fig, handles, title):
    # bottom row: side placement wastes the whole strip below the legend
    fig.legend(handles=handles, title=title, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=len(handles))


def fig_cka(df, out):
    name = "fig_cka.pdf"
    rows = []
    for ds in ds_rows(df):
        sub = df[df["dataset"] == ds]
        series = [(c, l) for c, l in [("cka_unstructured", "IMP"), ("cka_collapsed", "Collapsed")]
                  if c in sub and sub[c].notna().any()]
        if series:
            rows.append((ds, series))
    if not rows:
        warn(name, "no CKA columns with data")
        return
    fig, axes = plt.subplots(len(rows), 1, figsize=combined_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    for r, (ds, series) in enumerate(rows):
        ax = axes[r][0]
        sub = df[df["dataset"] == ds]
        models = [m for m in MODEL_ORDER if (sub["arch"] == m).any()]
        sub = sub.assign(group=sub["arch"].map({m: m for m in models}))
        grouped_bars(ax, models, series, sub,
                     f"Feature Representation Similarity ({DS_LABELS[ds]})",
                     "Linear CKA against the control (1 = same features)")
        ax.set_ylabel("")
        ax.set_ylim(0, 1.15)
        if r < len(rows) - 1:  # shared x: keep only the bottom row's labels
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
    fig_legend(fig, [h for h in variant_handles("bar") if h.get_label() in
                     {l for _, l in rows[0][1]}], "Variant")
    save(fig, out, name, col_labels=[([axes[r][0] for r in range(len(rows))],
                                      "Linear CKA against the control (1 = same features)")])


def fig_robustness_curves(d, out):
    name = "fig_robustness_curves.pdf"
    df = long_frames(d, "robustness_curves")
    if df is None:
        warn(name, "no robustness_curves_*.csv (needs --analysis full)")
        return
    rows = ds_rows(df)
    attacks = ["FGSM", "PGD"]
    if df.empty or not rows:
        warn(name, "no curve rows")
        return
    fig, axes = plt.subplots(len(rows), len(attacks), figsize=combined_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    for r, ds in enumerate(rows):
        for c, atk in enumerate(attacks):
            ax = axes[r][c]
            sub = df[(df["dataset"] == ds) & (df["attack"] == atk)]
            for key, label in VARIANTS:
                s = sub[sub["model"] == key]
                if s.empty:
                    continue
                g = s.groupby("epsilon")["adv_acc"]
                med = g.median()
                ax.plot(med.index, med.values, marker="o", markersize=4, linewidth=1.8,
                        label=label, color=COLORS[label])
                ax.fill_between(med.index, g.quantile(0.25).values, g.quantile(0.75).values,
                                color=COLORS[label], alpha=0.15, linewidth=0)
            ax.set_title(f"{atk} ({DS_LABELS[ds]})")
            if c == 0:
                ax.set_ylabel("")
            if r == len(rows) - 1:
                ax.set_xlabel("Perturbation budget $\\varepsilon$")
            else:
                ax.tick_params(labelbottom=False)
            ax.margins(y=0.2)
    fig_legend(fig, variant_handles("line"), "Variant")
    save(fig, out, name, col_labels=[([axes[r][0] for r in range(len(rows))],
                                      "Test accuracy (fraction correct)")])


def fig_reliability(df, out):
    name = "fig_reliability.pdf"
    rows = ds_rows(df)
    metrics = [("ece", "Expected Calibration Error"), ("mce", "Maximum Calibration Error")]
    if df.empty or not rows:
        warn(name, "no ece_/mce_ columns (needs --analysis full)")
        return
    fig, axes = plt.subplots(len(rows), len(metrics), figsize=combined_size(len(rows)),
                             squeeze=False, sharex=True)
    drew = False
    for r, ds in enumerate(rows):
        sub = df[df["dataset"] == ds]
        for c, (metric, mlabel) in enumerate(metrics):
            ax = axes[r][c]
            series = [(f"{metric}_{k}", l) for k, l in VARIANTS
                      if f"{metric}_{k}" in sub and sub[f"{metric}_{k}"].notna().any()]
            if not series:
                ax.set_axis_off()
                continue
            sub2 = sub.assign(group=ds)
            xs = np.arange(len(series))
            width = 0.8 / len(series)
            for i, (col, label) in enumerate(series):
                y, lo, hi = pooled(sub2, col)
                ax.bar(i * width - 0.4 + width / 2, y, width, yerr=[[lo], [hi]],
                       color=COLORS[label], capsize=1.5, edgecolor="black", linewidth=0.6,
                       error_kw={"lw": 0.7, "ecolor": "#333333", "zorder": 3})
            ax.set_xticks(xs * width - 0.4 + width / 2)
            ax.set_xticklabels([l for _, l in series])
            ax.set_title(f"{mlabel} ({DS_LABELS[ds]})")
            if c == 0:
                ax.set_ylabel("")
            if r == len(rows) - 1:
                ax.set_xlabel("Variant", labelpad=6)
            else:
                ax.tick_params(labelbottom=True)  # categorical x reads better with labels
            annotate_bars(ax, "{val:.3f}")
            ax.margins(y=0.28)
            drew = True
    if not drew:
        plt.close(fig)
        warn(name, "no ece_/mce_ values for these datasets")
        return
    save(fig, out, name, col_labels=[([axes[r][0] for r in range(len(rows))],
                                      "Calibration error")])


def fig_calibration_diagram(d, out):
    name = "fig_calibration_diagram.pdf"
    df = long_frames(d, "calibration")
    if df is None:
        warn(name, "no calibration_*.csv")
        return
    df = df[~df["quant"]]
    rows = [ds for ds in ds_rows(df)
            if ((df["dataset"] == ds) & (df["n"] > 0)).any()]
    if not rows:
        warn(name, "no per-bin calibration rows")
        return
    fig, axes = plt.subplots(len(rows), 1, figsize=combined_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    for r, ds in enumerate(rows):
        ax = axes[r][0]
        sub = df[(df["dataset"] == ds) & (df["n"] > 0)]
        ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1.2, zorder=1)
        for key, label in VARIANTS:
            s = sub[sub["model"] == key]
            if s.empty:
                continue
            agg = s.groupby("bin_lo", observed=True).apply(
                lambda x: pd.Series({
                    "conf": (x["conf"] * x["n"]).sum() / x["n"].sum(),
                    "acc": (x["acc"] * x["n"]).sum() / x["n"].sum()}))
            ax.plot(agg["conf"], agg["acc"], marker="o", markersize=4, linewidth=1.8,
                    label=label, color=COLORS[label])
        ax.set_title(f"Reliability Diagram ({DS_LABELS[ds]})")
        if r < len(rows) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Mean confidence")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
    fig_legend(fig, variant_handles("line"), "Variant")
    save(fig, out, name, col_labels=[([axes[r][0] for r in range(len(rows))],
                                      "Observed accuracy")])


def fig_ood(df, out):
    name = "fig_ood.pdf"
    rows = ds_rows(df)
    rows = [ds for ds in rows if any(
        f"ood_auroc_{k}" in df and df.loc[df["dataset"] == ds, f"ood_auroc_{k}"].notna().any()
        for k, _ in VARIANTS)]
    if not rows:
        warn(name, "no ood_auroc_ columns (needs --analysis full; CIFAR only)")
        return
    fig, axes = plt.subplots(len(rows), 1, figsize=combined_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    for r, ds in enumerate(rows):
        ax = axes[r][0]
        sub = df[df["dataset"] == ds]
        series = [(f"ood_auroc_{k}", l) for k, l in VARIANTS
                  if f"ood_auroc_{k}" in sub and sub[f"ood_auroc_{k}"].notna().any()]
        sub = sub.assign(group=ds)
        xs = np.arange(len(series))
        width = 0.8 / len(series)
        for i, (col, label) in enumerate(series):
            y, lo, hi = pooled(sub, col)
            ax.bar(i * width - 0.4 + width / 2, y, width, yerr=[[lo], [hi]],
                   color=COLORS[label], capsize=1.5, edgecolor="black", linewidth=0.6,
                   error_kw={"lw": 0.7, "ecolor": "#333333", "zorder": 3})
        ax.set_xticks(xs * width - 0.4 + width / 2)
        ax.set_xticklabels([l for _, l in series])
        ax.set_title(f"Out-of-Distribution Detection ({DS_LABELS[ds]})")
        if r == len(rows) - 1:
            ax.set_xlabel("Variant", labelpad=6)
        else:
            ax.tick_params(labelbottom=True)  # categorical x reads better with labels
        ax.set_ylim(0.4, 1.1)
        annotate_bars(ax, "{val:.3f}")
        ax.margins(y=0.08)
    save(fig, out, name, col_labels=[([axes[r][0] for r in range(len(rows))],
                                      "Out-of-distribution AUROC")])


def fig_corruption(d, out):
    name = "fig_corruption.pdf"
    df = long_frames(d, "corruption")
    if df is None:
        warn(name, "no corruption_*.csv (needs --analysis full + --corruptions-dir)")
        return
    rows = ds_rows(df)
    if df.empty or not rows:
        warn(name, "no corruption rows")
        return
    per = df.groupby(CFG + ["model", "severity"], observed=True)["acc"].mean().reset_index()
    fig, axes = plt.subplots(len(rows), 1, figsize=combined_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    for r, ds in enumerate(rows):
        ax = axes[r][0]
        sub = per[per["dataset"] == ds]
        for key, label in VARIANTS:
            s = sub[sub["model"] == key]
            if s.empty:
                continue
            g = s.groupby("severity")["acc"]
            med = g.median()
            ax.plot(med.index, med.values, marker="o", markersize=4, linewidth=1.8,
                    label=label, color=COLORS[label])
            ax.fill_between(med.index, g.quantile(0.25).values, g.quantile(0.75).values,
                            color=COLORS[label], alpha=0.15, linewidth=0)
        ax.set_title(f"Accuracy Under Common Corruptions ({DS_LABELS[ds]})")
        if r < len(rows) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Corruption severity")
        ax.set_xticks(sorted(sub["severity"].dropna().unique()))
        ax.margins(y=0.2)
    fig_legend(fig, variant_handles("line"), "Variant")
    save(fig, out, name, col_labels=[([axes[r][0] for r in range(len(rows))],
                                      "Mean corruption accuracy")])


def fig_ptq(df, out):
    name = "fig_ptq.pdf"
    grid = {}
    for ds in ds_rows(df):
        sub = df[df["dataset"] == ds]
        fp32, fp16 = sub[~sub["quant"]], sub[sub["quant"]]
        if fp32.empty or fp16.empty:
            continue
        accs = [(k, l, acc_col(k, sub)) for k, l in VARIANTS]
        grid[(ds, 0)] = (fp32, fp16, [(k, l, c) for k, l, c in accs if c is not None])
        ener = [(k, l, f"j_per_img_saturated_{k}") for k, l in VARIANTS
                if f"j_per_img_saturated_{k}" in sub and sub[f"j_per_img_saturated_{k}"].notna().any()]
        grid[(ds, 1)] = (fp32, fp16, ener)
    rows = [ds for ds in ("Cifar10", "Cifar100")
            if (ds, 0) in grid and grid[(ds, 0)][2]]
    if not rows:
        warn(name, "needs both fp32 and _quant CSVs")
        return
    cols = [("Test Accuracy", "Test accuracy", "{val:.2f}"),
            ("Energy Cost per Image", "Energy cost per image (J)", "{val:.3g}")]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=combined_size(len(rows)),
                             squeeze=False, sharex=True)
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter
    for r, ds in enumerate(rows):
        for c, (title, _yl, fmt_s) in enumerate(cols):
            ax = axes[r][c]
            fp32, fp16, series = grid[(ds, c)]
            if not series:
                ax.set_axis_off()
                continue
            xs = np.arange(len(series))
            width = 0.38
            for j, (uni, tag, hatch, edge) in enumerate(
                    [(fp32, "FP32", "", "black"),
                     (fp16, "FP16 (after conversion)", "///", "#444444")]):
                ys, lo, hi = [], [], []
                for k, l, col in series:
                    y, lq, hq = pooled(uni, col)
                    ys.append(y), lo.append(lq), hi.append(hq)
                ax.bar(xs + j * width - width / 2, ys, width, yerr=[lo, hi],
                       color=[COLORS[l] for _, l, _ in series],
                       alpha=1.0 if j == 0 else 0.55, hatch=hatch,
                       capsize=1.5, edgecolor=edge, linewidth=0.6,
                       error_kw={"lw": 0.7, "ecolor": "#333333", "zorder": 3},
                       label=tag)
                if j == 0:  # annotate FP32 only: FP16 sits right beside it
                    annotate_bars(ax, fmt_s)
            ax.set_xticks(xs)
            ax.set_xticklabels([l for _, l, _ in series])
            ax.set_title(f"{title} ({DS_LABELS[ds]})")
            if r == len(rows) - 1:
                ax.set_xlabel("Variant", labelpad=6)
            else:
                ax.tick_params(labelbottom=True)  # categorical x reads better with labels
            ax.set_ylabel("")
            if c == 1:  # joule values are small; 3 significant digits keep ticks distinct
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))
            ax.margins(y=0.28)
    fig_legend(fig, [Patch(facecolor="white", edgecolor="black", label="FP32"),
                     Patch(facecolor="white", edgecolor="#444444", hatch="///",
                           alpha=0.55, label="FP16 (after conversion)")], "Precision")
    save(fig, out, name, col_labels=[
        ([axes[r][0] for r in range(len(rows))], "Test accuracy"),
        ([axes[r][1] for r in range(len(rows))], "Energy cost per image (J)")])

def fig_energy_transfer(df, out):
    name = "fig_energy_transfer.pdf"
    fig, ax = plt.subplots(figsize=figure_style.ieee_size(1, 3.2, draft_w_per_panel=8, draft_h=7))
    drew = False
    for key, label in [("collapsed", "Collapsed"), ("unstructured", "IMP")]:
        f, e = f"flops_{key}", f"energy_joules_{key}"
        if not all(c in df for c in (f, e, "flops_original", "energy_joules_original")):
            continue
        per = df.groupby(CFG, observed=True)[[f, e, "flops_original", "energy_joules_original"]].median()
        fr = per[f] / per["flops_original"].replace(0, np.nan)
        er = per[e] / per["energy_joules_original"].replace(0, np.nan)
        ok = fr.notna() & er.notna()
        if not ok.any():
            continue
        ax.scatter(1 - fr[ok], 1 - er[ok], s=30, alpha=0.7,
                   color=COLORS[label], label=label, linewidths=0)
        drew = True
    if not drew:
        warn(name, "no flops/energy pairs")
        plt.close(fig)
        return
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1.2, linestyle="--")
    ax.set_xlabel("FLOPs removed (fraction of control)")
    ax.set_ylabel("Joules removed (fraction of control)")
    ax.set_title("Energy Transferability \u2014 removed FLOPs vs removed joules")
    house_legend(ax)
    save(fig, out, name)


def fig_regime(df, out):
    """Regime map: does removed compute become removed joules/latency?"""
    name = "fig_regime.pdf"
    need = ["flops_collapsed", "flops_original", "j_per_img_saturated_collapsed",
            "j_per_img_saturated_original", "latency_ms_collapsed", "latency_ms_original"]
    if not all(c in df for c in need):
        warn(name, "missing flops/energy/latency columns")
        return
    per = df.groupby(CFG, observed=True)[need].median()
    fr = 1 - per["flops_collapsed"] / per["flops_original"].replace(0, np.nan)
    jr = per["j_per_img_saturated_collapsed"] / per["j_per_img_saturated_original"].replace(0, np.nan)
    lr = per["latency_ms_collapsed"] / per["latency_ms_original"].replace(0, np.nan)
    ok = fr.notna() & (jr.notna() | lr.notna())
    if not ok.any():
        warn(name, "no complete flops/energy/latency triples")
        return
    # overhead-dominated: FLOPs clearly reduced but the measured ratio did not follow
    over = ok & (fr >= 0.3) & ((jr >= 1.0) | (lr >= 1.0))
    fig, ax = plt.subplots(figsize=figure_style.ieee_size(1, 3.2, draft_w_per_panel=8, draft_h=7))
    for series, label, marker in [(jr, "energy cost per image", "o"), (lr, "latency", "s")]:
        good = ok & series.notna() & ~over
        bad = ok & series.notna() & over
        ax.scatter(fr[good], series[good], s=30, marker=marker, alpha=0.75,
                   color="#1f77b4", linewidths=0)
        ax.scatter(fr[bad], series[bad], s=45, marker=marker, alpha=0.9,
                   facecolors="none", edgecolors="#d62728", linewidths=1.1)
    for arch, row in per[ok].iterrows():
        ax.annotate(str(arch[0]).replace("_400MF", ""), (fr.loc[arch], jr.loc[arch]),
                    fontsize=BAR_LABEL, alpha=0.7, xytext=(2, 2),
                    textcoords="offset points")
    ax.axhline(1.0, color="#999999", linewidth=1.2, linestyle="--")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color="#1f77b4", label="energy cost per image"),
               plt.Line2D([], [], marker="s", linestyle="", color="#1f77b4", label="latency"),
               plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
                          markeredgecolor="#d62728", label="overhead-dominated")]
    house_legend(ax, title="Measurement", handles=handles)
    ax.set_xlabel("FLOPs removed (fraction of control)")
    ax.set_ylabel("Measured ratio vs control")
    ax.set_title("Regime Map \u2014 counted vs measured savings")
    ax.margins(x=0.08, y=0.1)
    save(fig, out, name)


def fig_efficiency(df, ds, out):
    name = f"fig_efficiency_{ds}.pdf"
    sub = df[df["dataset"] == ds]
    families = [("latency_ms", "Latency"), ("throughput_imgs", "Throughput"),
                ("flops", "FLOPs"), ("j_per_img_saturated", "Energy (J/image)"),
                ("storage_mb", "Storage"), ("feature_maps_mb", "Feat. maps"),
                ("peak_mem_mb", "Peak mem")]
    key2label = dict(VARIANTS)
    present = []  # (family_label, [(ratio_col, variant_key)]) — ratios assigned in one shot
    new_cols = {}
    for fam, flabel in families:
        cols = []
        for key, _ in VARIANTS[1:]:
            a, b = f"{fam}_{key}", f"{fam}_original"
            if a not in sub or b not in sub:
                continue
            rc = f"ratio_{fam}_{key}"
            new_cols[rc] = (pd.to_numeric(sub[a], errors="coerce")
                            / pd.to_numeric(sub[b], errors="coerce").replace(0, np.nan))
            cols.append((rc, key))
        if cols:
            present.append((flabel, cols))
    if new_cols:
        sub = pd.concat([sub, pd.DataFrame(new_cols, index=sub.index)], axis=1)
    present = [(flabel, [(rc, k) for rc, k in cols if sub[rc].notna().any()])
               for flabel, cols in present]
    present = [(flabel, cols) for flabel, cols in present if cols]
    if sub.empty or not present:
        warn(name, "no hardware metric columns with data")
        return
    fig, ax = plt.subplots(figsize=figure_style.ieee_size(1, 3.2, draft_w_per_panel=12, draft_h=7))
    xs = np.arange(len(present))
    width = 0.8 / 3
    for gi, (flabel, cols) in enumerate(present):
        for bi, (rc, key) in enumerate(cols):
            y, lo, hi = pooled(sub, rc)
            ax.bar(gi + bi * width - 0.4 + width / 2, y, width,
                   yerr=[[lo], [hi]], color=COLORS[key2label[key]],
                   label=key2label[key] if gi == 0 else None,
                   capsize=1.5, edgecolor="black", linewidth=0.6,
                   error_kw={"lw": 0.7, "ecolor": "#333333", "zorder": 3})
    ax.axhline(1.0, color="#999999", linewidth=1.2, linestyle="--")
    ax.set_xticks(xs)
    ax.set_xticklabels([f for f, _ in present], rotation=15, ha="right",
                       fontsize=BAR_LABEL)
    ax.set_xlabel("Hardware metric")
    ax.set_ylabel("Ratio vs control (1.0 = same as control)")
    ax.set_title(f"Hardware Efficiency \u2014 ratio vs control\n({DS_LABELS[ds]})")
    house_legend(ax)
    ax.margins(y=0.12)
    save(fig, out, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_dir", nargs="?", default=".")
    ap.add_argument("out_dir", nargs="?", default=None)
    ap.add_argument("--ieee", action="store_true",
                    help="IEEE production mode: Times 8pt, 600dpi PNG + vector PDF")
    args = ap.parse_args()
    out = args.out_dir or os.path.join(args.csv_dir, "dissertation_figs")
    figure_style.IEEE_MODE = args.ieee
    figure_style.configure_plot_style()  # re-apply with the IEEE flag set
    if args.ieee:  # figure text matches the paper: Times 10pt regular at 1:1 inclusion
        plt.rcParams.update({
            "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
            "xtick.labelsize": 10, "ytick.labelsize": 10,
            "legend.fontsize": 10, "legend.title_fontsize": 10,
            "font.weight": "normal", "axes.labelweight": "normal",
            "axes.titleweight": "bold",
        })
    os.makedirs(out, exist_ok=True)
    df = load_rows(args.csv_dir)
    if df is None:
        print(f"[WARN] no cka_results_*.csv rows in {args.csv_dir} — nothing to plot")
        return
    fig_cka(df, out)
    fig_robustness_curves(args.csv_dir, out)
    fig_reliability(df, out)
    fig_calibration_diagram(args.csv_dir, out)
    fig_ood(df, out)
    fig_corruption(args.csv_dir, out)
    fig_ptq(df, out)
    datasets = [ds for ds in DS_LABELS if (df["dataset"] == ds).any()]
    for ds in datasets:
        fig_efficiency(df, ds, out)
    fig_energy_transfer(df, out)
    fig_regime(df, out)


if __name__ == "__main__":
    main()
