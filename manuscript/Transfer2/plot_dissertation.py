"""Dissertation figure layer: vector figures from the cka_results CSVs.

One figure per proposed-work question (Q1 representation, Q2 attack,
Q3 quantization, Q4 resources): fig_cka, fig_robustness_curves,
fig_ood, fig_ptq, fig_efficiency_*, fig_energy_transfer, fig_regime.

Conventions (agreed 2026-12-21, after Steve's figure review):
  - Arms are Control / IMP / Collapsed (the retired L1-structural comparator is
    not plotted even where old CSVs carry its columns).
  - The quantized (FP16) arm rides its FP32 arm as an overlay -- dashes across
    bars, open markers on lines -- never a twin bar/line: quantization moves
    accuracy <= 0.12pp and twin series showed nothing.
  - Core figures render the recommended pre 100/post 300 regime only; run with
    --all-regimes for the 200/200 + 300/100 check figures (suffixed _checks).
  - Bar groups name their arms in place (direct labels), so no detached legend
    has to be decoded ("What is the blue?" -- Steve, 05:53).
  - Missing configs show a "sweep in progress" marker, never a silent gap.

All summaries are medians with IQR (pooled figures take each config's own median
first, then the spread across configs). Missing data means a skipped figure with
a [WARN]: no panel is ever drawn from thin air.

Row policy matches aggregate_results.py: verdict rows (no_collapsed_regions) are
not measurements and CPU rows shadowed by a GPU twin are dropped. `_None_`-token
control dirs carry pairing_flag=none_token_dir: flagged and counted in the run
summary, never silently dropped (their measured rows are valid; the flag names a
suspect control pairing, and the near-zero CKA tail is in the named-scorer family).

Usage: python plot_dissertation.py [csv_dir] [out_dir] [--ieee] [--proposal] [--all-regimes]
       (defaults: . and <csv_dir>/dissertation_figs; --ieee = IEEE production
        style; --proposal = Times 10pt at the proposal's 6.14in text width for
        \\includesvg; --all-regimes = the 200/200 + 300/100 check figures.)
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

VARIANTS = [("original", "Baseline"), ("unstructured", "IMP"),
            ("collapsed", "structured replacement")]
# House arm colors, structured replacement pushed to a saturated tab10 blue: the
# house gray-blue (#9aa0a6) was too close to the gray baseline to tell apart in
# print. Quantized arms are lighter tints of their FP32 arm. Every figure draws
# all four networks of the study -- IMP, IMP quantized, structured replacement,
# structured replacement quantized -- as explicitly labeled series (control is
# the baseline where the study measures against it).
QUANT_SUFFIX = " quantized"
COLORS = {"Baseline": "#999999", "IMP": "#2f9e44",
          "structured replacement": "#1f77b4",
          "IMP" + QUANT_SUFFIX: "#a1d99b",
          "structured replacement" + QUANT_SUFFIX: "#9ecae1"}
# (model key, is quantized, label) in the house arm order
ARMS = [("original", False, "Baseline"),
        ("unstructured", False, "IMP"),
        ("unstructured", True, "IMP" + QUANT_SUFFIX),
        ("collapsed", False, "structured replacement"),
        ("collapsed", True, "structured replacement" + QUANT_SUFFIX)]
ARM_LABELS = [label for _, _, label in ARMS]
QUANT_KEY = "quantized (FP16)"  # glyph label for the legacy family figures
BAR_LABEL = 8  # matches the paper body/caption text at 1:1 inclusion
ADV_EPS_TABLE = 0.02  # matched budget shown in the robustness table
REGIME_CORE = (100, 300)  # the recommended split; others go to the check figures
ALL_REGIMES = False  # set by --all-regimes in main()


def fig_name(base):
    """Check runs carry a _checks suffix so they never overwrite the core set."""
    return f"{base}{'_checks' if ALL_REGIMES else ''}.pdf"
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
              "(suspect control pairing; included, see aggregate_results.py)")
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
    test = ("acc_test_original_after" if key == "original" else f"acc_test_{key}")
    train = "acc_original_after" if key == "original" else f"acc_{key}"
    if test in df and df[test].notna().any():
        return test
    return train if train in df else None


def house_legend(ax, title="Model", handles=None):
    """House legend: outside right with a title (plot_experiments.py style)."""
    if handles is not None:
        ax.legend(handles=handles, title=title, bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        ax.legend(title=title, bbox_to_anchor=(1.02, 1), loc="upper left")


def annotate_bars(ax, fmt="{val:.2f}", prefixes=None):
    """Bold value labels above bars (plot_experiments.py style).

    prefixes maps bar-center x to (arm name, extra y offset): those bars read
    "IMP 0.09" instead of "0.09", answering "what is the blue?" at the data
    (Steve, 05:53); the offset staggers the two side-by-side labels apart.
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
        label = fmt.format(val=h)
        dy = 0
        for x0, (pre, off) in (prefixes or {}).items():
            if abs(xc - x0) < 1e-6:
                label, dy = f"{pre} {label}", off
        ax.annotate(label, (xc, y),
                    ha="center", va="bottom" if h >= 0 else "top",
                    xytext=(0, 5 + dy) if h >= 0 else (0, -15), textcoords="offset points",
                    fontsize=BAR_LABEL, fontweight="bold",
                    color="#222222",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))


def grouped_bars(ax, groups, series, df, title, ylabel, fmt="{val:.2f}", ticks=None):
    """series: list of (column, label). One bar group per entry in groups.

    ticks: optional list of columns aligned with series -- the FP16 arm rides
    its FP32 bar as a black dash (quantization is nearly free; twin bars showed
    nothing). The first group's bars carry their arm names in place, and groups
    without data get an explicit 'sweep in progress' marker.
    """
    xs = np.arange(len(groups))
    width = 0.8 / max(len(series), 1)
    has_data = {g: False for g in groups}
    prefixes = {}  # first drawn bar of each series carries the arm name
    for i, (col, label) in enumerate(series):
        ys, lo, hi = [], [], []
        for g in groups:
            y, l, h = pooled(df[df["group"] == g], col)
            ys.append(y), lo.append(l), hi.append(h)
            has_data[g] = has_data[g] or (y == y)
        x = xs + i * width - 0.4 + width / 2
        ax.bar(x, ys, width,
               yerr=[lo, hi], label=label, color=COLORS[label],
               capsize=1.5, edgecolor="black", linewidth=0.6,
               error_kw={"lw": 0.7, "ecolor": "#333333", "zorder": 3})
        if ticks:
            tcol = ticks[i]
            for xg, g in zip(x, groups):
                yq, _, _ = pooled(df[df["group"] == g], tcol)
                if yq == yq:
                    ax.plot([xg - width * 0.62, xg + width * 0.62], [yq, yq],
                            color="black", linewidth=1.2, zorder=6,
                            solid_capstyle="butt")
        for xg, y in zip(x, ys):
            if y == y and len(series) <= 2:
                # arm name rides the first bar's value label (a third tier would
                # climb out of the axes over tall bars; those figures use the legend)
                prefixes[xg] = (label, 16 * i)
                break
    for gi, g in enumerate(groups):  # missing configs marked, never silently absent
        if not has_data[g]:
            ax.annotate("sweep in\nprogress", (xs[gi], 0.04),
                        ha="center", va="bottom", fontsize=BAR_LABEL - 2,
                        color="#999999", style="italic")
    ax.set_xticks(xs)
    ax.set_xticklabels(groups, rotation=20, ha="right")  # long arch names must not collide
    ax.set_title(title)
    ax.set_xlabel("Architecture")
    ax.set_ylabel(ylabel)
    annotate_bars(ax, fmt, prefixes)
    ax.margins(y=0.2)


def save(fig, out, name, col_labels=(), row_labels=None, col_headers=None):
    # reserve a bottom band for the combined legend so the SVG stays exactly
    # \linewidth wide and text renders 1:1 at 10pt
    plt.rcParams["figure.subplot.wspace"] = 0.42  # room for the shared column labels
    top = 0.90 if col_headers else 1  # reserve a band for the column headers
    if fig.legends:
        n = max(len(leg.get_texts()) for leg in fig.legends)
        # band under the axes: one row per <=3 legend entries, taller if titled
        bottom = 0.135 if n <= 3 and not fig.legends[0].get_title().get_text() \
            else 0.22 if n > 3 else 0.17
        plt.tight_layout(rect=(0, bottom, 1, top))
    else:
        plt.tight_layout(rect=(0, 0, 1, top))
    if col_labels or row_labels:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        w_pt = fig.get_size_inches()[0] * 72
    for col_axes, text in col_labels:  # one shared y-label per column, after layout
        top, bot = col_axes[0].get_position(), col_axes[-1].get_position()
        tick_x = min(ax.get_tightbbox(r).x0 for ax in col_axes) / (fig.dpi / 72)
        x = (tick_x - 11) / w_pt  # clear of the widest tick label + own half-height
        fig.text(x, (top.y1 + bot.y0) / 2, text,
                 rotation=90, ha="center", va="center", fontsize=10)
    for ax, text in row_labels or ():  # model name in the left strip, per panel row
        p = ax.get_position()
        x = (ax.get_tightbbox(r).x0 / (fig.dpi / 72) - 20) / w_pt
        fig.text(x, (p.y0 + p.y1) / 2, text,
                 rotation=90, ha="center", va="center", fontsize=9)
    for ax, text in col_headers or ():  # dataset / attack header above each column
        p = ax.get_position()
        fig.text((p.x0 + p.x1) / 2, p.y1 + 0.012, text,
                 ha="center", va="bottom", fontsize=9)
    stem = os.path.join(out, os.path.splitext(name)[0])
    figure_style.save_figure(fig, stem)
    print(f"[OK] {stem}")


def long_frames(d, prefix):
    """Pool long-format side CSVs (robustness_curves_); adds CFG cols."""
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
# Q1: representation
# =========================================================

def combined_size(n_rows):
    """Combined figure size: rows share axes, so height stays per-row compact."""
    return figure_style.ieee_size(1, 1.55 * n_rows + 0.55,
                                  draft_w_per_panel=10, draft_h=1.9 * n_rows + 0.8)


def ds_rows(df):
    """Datasets with data, in DS_LABELS order (CIFAR-10, CIFAR-100, Tiny ImageNet)."""
    return [ds for ds in DS_LABELS if (df["dataset"] == ds).any()]


REGIME_ORDER = [(100, 300), (200, 200), (300, 100)]


def split_rows(df):
    """(dataset, pre, post) rows with data: dataset-major, then training regime.

    Core figures render the recommended split only (--all-regimes for the rest).
    """
    regimes = REGIME_ORDER if ALL_REGIMES else [REGIME_CORE]
    out = []
    for ds in DS_LABELS:
        sub = df[df["dataset"] == ds]
        for pre, post in regimes:
            if ((sub["pre"] == pre) & (sub["post"] == post)).any():
                out.append((ds, pre, post))
    return out


def row_title(label, ds, pre, post):
    tail = f"{DS_LABELS[ds]} · {pre}/{post}"
    return f"{label} · {tail}" if label else tail


def variant_handles(kind="line"):
    """Shared legend entries: one handle per named network, quantized arms
    carrying the quantized glyph (open marker + dash / hatch)."""
    if kind == "line":
        return [plt.Line2D([], [], color=COLORS[l],
                           marker="s" if q else "o", markersize=4,
                           linestyle="--" if q else "-",
                           markerfacecolor="none" if q else COLORS[l],
                           linewidth=1.5, label=l)
                for _, q, l in ARMS]
    return [plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[l],
                          hatch="///" if q else None,
                          edgecolor="black", linewidth=0.6, label=l)
            for _, q, l in ARMS]


def net_bar_panel(ax, sub, cols, fmt):
    """One bar per named network (control + the four study arms); the quantized
    arms carry a hatch. The shared bottom legend names every bar -- full arm
    names do not fit as tick labels at panel width. Empty panels get the marker.
    """
    xs = np.arange(len(cols))
    has = False
    for i, (label, col) in enumerate(cols):
        y, lo, hi = pooled(sub, col)
        if y != y:
            continue
        has = True
        ax.bar(xs[i], y, 0.62, yerr=[[lo], [hi]], color=COLORS[label],
               hatch="///" if QUANT_SUFFIX in label else None,
               capsize=1.5, edgecolor="black", linewidth=0.6,
               error_kw={"lw": 0.7, "ecolor": "#333333", "zorder": 3})
    if not has:
        sweep_marker(ax)
        return
    annotate_bars(ax, fmt)
    ax.set_xticks(xs)
    ax.tick_params(labelbottom=False)
    ax.margins(x=0.2)


def fig_legend(fig, handles, title):
    # bottom row: side placement wastes the whole strip below the legend.
    # <=3 entries per row: five full arm names in one row grow past \linewidth
    fig.legend(handles=handles, title=title, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 3))



def grid_rows(df):
    """(model, (pre, post)) rows for the per-model panels, MODEL_ORDER kept.

    Core figures cover the recommended split only; --all-regimes adds the
    200/200 and 300/100 check rows (files get the _checks suffix).
    """
    regimes = REGIME_ORDER if ALL_REGIMES else [REGIME_CORE]
    return [(m, reg) for reg in regimes for m in MODEL_ORDER
            if ((df["arch"] == m) & (df["pre"] == reg[0]) & (df["post"] == reg[1])).any()]


def grid_size(n_rows):
    """Per-model grids: one compact row per model at the proposal's text width."""
    return figure_style.ieee_size(1, 1.05 * n_rows + 0.45)


def row_tag(model, pre, post):
    return model if not ALL_REGIMES else f"{model} \u00b7 {pre}/{post}"


def sweep_marker(ax):
    # ax.text, not annotate: Annotation positions via data coords and ignores
    # the transform kwarg, which flung markers off-panel on the epsilon grids
    ax.text(0.5, 0.04, "sweep in\nprogress", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=BAR_LABEL - 2,
            color="#999999", style="italic")

def fig_cka(df, out):
    name = fig_name("fig_cka")
    # one panel per architecture and dataset; the takeaway lives in the caption.
    # CKA is measured against the control, so the four study networks are the bars.
    df = df.copy()
    for key, quant, label in ARMS[1:]:
        c = f"cka_{key}"
        if c in df:
            df[label] = df[c].where(df["quant"] == quant)
    arms = [(label, label) for _, _, label in ARMS[1:]]
    rows = [t for t in grid_rows(df) if any(
        label in df and
        df.loc[(df["arch"] == t[0]) & (df["pre"] == t[1][0]) & (df["post"] == t[1][1]),
               label].notna().any()
        for label, _ in arms)]
    cols = [ds for ds in DS_LABELS if (df["dataset"] == ds).any()]
    if not rows or not cols:
        warn(name, "no CKA columns with data")
        return
    fig, axes = plt.subplots(len(rows), len(cols), figsize=grid_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    for r, (m, (pre, post)) in enumerate(rows):
        for c, ds in enumerate(cols):
            ax = axes[r][c]
            sub = df[(df["arch"] == m) & (df["dataset"] == ds)
                     & (df["pre"] == pre) & (df["post"] == post)]
            net_bar_panel(ax, sub, arms, "{val:.2f}")
            ax.set_ylim(0, 1.12)
    fig_legend(fig, variant_handles("bar")[1:], None)  # CKA is measured vs control
    save(fig, out, name,
         row_labels=[(axes[r][0], row_tag(m, pre, post))
                     for r, (m, (pre, post)) in enumerate(rows)],
         col_headers=[(axes[0][c], DS_LABELS[ds]) for c, ds in enumerate(cols)])

def fig_robustness_curves(d, out):
    name = fig_name("fig_robustness_curves")
    df = long_frames(d, "robustness_curves")
    if df is None:
        warn(name, "no robustness_curves_*.csv (needs --analysis full)")
        return
    df = df.assign(arch=df["arch"].str.replace("cka_results_", "", regex=False))
    rows = grid_rows(df)
    cols = [(ds, atk) for ds in DS_LABELS for atk in ("FGSM", "PGD")
            if (df["dataset"] == ds).any()]
    if df.empty or not rows or not cols:
        warn(name, "no curve rows")
        return
    fig, axes = plt.subplots(len(rows), len(cols), figsize=grid_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    drawn = set()
    for r, (m, (pre, post)) in enumerate(rows):
        for c, (ds, atk) in enumerate(cols):
            ax = axes[r][c]
            sub = df[(df["arch"] == m) & (df["dataset"] == ds)
                     & (df["pre"] == pre) & (df["post"] == post)
                     & (df["attack"] == atk)]
            has = False
            for key, quant, label in ARMS:
                s = sub[(sub["model"] == key) & (sub["quant"] == quant)]
                if s.empty:
                    continue
                g = s.groupby("epsilon")["adv_acc"]
                med = g.median()
                drawn.add(label)
                has = True
                if quant:  # quantized arm: dashed with open squares
                    ax.plot(med.index, med.values, marker="s", markersize=3.5,
                            linestyle="--", linewidth=1.5,
                            markerfacecolor="none", markeredgecolor=COLORS[label],
                            markeredgewidth=1.2, color=COLORS[label], label=label)
                else:
                    ax.plot(med.index, med.values, marker="o", markersize=3,
                            linewidth=1.5, label=label, color=COLORS[label])
                    ax.fill_between(med.index, g.quantile(0.25).values,
                                    g.quantile(0.75).values,
                                    color=COLORS[label], alpha=0.15, linewidth=0)
            if not has:
                sweep_marker(ax)
            ax.axvline(ADV_EPS_TABLE, color="#999999", linestyle=":", linewidth=1.1)
            ax.set_xticks([0.005, 0.02, 0.05])
            ax.set_xticklabels(["0.005", "0.02", "0.05"])
            ax.tick_params(labelbottom=r == len(rows) - 1)
            ax.margins(y=0.2)
    fig_legend(fig, [h for h in variant_handles("line") if h.get_label() in drawn],
               "each marker: one white-box attack with that model's own gradients (not transfer)")
    save(fig, out, name,
         row_labels=[(axes[r][0], row_tag(m, pre, post))
                     for r, (m, (pre, post)) in enumerate(rows)],
         col_headers=[(axes[0][c], f"{DS_LABELS[ds]} \u00b7 {atk}")
                      for c, (ds, atk) in enumerate(cols)])

def fig_reliability(df, out):
    name = fig_name("fig_reliability")
    # ECE (left) and MCE (right) per architecture and network, fp32 arms only:
    # one bar per cell of tab:reliability_preliminary, same rep medians.
    df = df[~df["quant"]].copy()
    rows = split_rows(df)
    metrics = [("ece", "Expected Calibration Error"), ("mce", "Maximum Calibration Error")]
    if df.empty or not rows or not any(
            f"{m}_{k}" in df and df[f"{m}_{k}"].notna().any()
            for m, _ in metrics for k, _ in VARIANTS):
        warn(name, "no ece_/mce_ columns (needs --analysis full)")
        return
    fig, axes = plt.subplots(len(rows), len(metrics), figsize=grid_size(len(rows)),
                             squeeze=False, sharex=True)
    for r, (ds, pre, post) in enumerate(rows):
        sub = df[(df["dataset"] == ds) & (df["pre"] == pre) & (df["post"] == post)]
        groups = [m for m in MODEL_ORDER if (sub["arch"] == m).any()]
        for c, (metric, _mlabel) in enumerate(metrics):
            grouped_bars(axes[r][c], groups,
                         [(f"{metric}_{k}", l) for k, l in VARIANTS],
                         sub.assign(group=sub["arch"]),
                         row_title("", ds, pre, post), "",
                         fmt="{val:.3f}")
    fig_legend(fig, [h for h in variant_handles("bar")
                     if h.get_label() in {l for _, l in VARIANTS}], "Model")
    save(fig, out, name,
         col_labels=[([axes[r][0] for r in range(len(rows))], "ECE (lower is better)"),
                     ([axes[r][1] for r in range(len(rows))], "MCE (lower is better)")],
         col_headers=[(axes[0][0], "Expected Calibration Error"),
                      (axes[0][1], "Maximum Calibration Error")])


def fig_calibration_diagram(d, out):
    name = fig_name("fig_calibration_diagram")
    df = long_frames(d, "calibration")
    if df is None:
        warn(name, "no calibration_*.csv")
        return
    df = df[~df["quant"]]  # fp32 arms only, matching tab:reliability_preliminary
    rows = [(ds, pre, post) for ds, pre, post in split_rows(df)
            if ((df["dataset"] == ds) & (df["pre"] == pre)
                & (df["post"] == post) & (df["n"] > 0)).any()]
    if df.empty or not rows:
        warn(name, "no per-bin calibration rows")
        return
    fig, axes = plt.subplots(len(rows), 1, figsize=combined_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    drew = set()
    for r, (ds, pre, post) in enumerate(rows):
        ax = axes[r][0]
        sub = df[(df["dataset"] == ds) & (df["pre"] == pre)
                 & (df["post"] == post) & (df["n"] > 0)]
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
            drew.add(label)
        ax.set_title(row_title("Reliability Diagram", ds, pre, post))
        if r == len(rows) - 1:
            ax.set_xlabel("Mean confidence")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
    if not drew:
        plt.close(fig)
        warn(name, "no per-bin calibration rows")
        return
    fig_legend(fig, [h for h in variant_handles("line") if h.get_label() in drew], "Model")
    save(fig, out, name, col_labels=[
        ([axes[r][0] for r in range(len(rows))], "Observed accuracy")])


def fig_ood(df, out):
    name = fig_name("fig_ood")
    # one panel per architecture and dataset; one bar per named network
    df = df.copy()
    for key, quant, label in ARMS:
        c = f"ood_auroc_{key}"
        if c in df:
            df[label] = df[c].where(df["quant"] == quant)
    arms = [(label, label) for _, _, label in ARMS]
    rows = [t for t in grid_rows(df) if any(
        label in df and
        df.loc[(df["arch"] == t[0]) & (df["pre"] == t[1][0]) & (df["post"] == t[1][1]),
               label].notna().any()
        for label, _ in arms)]
    cols = [ds for ds in DS_LABELS if any(
        label in df and df.loc[df["dataset"] == ds, label].notna().any()
        for label, _ in arms)]
    if not rows or not cols:
        warn(name, "no ood_auroc_ columns (needs --analysis full; CIFAR only)")
        return
    fig, axes = plt.subplots(len(rows), len(cols), figsize=grid_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    for r, (m, (pre, post)) in enumerate(rows):
        for c, ds in enumerate(cols):
            ax = axes[r][c]
            sub = df[(df["arch"] == m) & (df["dataset"] == ds)
                     & (df["pre"] == pre) & (df["post"] == post)]
            net_bar_panel(ax, sub, arms, "{val:.3f}")
            ax.set_ylim(0.4, 1.1)
            ax.axhline(0.5, color="#999999", linewidth=1.2, linestyle="--")
            ax.text(0.98, 0.51, "chance", ha="right", va="bottom",
                    transform=ax.transAxes, fontsize=BAR_LABEL, color="#666666")
    fig_legend(fig, variant_handles("bar"), None)
    save(fig, out, name,
         row_labels=[(axes[r][0], row_tag(m, pre, post))
                     for r, (m, (pre, post)) in enumerate(rows)],
         col_headers=[(axes[0][c], DS_LABELS[ds]) for c, ds in enumerate(cols)])

def fig_corruption(d, out):
    name = fig_name("fig_corruption")
    df = long_frames(d, "corruption")
    if df is None:
        warn(name, "no corruption_*.csv (needs --analysis full + --corruptions-dir)")
        return
    rows = split_rows(df)
    if df.empty or not rows:
        warn(name, "no corruption rows")
        return
    # mean accuracy over the 15 corruption types, at each severity level
    per = df.groupby(CFG + ["model", "severity"], observed=True)["acc"].mean().reset_index()
    fig, axes = plt.subplots(len(rows), 1, figsize=combined_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    drawn = set()
    for r, (ds, pre, post) in enumerate(rows):
        ax = axes[r][0]
        sub = per[(per["dataset"] == ds) & (per["pre"] == pre) & (per["post"] == post)]
        has = False
        for key, quant, label in ARMS:
            s = sub[(sub["model"] == key) & (sub["quant"] == quant)]
            if s.empty:
                continue
            g = s.groupby("severity")["acc"]
            med = g.median()
            drawn.add(label)
            has = True
            if quant:  # quantized arm: dashed with open squares
                ax.plot(med.index, med.values, marker="s", markersize=3.5,
                        linestyle="--", linewidth=1.5,
                        markerfacecolor="none", markeredgecolor=COLORS[label],
                        markeredgewidth=1.2, color=COLORS[label], label=label)
            else:
                ax.plot(med.index, med.values, marker="o", markersize=3,
                        linewidth=1.5, label=label, color=COLORS[label])
                ax.fill_between(med.index, g.quantile(0.25).values,
                                g.quantile(0.75).values,
                                color=COLORS[label], alpha=0.15, linewidth=0)
        if not has:
            sweep_marker(ax)
        ax.set_title(row_title("Accuracy Under Common Corruptions", ds, pre, post))
        ax.set_xticks(sorted(sub["severity"].dropna().unique()))
        ax.tick_params(labelbottom=r == len(rows) - 1)
        ax.margins(y=0.2)
    if not drawn:
        plt.close(fig)
        warn(name, "no corruption rows")
        return
    axes[-1][0].set_xlabel("Corruption severity")
    fig_legend(fig, [h for h in variant_handles("line") if h.get_label() in drawn], "Model")
    save(fig, out, name, col_labels=[
        ([axes[r][0] for r in range(len(rows))], "Mean corruption accuracy")])


def fig_ptq(df, out):
    name = fig_name("fig_ptq")
    # one panel per architecture and dataset, one bar per named network;
    # accuracy only -- the energy panel was the resource study's ask
    # (Sec. 7.4 stays commented out)
    df = df.copy()
    for key, quant, label in ARMS:
        c = acc_col(key, df)
        if c:
            df[label] = df[c].where(df["quant"] == quant)
    arms = [(label, label) for _, _, label in ARMS]
    rows = grid_rows(df)
    cols = [ds for ds in DS_LABELS if (df["dataset"] == ds).any()]
    if not rows or not cols:
        warn(name, "no accuracy rows")
        return
    fig, axes = plt.subplots(len(rows), len(cols), figsize=grid_size(len(rows)),
                             squeeze=False, sharex=True, sharey=True)
    for r, (m, (pre, post)) in enumerate(rows):
        for c, ds in enumerate(cols):
            ax = axes[r][c]
            sub = df[(df["arch"] == m) & (df["dataset"] == ds)
                     & (df["pre"] == pre) & (df["post"] == post)]
            net_bar_panel(ax, sub, arms, "{val:.2f}")
            ax.margins(y=0.28)
    fig_legend(fig, variant_handles("bar"), None)
    save(fig, out, name,
         row_labels=[(axes[r][0], row_tag(m, pre, post))
                     for r, (m, (pre, post)) in enumerate(rows)],
         col_headers=[(axes[0][c], DS_LABELS[ds]) for c, ds in enumerate(cols)])

def fig_energy_transfer(df, out):
    name = fig_name("fig_energy_transfer")
    regimes = split_rows(df)
    if not regimes:
        warn(name, "no rows")
        return
    fig, axes = plt.subplots(len(regimes), 1, figsize=combined_size(len(regimes)),
                             squeeze=False, sharex=True, sharey=True)
    drew = False
    for r, (ds, pre, post) in enumerate(regimes):
        ax = axes[r][0]
        sub = df[(df["dataset"] == ds) & (df["pre"] == pre) & (df["post"] == post)]
        for key, label in [("collapsed", "structured replacement"), ("unstructured", "IMP")]:
            f, e = f"flops_{key}", f"energy_joules_{key}"
            if not all(c in sub for c in (f, e, "flops_original", "energy_joules_original")):
                continue
            for q, suffix in ((False, ""), (True, QUANT_SUFFIX)):
                per = sub[sub["quant"] == q].groupby(CFG, observed=True)[[f, e, "flops_original", "energy_joules_original"]].median()
                fr = per[f] / per["flops_original"].replace(0, np.nan)
                er = per[e] / per["energy_joules_original"].replace(0, np.nan)
                ok = fr.notna() & er.notna()
                if not ok.any():
                    continue
                if q:  # quantized arm: open squares over the same family color
                    ax.scatter(1 - fr[ok], 1 - er[ok], s=34, marker="s",
                               facecolors="none", edgecolors=COLORS[label],
                               linewidths=1.2, label=QUANT_KEY)
                else:
                    ax.scatter(1 - fr[ok], 1 - er[ok], s=30, alpha=0.75, marker="o",
                               color=COLORS[label], linewidths=0, label=label)
                for cfg, x, y in zip(per.index[ok.to_numpy()], (1 - fr[ok]), (1 - er[ok])):
                    if not q:  # arch labels on the fp32 points only, halves the clutter
                        ax.annotate(str(cfg[0]).replace("_400MF", ""), (x, y),
                                    fontsize=BAR_LABEL, alpha=0.6, xytext=(2, 2),
                                    textcoords="offset points")
                drew = True
        ax.plot([0, 1], [0, 1], color="#999999", linewidth=1.2, linestyle="--")
        ax.set_ylabel("")
        ax.set_title(row_title("Energy Transferability", ds, pre, post))
        ax.margins(x=0.08, y=0.1)
    if not drew:
        plt.close(fig)
        warn(name, "no flops/energy pairs")
        return
    axes[-1][0].set_xlabel("Counted FLOPs removed (fraction of control)")
    fig_legend(fig, [h for h in variant_handles("line")
                     if h.get_label() in ("IMP", "structured replacement", QUANT_KEY)], "Model")
    save(fig, out, name, col_labels=[
        ([axes[r][0] for r in range(len(regimes))], "Joules removed (fraction of control)")])


def fig_regime(df, out):
    """Regime map: does removed compute become removed joules/latency?"""
    name = fig_name("fig_regime")
    need = ["flops_collapsed", "flops_original", "j_per_img_saturated_collapsed",
            "j_per_img_saturated_original", "latency_ms_collapsed", "latency_ms_original"]
    if not all(c in df for c in need):
        warn(name, "missing flops/energy/latency columns")
        return
    regimes = split_rows(df)
    if not regimes:
        warn(name, "no rows")
        return
    fig, axes = plt.subplots(len(regimes), 1, figsize=combined_size(len(regimes)),
                             squeeze=False, sharex=True, sharey=True)
    drew = False
    for r, (ds, pre, post) in enumerate(regimes):
        ax = axes[r][0]
        sub = df[(df["dataset"] == ds) & (df["pre"] == pre) & (df["post"] == post)]
        per = sub.groupby(CFG, observed=True)[need].median()
        fr = 1 - per["flops_collapsed"] / per["flops_original"].replace(0, np.nan)
        jr = per["j_per_img_saturated_collapsed"] / per["j_per_img_saturated_original"].replace(0, np.nan)
        lr = per["latency_ms_collapsed"] / per["latency_ms_original"].replace(0, np.nan)
        ok = fr.notna() & (jr.notna() | lr.notna())
        if not ok.any():
            ax.set_axis_off()
            continue
        # overhead-dominated: FLOPs removed but this measured cost did not follow
        qmask = np.array([bool(ix[4]) for ix in per.index])
        for series, label, marker in [(jr, "energy cost per image", "o"), (lr, "latency", "s")]:
            over = ok & series.notna() & (fr > 0) & (series >= 1.0)
            good = ok & series.notna() & ~over
            for hollow in (False, True):  # hollow = the quantized (FP16) config
                sel = np.asarray(good) & (qmask == hollow)
                if not sel.any():
                    continue
                ax.scatter(np.asarray(fr)[sel], np.asarray(series)[sel],
                           s=34 if hollow else 30, marker=marker,
                           facecolors="none" if hollow else "#1f77b4",
                           edgecolors="#1f77b4" if hollow else "none",
                           linewidths=1.2 if hollow else 0, alpha=0.85)
            ax.scatter(fr[over], series[over], s=45, marker=marker, alpha=0.9,
                       facecolors="none", edgecolors="#d62728", linewidths=1.1)
        for arch, row in per[ok].iterrows():
            ax.annotate(str(arch[0]).replace("_400MF", ""), (fr.loc[arch], jr.loc[arch]),
                        fontsize=BAR_LABEL, alpha=0.7, xytext=(2, 2),
                        textcoords="offset points")
        ax.axhline(1.0, color="#999999", linewidth=1.2, linestyle="--")
        ax.set_ylabel("")
        ax.set_title(row_title("Regime Map \u2014 counted vs measured savings", ds, pre, post))
        ax.margins(x=0.08, y=0.1)
        drew = True
    if not drew:
        plt.close(fig)
        warn(name, "no complete flops/energy/latency triples")
        return
    axes[-1][0].set_xlabel("FLOPs removed (fraction of control)")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color="#1f77b4", label="energy cost per image"),
               plt.Line2D([], [], marker="s", linestyle="", color="#1f77b4", label="latency"),
               plt.Line2D([], [], marker="s", linestyle="", markerfacecolor="none",
                          markeredgecolor="#1f77b4", label=QUANT_KEY),
               plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
                          markeredgecolor="#d62728", label="overhead-dominated")]
    fig_legend(fig, handles, "Measurement")
    save(fig, out, name, col_labels=[
        ([axes[r][0] for r in range(len(regimes))],
         "Measured ratio vs control (below 1.0 = saving)")])


def fig_efficiency(df, ds, out):
    name = fig_name(f"fig_efficiency_{ds}")
    regimes = [(pre, post) for d2, pre, post in split_rows(df) if d2 == ds]
    if not regimes:
        warn(name, f"no rows for {ds}")
        return
    families = [("latency_ms", "Latency"), ("throughput_imgs", "Throughput"),
                ("flops", "FLOPs"), ("j_per_img_saturated", "Energy (J/image)"),
                ("storage_mb", "Storage"), ("feature_maps_mb", "Feat. maps"),
                ("peak_mem_mb", "Peak mem")]
    key2label = dict(VARIANTS)
    fig, axes = plt.subplots(len(regimes), 1, figsize=combined_size(len(regimes)),
                             squeeze=False)  # no sharex: metric sets can differ per row
    drew = False
    for r, (pre, post) in enumerate(regimes):
        ax = axes[r][0]
        sub = df[(df["dataset"] == ds) & (df["pre"] == pre) & (df["post"] == post)]
        present = []  # (family_label, [(ratio_col, variant_key)]): ratios assigned in one shot
        new_cols = {}
        for fam, flabel in families:
            cols = []
            for key, _ in VARIANTS[1:]:
                for q, suffix in ((False, ""), (True, QUANT_SUFFIX)):
                    a, b = f"{fam}_{key}", f"{fam}_original"
                    if fam == "flops" and key == "unstructured":
                        # hardware count; flops_unstructured is theoretical sparsity
                        a = "flops_unstructured_measured"
                    if a not in sub or b not in sub:
                        continue
                    rc = f"ratio_{fam}_{key}{suffix}"
                    sq = sub[sub["quant"] == q]
                    new_cols[rc] = (pd.to_numeric(sq[a], errors="coerce")
                                    / pd.to_numeric(sq[b], errors="coerce").replace(0, np.nan))
                    cols.append((rc, key, suffix))
            if cols:
                present.append((flabel, cols))
        if new_cols:
            sub = pd.concat([sub, pd.DataFrame(new_cols, index=sub.index)], axis=1)
        present = [(flabel, [(rc, k, sfx) for rc, k, sfx in cols if sub[rc].notna().any()])
                   for flabel, cols in present]
        present = [(flabel, cols) for flabel, cols in present if cols]
        if sub.empty or not present:
            ax.set_axis_off()
            continue
        xs = np.arange(len(present))
        width = 0.8 / 2  # one bar per family; the FP16 value rides it as a dash
        for gi, (flabel, cols) in enumerate(present):
            bars = [(rc, key) for rc, key, sfx in cols if sfx == ""]
            ticks = {key: rc for rc, key, sfx in cols if sfx == QUANT_SUFFIX}
            for bi, (rc, key) in enumerate(bars):
                y, lo, hi = pooled(sub, rc)
                x = gi + bi * width - 0.4 + width / 2
                ax.bar(x, y, width,
                       yerr=[[lo], [hi]], color=COLORS[key2label[key]],
                       label=key2label[key] if gi == 0 else None,
                       capsize=1.5, edgecolor="black", linewidth=0.6,
                       error_kw={"lw": 0.7, "ecolor": "#333333", "zorder": 3})
                yq, _, _ = pooled(sub, ticks[key]) if key in ticks else (np.nan, 0, 0)
                if yq == yq:
                    ax.plot([x - width * 0.62, x + width * 0.62], [yq, yq],
                            color="black", linewidth=1.2, zorder=6,
                            solid_capstyle="butt")
        ax.axhline(1.0, color="#999999", linewidth=1.2, linestyle="--")
        ax.set_xticks(xs)
        ax.set_xticklabels([f for f, _ in present], rotation=15, ha="right",
                           fontsize=BAR_LABEL)
        ax.set_ylabel("")
        ax.set_title(row_title("Hardware Efficiency \u2014 ratio vs control", ds, pre, post))
        if r == len(regimes) - 1:
            ax.set_xlabel("Hardware metric")
        ax.margins(y=0.12)
        drew = True
    if not drew:
        plt.close(fig)
        warn(name, "no hardware metric columns with data")
        return
    fig_legend(fig, [h for h in variant_handles("bar")
                     if h.get_label() in ("IMP", "structured replacement", QUANT_KEY)], "Model")
    save(fig, out, name, col_labels=[
        ([axes[r][0] for r in range(len(regimes))],
         "Ratio vs control (1.0 = same, below 1.0 = saving)")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_dir", nargs="?", default=".")
    ap.add_argument("out_dir", nargs="?", default=None)
    ap.add_argument("--ieee", action="store_true",
                    help="IEEE production mode: Times 8pt, 600dpi PNG + vector PDF")
    ap.add_argument("--proposal", action="store_true",
                    help="proposal mode: Times 10pt at the proposal's 6.14in text "
                         "width, SVG text as paths for \\includesvg")
    ap.add_argument("--all-regimes", action="store_true",
                    help="also render the 200/200 + 300/100 rows (files get a "
                         "_checks suffix; core figures show pre 100/post 300)")
    args = ap.parse_args()
    global ALL_REGIMES, BAR_LABEL
    ALL_REGIMES = args.all_regimes
    out = args.out_dir or os.path.join(args.csv_dir, "dissertation_figs")
    figure_style.IEEE_MODE = args.ieee
    figure_style.PROPOSAL_MODE = args.proposal
    figure_style.configure_plot_style()  # re-apply with the mode flags set
    BAR_LABEL = figure_style.bar_label_size()
    if args.ieee or args.proposal:  # figure text matches the body: Times 10pt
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
        print(f"[WARN] no cka_results_*.csv rows in {args.csv_dir}: nothing to plot")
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
