#!/usr/bin/env python
# make_figures.py -- paper figure/table suite for the layer collapse compression
# study (llm_collapse). Reads run artifacts offline, degrades gracefully when
# fields are missing (older runs lack newer fields), and writes figures + tables
# under paper_assets.
#
# Usage: ../../.env/bin/python make_figures.py [--runs runs]
#        [--out paper_assets] [--include-toy]
# Toy/smoke/demo runs stay out of the paper outputs; if a figure has no other
# data it is drawn from toy runs with a "(toy runs)" suptitle note instead.
import argparse
import json
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_benchmarks import hellaswag_acc

HERE = Path(__file__).resolve().parent
INCLUDE_TOY = False  # set by main() from --include-toy


# ---------------------------------------------------------------- collection

def is_toy(path: Path, cfg: dict) -> bool:
    """Toy/smoke/demo runs are test scaffolding, not paper evidence."""
    model = (cfg.get("model") or "").lower()
    return model.startswith("toy") or path.parent.name.startswith(("smoke", "demo"))


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        print(f"[make_figures] skip {path}: {e}")
        return None


def _bench_metrics(side: dict):
    """Benchmark metrics that exist for one side (old runs only time forward)."""
    b = (side or {}).get("benchmark", {}) or {}
    out = {}
    for key in ("decode_toks_per_s", "peak_mem_mb", "forward_ms"):
        if isinstance(b.get(key), (int, float)):
            out[key] = b[key]
    return out


def _acc(side: dict, task: str):
    b = (side or {}).get(task) or {}
    return b.get("acc") if isinstance(b, dict) else None


def collapse_records(runs: Path):
    recs = []
    for report in sorted(runs.glob("*/report.json")):
        if re.search(r"_np\d+_gen\d+", report.parent.name):
            continue  # generation-audit re-run: metrics duplicate the base run
        if re.search(r"_si[a-z]+(?=_|$)", report.parent.name):
            continue  # improved-init candidate: enters the paper only on promotion
        d = _load(report)
        if d is None:
            continue
        cfg = d.get("config", {})
        base, coll = d.get("baseline", {}), d.get("collapsed", {})
        coll_rep = d.get("collapse", {})
        merge = coll_rep.get("merge") or cfg.get("merge") or "?"
        repl = cfg.get("replacement")
        if repl:
            arm = "replacement:" + repl.split(".")[-1]
        elif merge.startswith("replacement:"):
            arm = "replacement:" + merge.split(":")[-1].split(".")[-1]
        else:
            arm = merge
        arm = f"{arm} ({cfg.get('span_policy', '?')})"
        if cfg.get("span_policy") == "shortgpt":
            family = "bi"
        elif cfg.get("surrogate_ratio"):
            family = "surrogate"
        elif cfg.get("collapse_mode") == "drop":
            family = "drop"
        elif not repl and merge == "mean":
            family = "merge"
        else:
            family = "other"
        ft = d.get("finetune", {}) or {}
        recs.append({
            "run": report.parent.name,
            "model": cfg.get("model", "?"),
            "seed": cfg.get("seed", 42),
            "is_toy": is_toy(report, cfg),
            "held_out": bool((d.get("eval_source") or {}).get("held_out")),
            "arm": arm,
            "span_policy": cfg.get("span_policy", ""),
            "variance_tol": cfg.get("variance_tol"),
            "x1": d.get("param_reduction"),
            "ppl_before": base.get("perplexity", {}).get("ppl"),
            "ppl_after": coll.get("perplexity", {}).get("ppl"),
            "delta_ppl": d.get("delta_ppl"),
            "params_saved": (d.get("resource_reduction", {}) or {}).get(
                "params", d.get("param_reduction")),
            "fwd_ms_saved": (d.get("resource_reduction", {}) or {}).get("forward_ms"),
            "bench_before": _bench_metrics(base),
            "bench_after": _bench_metrics(coll),
            "hellaswag": hellaswag_acc((d.get("zero_shot", {}) or {}).get("collapsed")),
            "family": family,
            "trainable": cfg.get("finetune_trainable"),
            "fit_steps": cfg.get("fit_steps", 0),
            "surrogate_ratio": cfg.get("surrogate_ratio") or 0.0,
            # run-name minus the seed suffix: identifies the multi-seed cell
            "cell": re.sub(r"_s\d{2}(?=_|$)", "", report.parent.name),
            "hs_before": _acc((d.get("zero_shot", {}) or {}).get("baseline"),
                              "hellaswag"),
            "hs_after": _acc((d.get("zero_shot", {}) or {}).get("collapsed"),
                             "hellaswag"),
            "mmlu_before": _acc((d.get("zero_shot", {}) or {}).get("baseline"),
                                "mmlu"),
            "mmlu_after": _acc((d.get("zero_shot", {}) or {}).get("collapsed"),
                               "mmlu"),
            "losses": ft.get("losses"),
        })
    return recs


# ------------------------------------------------------------------ helpers

def pick(records):
    """Paper runs first; fall back to toy runs when there are none. Real runs
    whose perplexity is not held out are never plotted: that is memorization,
    not quality (see the module docstring)."""
    if INCLUDE_TOY:
        return records
    paper = [r for r in records if not r["is_toy"] and r["held_out"]]
    return paper if paper else [r for r in records if r["is_toy"]]


def toy_note(*groups):
    """True when everything shown is toy or not held out (non-paper runs)."""
    all_recs = [r for g in groups for r in g]
    return bool(all_recs) and all(r["is_toy"] or not r["held_out"] for r in all_recs)


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = statistics.mean(vals)
    return m, (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def grouped(recs, keyfn):
    groups = {}
    for r in recs:
        groups.setdefault(keyfn(r), []).append(r)
    return groups


def fmt_pm(mean, std, fmt="{:.2f}"):
    """Value formatted as mean ± std, or "-" when nothing to show."""
    if mean is None:
        return "-"
    if std is None or std == 0:
        return fmt.format(mean)
    return f"{fmt.format(mean)} ± {fmt.format(std)}"


def save(fig, stem, out_dir):
    paths = []
    for ext in (".png", ".pdf"):
        p = out_dir / (stem + ext)
        fig.savefig(p, dpi=150)
        paths.append(str(p))
    plt.close(fig)
    print("[make_figures] wrote " + " ".join(paths))


# ----------------------------------------------------------------- figures

PAPER_MODELS = [("tinyllama-1.1b", "TinyLlama-1.1B"),
                ("qwen2.5-3b", "Qwen2.5-3B"),
                ("qwen2.5-7b", "Qwen2.5-7B"),
                ("qwen2.5-14b", "Qwen2.5-14B")]
FAMILY_STYLE = {  # one visual identity per arm, shared by every figure
    "surrogate": ("#1f77b4", "o", "fitted surrogate"),
    "drop": ("#ff7f0e", "s", "drop"),
    "merge": ("#2ca02c", "^", "merge"),
    "bi": ("#d62728", "D", "ShortGPT BI"),
}
CHANCE = 0.25  # 4-choice accuracy of a model that has lost the capability


def _paper_rows(recs):
    """Headline rows only: paper models, the paper recipe, the four arms."""
    out = []
    for r in recs:
        if r["is_toy"] or not r["held_out"]:
            continue
        if r["model"] not in dict(PAPER_MODELS) or r["family"] not in FAMILY_STYLE:
            continue
        if r["trainable"] != "norm,bias":  # the paper's recovery recipe
            continue
        if r["family"] in ("surrogate", "merge") and r["fit_steps"] != 300:
            continue
        if r["family"] == "surrogate" and r["surrogate_ratio"] != 0.25:
            continue  # the operating point; sr0.5 is an ablation
        out.append(r)
    return out


def _headline_cells(rows):
    """One cell per (model, arm): the one with the most seeds (the paper's
    headline operating point). Multi-dose ablations never win this."""
    best = {}
    for r in rows:
        k = (r["model"], r["family"])
        g = best.setdefault(k, [])
        g.append(r)
    out = []
    for (model, fam), g in best.items():
        cells = grouped(g, lambda r: r["cell"])
        out.append(max(cells.values(), key=len))
    return out


def fig1_quality_compression(recs, out_dir):
    """Quality-compression frontier: one panel per model scale. At a given
    dose the fitted surrogate pays the least perplexity; ShortGPT BI's dose
    curve (connected) is far steeper."""
    rows = [r for r in _paper_rows(recs) if r["delta_ppl"] is not None]
    if not rows:
        print("[make_figures] fig1_quality_compression: no data")
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.7), sharex=True)
    for ax, (model, label) in zip(axes.flat, PAPER_MODELS):
        sel = [r for r in rows if r["model"] == model]
        if not sel:
            ax.set_axis_off()
            continue
        YMAX = 12.0  # cap the range: near-cliff merge points (dpl 60+) squash the panel
        for fam, (color, marker, name) in FAMILY_STYLE.items():
            pts = []
            for dose, g in grouped([r for r in sel if r["family"] == fam],
                                   lambda r: r["params_saved"]).items():
                m, s = mean_std([r["delta_ppl"] for r in g])
                pts.append((100.0 * dose, m, s))
            pts.sort()
            if not pts:
                continue
            vis = [(x, min(y, YMAX), min(e, YMAX)) for x, y, e in pts]
            ax.errorbar([p[0] for p in vis], [p[1] for p in vis],
                        yerr=[p[2] for p in vis], color=color, marker=marker,
                        ms=6, capsize=3,
                        ls="none" if len(pts) == 1 else ("--" if fam == "bi" else "-"),
                        lw=1.4,
                        label=name if ax is axes.flat[0] else None)
            for (x, y, _), (_, y_raw, _) in zip(vis, pts):
                if y_raw > YMAX:  # arrow + value = point sits above the visible range
                    ax.annotate("", (x, YMAX - 0.15), xytext=(x, YMAX - 1.0),
                                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))
                    ax.annotate(f"{y_raw:.0f}", (x, YMAX - 1.1), fontsize=7,
                                color=color, ha="center", va="top")
        ax.set_title(label, fontsize=11)
        ax.set_ylim(-0.5, YMAX)
        ax.grid(alpha=0.25)
        ax.set_ylabel("$\\Delta$ perplexity (capped at 12)", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("parameters removed (%)", fontsize=10)
    handles, labels_ = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=4, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Quality vs. compression (lower $\\Delta$ppl is better)",
                 fontsize=10, y=0.955, color="0.35")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig1_quality_compression", out_dir)


def fig2_capability_cliff(recs, out_dir):
    """MMLU before/after per scale vs. HellaSwag. At 3B+ every operator
    drives MMLU to chance level while HellaSwag degrades but stays far
    above it. Before = same model pre-compression."""
    rows = _paper_rows(recs)
    heads = [g for g in _headline_cells(rows)
             if any(r["mmlu_after"] is not None for r in g)]
    if not heads:
        print("[make_figures] fig2_capability_cliff: no data")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.1))
    for ax, key, title in ((ax1, "mmlu", "MMLU"), (ax2, "hs", "HellaSwag")):
        for i, (model, label) in enumerate(PAPER_MODELS):
            g = [r for cell in heads for r in cell if r["model"] == model]
            if not g:
                continue
            b, bs = mean_std([r[f"{key}_before"] for r in g])
            if b is not None:
                ax.errorbar([i - 0.26], [b], yerr=[bs], fmt="o", color="0.45",
                            ms=7, capsize=3, label="before compression"
                            if (ax, i) == (ax1, 0) else None)
            for j, (fam, (color, marker, name)) in enumerate(FAMILY_STYLE.items()):
                vals = [r[f"{key}_after"] for r in g if r["family"] == fam]
                m, s = mean_std(vals)
                if m is None:
                    continue
                off = -0.02 + 0.11 * j
                ax.errorbar([i + off], [m], yerr=[s], fmt=marker, color=color,
                            ms=7, capsize=3, label=name if i == 0 else None)
        ax.axhline(CHANCE, color="crimson", ls="--", lw=1,
                   label="chance (0.25)" if ax is ax1 else None)
        ax.set_xticks(range(len(PAPER_MODELS)))
        ax.set_xticklabels([lbl.rsplit("-", 1)[-1] for _, lbl in PAPER_MODELS],
                           fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("zero-shot accuracy", fontsize=10)
        ax.grid(alpha=0.25, axis="y")
        ax.set_ylim(0.15, 0.85)
    handles, labels_ = ax1.get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=3, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    save(fig, "fig2_capability_cliff", out_dir)


def fig3_seed_stability(recs, out_dir):
    """One thing: how much of a single-seed number is noise. Headline cells
    only, one panel per scale, mean +- std over seeds as horizontal bars."""
    rows = [r for r in _paper_rows(recs) if r["delta_ppl"] is not None]
    heads = [g for g in _headline_cells(rows) if len(g) >= 2]
    if not heads:
        print("[make_figures] fig3_seed_stability: no data")
        return
    models = [(m, lbl) for m, lbl in PAPER_MODELS
              if any(r["model"] == m for g in heads for r in g)]
    fig, axes = plt.subplots(1, len(models), figsize=(2.35 * len(models), 3.1),
                             sharey=True, squeeze=False)
    axes = axes[0]
    xmax = 0.0
    for ax, (model, label) in zip(axes, models):
        g = [r for cell in heads for r in cell if r["model"] == model]
        fams = [f for f in FAMILY_STYLE if any(r["family"] == f for r in g)]
        for y, fam in enumerate(fams):
            color, marker, name = FAMILY_STYLE[fam]
            cell = [r for r in g if r["family"] == fam]
            m, s = mean_std([r["delta_ppl"] for r in cell])
            dose, _ = mean_std([r["params_saved"] for r in cell])
            ax.errorbar([m], [y], xerr=[s], fmt=marker, color=color, ms=9,
                        capsize=4, elinewidth=2.5)
            ax.annotate(f"$\\pm${s:.2f}\n@{100 * dose:.0f}% dose, n={len(cell)}",
                        (m + s, y), xytext=(6, 0), textcoords="offset points",
                        fontsize=7.5, color="0.3", va="center")
            xmax = max(xmax, m + s)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels([FAMILY_STYLE[f][2] for f in fams], fontsize=8.5)
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.25, axis="x")
        ax.set_xlabel("$\\Delta$ perplexity", fontsize=9)
    for ax in axes:
        ax.set_xlim(-0.5, xmax * 1.75)
    fig.supylabel("mean $\\pm$ std over seeds", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig3_seed_stability", out_dir)


def fig4_recovery(recs, out_dir):
    """One thing: the shared recovery recipe behaves alike for every arm --
    the loss falls steadily and no arm diverges. Per-step mean over seeds,
    rolling-median smoothed (the raw loss is heavy-tailed)."""
    rows = [r for r in _paper_rows(recs) if r.get("losses")]
    heads = _headline_cells(rows)
    if not heads:
        print("[make_figures] fig4_recovery: no data")
        return

    def smooth(vals, w=50):
        return [statistics.median(vals[max(0, i - w // 2): i + w // 2 + 1])
                for i in range(len(vals))]

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.4), sharex=True, sharey=True)
    for ax, (model, label) in zip(axes.flat, PAPER_MODELS):
        for fam, (color, marker, name) in FAMILY_STYLE.items():
            curves = [r["losses"] for cell in heads for r in cell
                      if r["model"] == model and r["family"] == fam]
            if not curves:
                continue
            n = min(len(c) for c in curves)
            mean = [statistics.mean(c[i] for c in curves) for i in range(n)]
            ax.plot(range(n), smooth(mean), color=color, lw=1.8,
                    label=name if ax is axes.flat[0] else None)
        ax.set_title(label, fontsize=11)
        ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("recovery step", fontsize=9.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("training loss (smoothed)", fontsize=9.5)
    handles, labels_ = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=len(handles), fontsize=9.5,
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig4_recovery", out_dir)


def fig5_efficiency(recs, out_dir):
    """One thing: removed layers convert parameter savings into resource
    savings. One panel per requested quantity: forward-pass latency
    (measured), FLOPs per token (estimated from parameter counts), and energy
    per token (estimated from decode time at constant power)."""
    rows = [r for r in _paper_rows(recs)
            if r["family"] in ("surrogate", "drop", "merge")]
    heads = _headline_cells(rows)
    data = {}
    for cell in heads:
        for r in cell:
            b, c = r["bench_before"], r["bench_after"]
            if not (b.get("forward_ms") and c.get("forward_ms")):
                continue
            d = data.setdefault((r["model"], r["family"]),
                                {"lat": [], "flops": [], "energy": []})
            d["lat"].append(100 * r["fwd_ms_saved"])
            d["flops"].append(100 * r["params_saved"])  # whole layers: FLOPs ~ params
            if b.get("decode_toks_per_s") and c.get("decode_toks_per_s"):
                # energy/token at constant power is proportional to decode time/token
                d["energy"].append(100 * (1 - b["decode_toks_per_s"]
                                          / c["decode_toks_per_s"]))
    if not data:
        print("[make_figures] fig5_efficiency: no data")
        return
    arms = [f for f in ("surrogate", "drop", "merge") if f in FAMILY_STYLE]
    specs = [("lat", "(a) Forward latency, measured", (-40, 55)),
             ("flops", "(b) FLOPs per token, estimated", (-2, 30)),
             ("energy", "(c) Energy per token, estimated", (-55, 95))]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.0))
    for ax, (key, title, (lo, hi)) in zip(axes, specs):
        ax.set_ylim(lo, hi)
        ax.axhline(0, color="0.5", lw=0.7, zorder=1)
        for i, (model, _) in enumerate(PAPER_MODELS):
            for j, fam in enumerate(arms):
                vals = data.get((model, fam), {}).get(key)
                if not vals:
                    continue
                m, s = mean_std(vals)
                color, marker, name = FAMILY_STYLE[fam]
                x = i - 0.25 + 0.25 * j
                off = m < lo or m > hi
                y = min(max(m, lo), hi)
                ax.bar([x], [y], width=0.22, color=color, alpha=0.85,
                       edgecolor="white", linewidth=0.5, zorder=2)
                if off:  # house style: cap the axis, annotate the true value
                    ax.annotate(f"{m:+.0f}", xy=(x, y),
                                xytext=(x - 0.14, lo + 4), textcoords="data",
                                ha="right", va="bottom", fontsize=7.5,
                                arrowprops=dict(arrowstyle="-|>", color="0.35",
                                                lw=0.8))
                elif s:
                    ax.errorbar([x], [m], yerr=[s], fmt="none", ecolor="0.25",
                                capsize=2.5, lw=1.0, zorder=3)
        ax.set_xticks(range(len(PAPER_MODELS)))
        ax.set_xticklabels([lbl.rsplit("-", 1)[-1] for _, lbl in PAPER_MODELS],
                           fontsize=8.5)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=0.2, axis="y", zorder=0)
    axes[0].set_ylabel("reduction vs. control (%)", fontsize=8.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_STYLE[f][0])
               for f in arms]
    fig.legend(handles, [FAMILY_STYLE[f][2] for f in arms], loc="upper center",
               ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig5_efficiency", out_dir)


# ------------------------------------------------------------------- tables

XTRA_INST = [  # (cells.tsv column, label, color, marker) -- fig6 series
    ("d_mmlu", "MMLU", "#555555", "x"),
    ("d_mathqa", "MathQA", "#1f77b4", "o"),
    ("d_boolq", "BoolQ", "#ff7f0e", "s"),
    ("d_tqa", "TruthfulQA MC1", "#2ca02c", "^"),
    ("d_logiqa", "LogiQA", "#9467bd", "v"),
    ("d_blimp", "BLiMP", "#8c564b", "D"),
]
LADDER_3B = [  # (label, dose, required name substrings, forbidden)
    ("6.6%", 0.066, ["_ft500_"], ["kdo"]),
    ("19.9% / 500", 0.199, ["_ft500_"], ["kdo"]),
    ("19.9% / 500+KL", 0.199, ["_ft500_", "kdo0.5_np8"], []),
    ("19.9% / 1000+KL", 0.199, ["_ft1000_", "kdo0.5_np8"], []),
    ("19.9% / 2000+KL", 0.199, ["_ft2000_", "kdo0.5_np8"], []),
]
USABLE_CELLS = [("1.1B", 0.100), ("3B", 0.066), ("7B", 0.081), ("14B", 0.046)]


def fig6_extended(cells, out_dir):
    """Delta accuracy (points) on the likelihood-scored instruments from the
    extra_bench sidecars: the 3B recovery ladder (left) and the usable
    operating point per scale (right). MMLU is the reference surface of fig2.
    Rows without a sidecar carry empty d_* cells and are skipped."""
    def sel(model, dose, need, forbid):
        out = []
        for r in cells:
            if r.get("model") != model or not r.get("d_mathqa"):
                continue
            try:
                if abs(float(r["dose"]) - dose) > 0.006:
                    continue
            except (KeyError, ValueError):
                continue
            if not all(s in r["run"] for s in need):
                continue
            if any(s in r["run"] for s in forbid):
                continue
            out.append(r)
        return out

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.1))
    ok = False
    for ax, points, xlabel in (
            (ax1, [(lbl, sel("qwen2.5-3b", d, need, forbid))
                   for lbl, d, need, forbid in LADDER_3B],
             "3B cell (dose / recovery steps)"),
            (ax2, [(lbl, sel(f"qwen2.5-{lbl.lower()}" if lbl != "1.1B"
                             else "tinyllama-1.1b", d, [], []))
                   for lbl, d in USABLE_CELLS],
             "usable operating point")):
        for key, label, color, marker in XTRA_INST:
            xs, ys, es = [], [], []
            for i, (lbl, g) in enumerate(points):
                vals = [float(r[key]) for r in g if r.get(key)]
                if not vals:
                    continue
                m, s = mean_std(vals)
                xs.append(i)
                ys.append(m)
                es.append(s or 0.0)
                ok = True
            if xs:
                ax.errorbar(xs, ys, yerr=es, fmt=marker, color=color, ms=6,
                            capsize=3, lw=1.2, label=label)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xticks(range(len(points)))
        ax.set_xticklabels([lbl for lbl, _ in points], fontsize=8)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("$\\Delta$ accuracy (points)", fontsize=10)
        ax.grid(alpha=0.25, axis="y")
    if not ok:
        print("[make_figures] fig6_extended: no data")
        plt.close(fig)
        return
    handles, labels_ = ax1.get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=6, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "fig6_extended_instruments", out_dir)


def _tex_escape(text: str) -> str:
    for ch, rep in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                    ("_", r"\_"), ("#", r"\#"), ("±", r"$\pm$")):
        text = text.replace(ch, rep)
    return text


def write_table(stem, caption, headers, rows, out_dir):
    """Markdown + a standalone-compilable booktabs LaTeX table."""
    if not rows:
        print(f"[make_figures] {stem}: no data")
        return
    md = (["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
          + ["| " + " | ".join(row) + " |" for row in rows])
    md_path = out_dir / (stem + ".md")
    md_path.write_text(f"# {caption}\n\n" + "\n".join(md) + "\n")

    spec = "l" + "r" * (len(headers) - 1)
    lines = [r"\documentclass{article}", r"\usepackage{booktabs}",
             r"\usepackage[margin=1in]{geometry}", r"\begin{document}",
             r"\begin{table}[ht]", r"\centering",
             f"\\caption{{{_tex_escape(caption)}}}",
             f"\\label{{tab:{stem}}}",
             f"\\begin{{tabular}}{{{spec}}}", r"\toprule",
             " & ".join(_tex_escape(h) for h in headers) + r" \\",
             r"\midrule"]
    lines += [" & ".join(_tex_escape(c) for c in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}",
              r"\end{document}"]
    tex_path = out_dir / (stem + ".tex")
    tex_path.write_text("\n".join(lines) + "\n")
    print(f"[make_figures] wrote {tex_path} {md_path}")


def table1_main(recs, out_dir):
    """Main collapse comparison, mean ± std over seeds. Strictly paper runs:
    a table must never fall back to toy or non-held-out numbers."""
    rows = []
    paper = [r for r in recs if not r["is_toy"] and r["held_out"]]
    for (model, arm), g in sorted(grouped(paper, lambda r: (r["model"], r["arm"])).items()):
        cells = [model, arm]
        for field, fmt in (("ppl_before", "{:.2f}"), ("ppl_after", "{:.2f}"),
                           ("delta_ppl", "{:.2f}"), ("params_saved", "{:.1%}"),
                           ("fwd_ms_saved", "{:.1%}"), ("hellaswag", "{:.3f}")):
            m, s = mean_std([r.get(field) for r in g])
            cells.append(fmt_pm(m, s, fmt) if m is not None else "-")
        cells.append(str(len(g)))
        rows.append(cells)
    headers = ["model", "arm", "ppl before", "ppl after", "delta ppl",
               "params saved", "fwd ms saved", "hellaswag acc after", "seeds n"]
    write_table("table1_main", "Layer collapse compression: quality vs. savings "
                "(mean ± std over seeds).", headers, rows, out_dir)


# --------------------------------------------------------------------- main

def main():
    global INCLUDE_TOY
    p = argparse.ArgumentParser(
        description="Build the paper figures/tables from existing run artifacts.")
    p.add_argument("--runs", default=str(HERE / "runs"))
    p.add_argument("--out", default=str(HERE / "paper_assets"))
    p.add_argument("--include-toy", action="store_true",
                   help="also plot toy/smoke/demo runs alongside paper runs")
    a = p.parse_args()
    INCLUDE_TOY = a.include_toy

    out = Path(a.out)
    figs_dir, tabs_dir = out / "figures", out / "tables"
    figs_dir.mkdir(parents=True, exist_ok=True)
    tabs_dir.mkdir(parents=True, exist_ok=True)

    recs = collapse_records(Path(a.runs))
    print(f"[make_figures] {len(recs)} collapse runs")

    steps = [
        ("fig1_quality_compression", lambda: fig1_quality_compression(recs, figs_dir)),
        ("fig2_capability_cliff", lambda: fig2_capability_cliff(recs, figs_dir)),
        ("fig3_seed_stability", lambda: fig3_seed_stability(recs, figs_dir)),
        ("fig4_recovery", lambda: fig4_recovery(recs, figs_dir)),
        ("fig5_efficiency", lambda: fig5_efficiency(recs, figs_dir)),
        ("table1_main", lambda: table1_main(recs, tabs_dir)),
    ]
    for name, fn in steps:
        try:
            fn()
        except Exception as e:  # keep going: one bad figure must not kill the suite
            print(f"[make_figures] {name}: failed: {e}")


if __name__ == "__main__":
    main()
