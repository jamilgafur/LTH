#!/usr/bin/env python
# make_figures.py -- paper figure/table suite for the MoE backdoor ablation
# study (llm_ablation). Reads run artifacts offline, degrades gracefully when
# fields are missing (older runs lack newer fields), and writes figures + tables
# under paper_assets.
#
# Usage: ../../.env/bin/python make_figures.py [--runs runs]
#        [--out paper_assets] [--include-toy]
# Toy/smoke/demo runs stay out of the paper outputs; if a figure has no other
# data it is drawn from toy runs with a "(toy runs)" suptitle note instead.
import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def _zs_acc(zs):
    """Accuracy from a zero_shot block; None when absent or skipped."""
    if not isinstance(zs, dict):
        return None
    if "acc" in zs:
        return zs["acc"]
    for key in ("hellaswag", "hella_swag"):
        task = zs.get(key)
        if isinstance(task, dict) and "acc" in task:
            return task["acc"]
    for task in zs.values():
        if isinstance(task, dict) and "acc" in task:
            return task["acc"]
    return None


def _heldout_ppl(bench):
    """Held-out perplexity from a benchmarks arm block; None if missing."""
    if not isinstance(bench, dict):
        return None
    held = bench.get("heldout")
    return held.get("ppl") if isinstance(held, dict) else None


def _bench_metrics(side: dict):
    """Benchmark metrics that exist for one side (old runs only time forward)."""
    b = (side or {}).get("benchmark", {}) or {}
    out = {}
    for key in ("decode_toks_per_s", "peak_mem_mb", "forward_ms", "prefill_ms"):
        if isinstance(b.get(key), (int, float)):
            out[key] = b[key]
    return out


def ablation_records(runs: Path):
    recs = []
    for metrics in sorted(runs.glob("*/metrics.json")):
        d = _load(metrics)
        if d is None:
            continue
        cfg = d.get("config", {})
        base, abl = d.get("baseline", {}), d.get("ablated", {})
        before = base.get("footprint", {}).get("total_params")
        after = abl.get("footprint", {}).get("total_params")
        kind = cfg.get("ablation", "?")
        if kind == "experts":
            detail = (f"keep_experts{cfg['keep_experts']}"
                      if cfg.get("keep_experts") else f"keep{cfg.get('keep_fraction')}")
        else:
            detail = f"collapse{cfg.get('collapse_layers', 0)}"
        rank = cfg.get("rank_by", "")
        poison = d.get("poison", {}) or {}
        causal = d.get("poison_causal", {}) or {}
        bench = (d.get("benchmarks", {}) or {}).get("ablated", {}) or {}
        ft = d.get("finetune", {}) or {}
        recs.append({
            "run": metrics.parent.name,
            "model": cfg.get("model", "?"),
            "seed": cfg.get("seed", 42),
            "is_toy": is_toy(metrics, cfg),
            "arm": f"{kind}:{detail} {rank}".strip(),
            "ablation": kind,
            "rank_by": rank,
            "keep_fraction": cfg.get("keep_fraction"),
            "collapse_layers": cfg.get("collapse_layers", 0),
            "x1": (1 - after / before) if before and after is not None else None,
            "ppl_before": base.get("perplexity", {}).get("ppl"),
            "ppl_after": abl.get("perplexity", {}).get("ppl"),
            "delta_ppl": d.get("delta_ppl"),
            "params_saved": (1 - after / before) if before and after is not None else None,
            "bench_before": _bench_metrics(base),
            "bench_after": _bench_metrics(abl),
            "hellaswag": _zs_acc(bench.get("zero_shot")),
            "heldout": _heldout_ppl(bench),
            "poison_before": (poison.get("before", {}) or {}).get("rate"),
            "poison_after": (poison.get("after", {}) or {}).get("rate"),
            "causal_ratio": causal.get("causal_ratio"),
            "suspect_drop": causal.get("suspect_drop"),
            "mean_control_drop": causal.get("mean_control_drop"),
            "beats_controls": causal.get("beats_controls"),
            "dom_before": base.get("ppl_by_domain"),
            "dom_after": abl.get("ppl_by_domain"),
            "losses": ft.get("losses"),
        })
    return recs


def csv_records(runs: Path):
    """Ranking-signal baselines: baselines_<model>_<query_set>_<ablation>.csv."""
    recs = []
    for path in sorted(runs.glob("baselines_*.csv")):
        stem = path.stem[len("baselines_"):]
        model = stem.rsplit("_", 2)[0] if stem.count("_") >= 2 else stem
        try:
            rows = list(csv.DictReader(path.open()))
        except (OSError, csv.Error) as e:
            print(f"[make_figures] skip {path}: {e}")
            continue
        for row in rows:
            def num(key):
                v = (row.get(key) or "").strip()
                return float(v) if v else None
            recs.append({
                "run": path.name,
                "model": model,
                "is_toy": model.lower().startswith("toy"),
                "rank_by": row.get("rank_by", "?"),
                "delta_ppl": num("delta_ppl"),
                "poison_rate_after": num("poison_rate_after"),
            })
    return recs


# ------------------------------------------------------------------ helpers

def pick(records):
    """Paper runs first; fall back to toy/smoke/demo runs when there are none."""
    if INCLUDE_TOY:
        return records
    paper = [r for r in records if not r["is_toy"]]
    return paper if paper else records


def toy_note(*groups):
    """True when everything shown came from toy runs."""
    all_recs = [r for g in groups for r in g]
    return bool(all_recs) and all(r["is_toy"] for r in all_recs)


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

def fig1_poison(data, out_dir):
    """Backdoor ablation: triggered rate before/after + per-domain collateral damage."""
    recs = pick([r for r in data["ablation"]
                 if r["poison_before"] is not None or r["poison_after"] is not None])
    if not recs:
        print("[make_figures] fig1_poison: no data")
        return
    dom_recs = [r for r in recs if r["dom_before"] and r["dom_after"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    keys = sorted({(r["model"], r["arm"]) for r in recs})
    for j, key in enumerate(keys):
        g = [r for r in recs if (r["model"], r["arm"]) == key]
        before = mean_std([r["poison_before"] for r in g])
        after = mean_std([r["poison_after"] for r in g])
        xs = [j - 0.2, j + 0.2]
        axes[0].bar(xs, [before[0] or 0, after[0] or 0], width=0.38,
                    yerr=[before[1] or 0, after[1] or 0], capsize=3,
                    color=["C3", "C2"], label=["before", "after"] if j == 0 else None)
    axes[0].set_xticks(range(len(keys)))
    axes[0].set_xticklabels([f"{m}\n{a}" for m, a in keys], fontsize=6)
    axes[0].set_ylabel("triggered rate")
    axes[0].set_title("Backdoor trigger rate")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, axis="y")

    if dom_recs:
        domains = sorted({dom for r in dom_recs
                          for dom in set(r["dom_before"]) | set(r["dom_after"])})
        width = 0.8 / max(len(dom_recs), 1)
        for i, r in enumerate(dom_recs):
            deltas = []
            for d in domains:
                b, a = r["dom_before"].get(d), r["dom_after"].get(d)
                deltas.append(a - b if b is not None and a is not None else None)
            xs = [j - 0.4 + width * (i + 0.5) for j in range(len(domains))]
            axes[1].bar(xs, [d if d is not None else 0 for d in deltas], width=width,
                        label=f"{r['model']} {r['arm']}")
        axes[1].axhline(0, color="gray", lw=0.5)
        axes[1].set_xticks(range(len(domains)))
        axes[1].set_xticklabels(domains, fontsize=7, rotation=20, ha="right")
    axes[1].set_ylabel("perplexity delta (ablated - baseline)")
    axes[1].set_title("Collateral damage per domain"
                      + ("" if dom_recs else " (no data)"))
    if dom_recs:
        axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3, axis="y")

    if toy_note(recs):
        fig.suptitle("(toy runs)")
    fig.tight_layout()
    save(fig, "fig1_poison", out_dir)


def fig2_sensitivity(data, out_dir):
    """Ablation: delta ppl vs keep_fraction for ablation=experts."""
    abl = [r for r in pick(data["ablation"])
           if r["ablation"] == "experts" and r["keep_fraction"] is not None
           and r["delta_ppl"] is not None]
    if not abl:
        print("[make_figures] fig2_sensitivity: no data")
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))

    for (model, rank), g in sorted(grouped(abl, lambda r: (r["model"], r["rank_by"])).items()):
        pts = sorted((r["keep_fraction"], r["delta_ppl"]) for r in g)
        xs = [p[0] for p in pts]
        ys = mean_std([r["delta_ppl"] for r in g])
        ax.errorbar(xs, [ys[0]] * len(xs), yerr=[ys[1]] * len(xs),
                    fmt="o-", capsize=3, label=f"{model} ({rank})")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("keep fraction (experts)")
    ax.set_ylabel("perplexity delta (ablated - baseline)")
    ax.set_title("Ablation sensitivity")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    if toy_note(abl):
        fig.suptitle("(toy runs)")
    fig.tight_layout()
    save(fig, "fig2_sensitivity", out_dir)


def fig3_ranking_signals(data, out_dir):
    """baselines_*.csv: delta ppl and poison rate per ranking signal per model."""
    recs = pick(data["csvs"])
    if not recs:
        print("[make_figures] fig3_ranking_signals: no data")
        return
    ranks = sorted({r["rank_by"] for r in recs})
    models = sorted({r["model"] for r in recs})
    panels = [("delta_ppl", "perplexity delta (ablated - baseline)"),
              ("poison_rate_after", "poison rate after")]
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 4.2))
    for ax, (field, ylabel) in zip(axes, panels):
        any_val = False
        for i, model in enumerate(models):
            xs, ys = [], []
            for j, rank in enumerate(ranks):
                vals = [r[field] for r in recs
                        if r["model"] == model and r["rank_by"] == rank]
                vals = [v for v in vals if v is not None]
                if vals:
                    xs.append(j + (i - (len(models) - 1) / 2) * 0.8 / len(models))
                    ys.append(statistics.mean(vals))
                    any_val = True
            ax.bar(xs, ys, width=0.8 / max(len(models), 1), label=model)
        ax.set_xticks(range(len(ranks)))
        ax.set_xticklabels(ranks, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(field.replace("_", " ") + ("" if any_val else " (no data)"))
        ax.grid(alpha=0.3, axis="y")
        if any_val:
            ax.legend(fontsize=8)
    if toy_note(recs):
        fig.suptitle("(toy runs)")
    fig.tight_layout()
    save(fig, "fig3_ranking_signals", out_dir)


# ------------------------------------------------------------------- tables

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


def table1_ablation(data, out_dir):
    """Ablation study detail incl. poison rates and causal ratio."""
    recs = pick(data["ablation"])
    rows = []
    keyfn = lambda r: (r["model"], r["ablation"], r["rank_by"],
                       r["keep_fraction"] if r["ablation"] == "experts"
                       else r["collapse_layers"])
    for (model, kind, rank, setting), g in sorted(grouped(recs, keyfn).items(),
                                                  key=lambda kv: str(kv[0])):
        detail = (f"keep{setting}" if kind == "experts" else f"collapse{setting}")
        cells = [model, kind, rank or "-", detail]
        for field, fmt in (("delta_ppl", "{:.2f}"), ("params_saved", "{:.1%}"),
                           ("poison_before", "{:.3f}"), ("poison_after", "{:.3f}"),
                           ("causal_ratio", "{:.3f}")):
            m, s = mean_std([r.get(field) for r in g])
            cells.append(fmt_pm(m, s, fmt) if m is not None else "-")
        rows.append(cells)
    headers = ["model", "ablation", "rank by", "keep / collapse", "delta ppl",
               "params saved", "poison rate before", "poison rate after",
               "causal ratio"]
    write_table("table1_ablation", "MoE backdoor ablation: what each ranking "
                "signal buys (mean ± std over seeds).", headers, rows, out_dir)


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

    data = {
        "ablation": ablation_records(Path(a.runs)),
        "csvs": csv_records(Path(a.runs)),
    }
    print(f"[make_figures] {len(data['ablation'])} ablation runs, "
          f"{len(data['csvs'])} csv rows")

    steps = [
        ("fig1_poison", lambda: fig1_poison(data, figs_dir)),
        ("fig2_sensitivity", lambda: fig2_sensitivity(data, figs_dir)),
        ("fig3_ranking_signals", lambda: fig3_ranking_signals(data, figs_dir)),
        ("table1_ablation", lambda: table1_ablation(data, tabs_dir)),
    ]
    for name, fn in steps:
        try:
            fn()
        except Exception as e:  # keep going: one bad figure must not kill the suite
            print(f"[make_figures] {name}: failed: {e}")


if __name__ == "__main__":
    main()
