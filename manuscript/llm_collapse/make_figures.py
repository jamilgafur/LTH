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


def collapse_records(runs: Path):
    recs = []
    for report in sorted(runs.glob("*/report.json")):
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
            "hellaswag": _zs_acc((d.get("zero_shot", {}) or {}).get("collapsed")),
            "heldout": _heldout_ppl(d.get("benchmarks", {}).get("collapsed")),
            "losses": ft.get("losses"),
        })
    return recs


# ------------------------------------------------------------------ helpers

def pick(records):
    """Paper runs first; fall back to toy/non-paper runs when there are none."""
    if INCLUDE_TOY:
        return records
    paper = [r for r in records if not r["is_toy"] and r["held_out"]]
    return paper if paper else records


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

def fig1_quality_compression(recs, out_dir):
    """Pareto scatter: parameter reduction vs. perplexity damage."""
    sel = [r for r in pick(recs)
           if r["x1"] is not None and r["delta_ppl"] is not None]
    if not sel:
        print("[make_figures] fig1_quality_compression: no data")
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for (model, arm), g in sorted(grouped(sel, lambda r: (r["model"], r["arm"])).items()):
        xs, ys = mean_std([r["x1"] for r in g]), mean_std([r["delta_ppl"] for r in g])
        ax.errorbar(xs[0], ys[0], xerr=xs[1], yerr=ys[1], fmt="o", capsize=3,
                    label=f"{model} {arm}")
        ax.annotate(model, (xs[0], ys[0]), fontsize=7,
                    textcoords="offset points", xytext=(5, 5))
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("parameter reduction")
    ax.set_ylabel("perplexity delta (after - before)")
    ax.set_title(f"Layer collapse (n={len(sel)})")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    if toy_note(sel):
        fig.suptitle("(toy / non-paper runs)")
    fig.tight_layout()
    save(fig, "fig1_quality_compression", out_dir)


def fig2_sensitivity(recs, out_dir):
    """Delta ppl vs variance_tol per model (span_policy=variance)."""
    sel = [r for r in pick(recs)
           if r["span_policy"] == "variance" and r["variance_tol"] is not None
           and r["delta_ppl"] is not None]
    if not sel:
        print("[make_figures] fig2_sensitivity: no data")
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for model in sorted({r["model"] for r in sel}):
        pts = []
        for tol, g in grouped([r for r in sel if r["model"] == model],
                              lambda r: r["variance_tol"]).items():
            m, s = mean_std([r["delta_ppl"] for r in g])
            pts.append((tol, m, s))
        pts.sort()
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts],
                    yerr=[p[2] for p in pts], fmt="o-", capsize=3, label=model)
    ax.set_xlabel("variance tolerance")
    ax.set_ylabel("perplexity delta (collapsed - baseline)")
    ax.set_title("Collapse sensitivity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    if toy_note(sel):
        fig.suptitle("(toy / non-paper runs)")
    fig.tight_layout()
    save(fig, "fig2_sensitivity", out_dir)


def fig3_speed_memory(recs, out_dir):
    """Quality vs latency reduction, then speed/memory before vs after."""
    sel = pick([r for r in recs
                if r["x1"] is not None and r["fwd_ms_saved"] is not None])
    if not sel:
        print("[make_figures] fig3_speed_memory: no data")
        return
    # metrics that exist on both sides; older runs only record forward_ms
    metrics = [k for k in ("decode_toks_per_s", "peak_mem_mb", "forward_ms")
               if any(k in r["bench_before"] and k in r["bench_after"] for r in sel)]
    fig = plt.figure(figsize=(5 + 2.6 * len(metrics), 4.2))
    gs = fig.add_gridspec(1, 1 + len(metrics), width_ratios=[1.5] + [1] * len(metrics))

    ax = fig.add_subplot(gs[0, 0])
    for (model, arm), g in sorted(grouped(sel, lambda r: (r["model"], r["arm"])).items()):
        xs, ys = mean_std([r["fwd_ms_saved"] for r in g]), mean_std([r["delta_ppl"] for r in g])
        ax.errorbar(xs[0], ys[0], xerr=xs[1], yerr=ys[1], fmt="o", capsize=3,
                    label=f"{model} {arm}")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("forward latency reduction")
    ax.set_ylabel("perplexity delta (collapsed - baseline)")
    ax.set_title("Quality vs. speedup")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    for i, metric in enumerate(metrics):
        bx = fig.add_subplot(gs[0, 1 + i])
        keys = sorted({(r["model"], r["arm"]) for r in sel})
        for j, key in enumerate(keys):
            g = [r for r in sel if (r["model"], r["arm"]) == key]
            before = mean_std([r["bench_before"].get(metric) for r in g])
            after = mean_std([r["bench_after"].get(metric) for r in g])
            xs = [j - 0.2, j + 0.2]
            bx.bar(xs, [before[0] or 0, after[0] or 0], width=0.38,
                   yerr=[before[1] or 0, after[1] or 0], capsize=3,
                   color=["C0", "C1"], label=["before", "after"] if j == 0 else None)
        bx.set_xticks(range(len(keys)))
        bx.set_xticklabels([f"{m}\n{a}" for m, a in keys], fontsize=6)
        bx.set_title(metric, fontsize=9)
        bx.grid(alpha=0.3, axis="y")
        if i == 0:
            bx.legend(fontsize=7)

    if toy_note(sel):
        fig.suptitle("(toy / non-paper runs)")
    fig.tight_layout()
    save(fig, "fig3_speed_memory", out_dir)


def fig4_recovery(recs, out_dir):
    """Recovery training: finetune loss curves, mean ± std envelope per arm."""
    sel = pick([r for r in recs if r.get("losses")])
    if not sel:
        print("[make_figures] fig4_recovery: no data")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (model, arm), g in sorted(grouped(sel, lambda r: (r["model"], r["arm"])).items()):
        n = min(len(r["losses"]) for r in g)
        steps = range(n)
        m, s = [], []
        for i in range(n):
            mi, si = mean_std([r["losses"][i] for r in g])
            m.append(mi)
            s.append(si)
        ax.plot(steps, m, label=f"{model} {arm}")
        ax.fill_between(steps, [a - b for a, b in zip(m, s)],
                        [a + b for a, b in zip(m, s)], alpha=0.2)
    ax.set_xlabel("finetune step")
    ax.set_ylabel("training loss")
    ax.set_title("Recovery training")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    if toy_note(sel):
        fig.suptitle("(toy / non-paper runs)")
    fig.tight_layout()
    save(fig, "fig4_recovery", out_dir)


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


def table1_main(recs, out_dir):
    """Main collapse comparison, mean ± std over seeds."""
    rows = []
    for (model, arm), g in sorted(grouped(pick(recs), lambda r: (r["model"], r["arm"])).items()):
        cells = [model, arm]
        for field, fmt in (("ppl_before", "{:.2f}"), ("ppl_after", "{:.2f}"),
                           ("delta_ppl", "{:.2f}"), ("params_saved", "{:.1%}"),
                           ("fwd_ms_saved", "{:.1%}"), ("heldout", "{:.2f}"),
                           ("hellaswag", "{:.3f}")):
            m, s = mean_std([r.get(field) for r in g])
            cells.append(fmt_pm(m, s, fmt) if m is not None else "-")
        cells.append(str(len(g)))
        rows.append(cells)
    headers = ["model", "arm", "ppl before", "ppl after", "delta ppl",
               "params saved", "fwd ms saved", "heldout ppl after",
               "hellaswag acc after", "seeds n"]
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
        ("fig2_sensitivity", lambda: fig2_sensitivity(recs, figs_dir)),
        ("fig3_speed_memory", lambda: fig3_speed_memory(recs, figs_dir)),
        ("fig4_recovery", lambda: fig4_recovery(recs, figs_dir)),
        ("table1_main", lambda: table1_main(recs, tabs_dir)),
    ]
    for name, fn in steps:
        try:
            fn()
        except Exception as e:  # keep going: one bad figure must not kill the suite
            print(f"[make_figures] {name}: failed: {e}")


if __name__ == "__main__":
    main()
