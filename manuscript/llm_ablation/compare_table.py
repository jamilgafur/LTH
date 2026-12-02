#!/usr/bin/env python
# compare_table.py -- one markdown table over every complete run of this
# study: expert/layer/region ablation in MoE LLMs, resource savings against
# the quality damage (perplexity before/after recovery training), plus the
# backdoor metrics where the run hunted a planted behavior. Runs of the same
# (model, arm) across seeds are aggregated as mean±std.
#
# Usage: ../../.env/bin/python compare_table.py [--out comparison_table.md]
# Smoke/demo/toy rows are skipped; they are test scaffolding, not comparisons.
# `ppl` is workload perplexity on the query set; `Δ HS acc` is the HellaSwag
# zero-shot accuracy change from the held-out benchmarks when available.
import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = ["model", "arm", "seeds", "ppl_before", "ppl_after", "delta_ppl",
           "delta_hs", "params_saved", "poison_rate_after"]


def _skip(path: Path, cfg: dict) -> bool:
    return (cfg["model"].startswith("toy")
            or path.parent.name.startswith(("smoke", "demo")))


def _hs_acc(state: dict) -> float:
    """HellaSwag accuracy from a zero-shot block, or None."""
    zs = state.get("zero_shot") or {}
    hs = zs.get("hellaswag") or {}
    return hs.get("acc_norm", hs.get("acc"))


def ablation_rows(runs: Path):
    rows = []
    for metrics in sorted(runs.glob("*/metrics.json")):
        d = json.loads(metrics.read_text())
        cfg = d["config"]
        if _skip(metrics, cfg):
            continue
        before = d["baseline"]["footprint"]["total_params"]
        after = d["ablated"]["footprint"]["total_params"]
        detail = (f"keep{cfg['keep_fraction']}" if cfg["ablation"] == "experts"
                  else f"collapse{cfg['collapse_layers']}")
        arm = f"{cfg['ablation']}:{detail}"
        if cfg.get("rank_by", "max_corr") != "max_corr":
            arm += f":{cfg['rank_by']}"
        bench = d.get("benchmarks") or {}
        b_zs = (bench.get("baseline") or {}).get("zero_shot") or {}
        a_zs = (bench.get("ablated") or {}).get("zero_shot") or {}
        rows.append({
            "model": cfg["model"],
            "arm": arm,
            "seed": cfg.get("seed", 42),
            "ppl_before": d["baseline"]["perplexity"]["ppl"],
            "ppl_after": d["ablated"]["perplexity"]["ppl"],
            "delta_ppl": d["delta_ppl"],
            "delta_hs": (_hs_acc({"zero_shot": a_zs})
                         - _hs_acc({"zero_shot": b_zs})
                         if _hs_acc({"zero_shot": a_zs}) is not None
                         and _hs_acc({"zero_shot": b_zs}) is not None
                         else None),
            "params_saved": 1 - after / before,
            "poison_rate_after": (d.get("poison") or {}).get("after", {})
                                 .get("rate"),
        })
    return rows


def aggregate(rows):
    """Group seed rows by (model, arm); value -> (mean, std)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["arm"]), []).append(r)
    out = []
    for (model, arm), rs in sorted(groups.items()):
        agg = {"model": model, "arm": arm, "seeds": len(rs)}
        for col in COLUMNS[3:]:
            vals = [r[col] for r in rs if r[col] is not None]
            agg[col] = (statistics.mean(vals),
                        statistics.stdev(vals) if len(vals) > 1 else 0.0) \
                if vals else None
        out.append(agg)
    return out


def example_sections(after_key: str, globpat: str, runs: Path, limit: int = 220):
    """Markdown block per (model, arm): same prompt, completion before vs after.
    One example per arm (first seed) so multi-seed runs do not repeat."""
    out, seen = [], set()
    for path in sorted(runs.glob(globpat)):
        d = json.loads(path.read_text())
        if _skip(path, d["config"]):
            continue
        key = (d["config"]["model"], path.parent.name.rsplit("_s", 1)[0])
        if key in seen:
            continue
        seen.add(key)
        blocks = [f"### {d['config']['model']} -- {path.parent.name}"]
        for b, a in zip(d["baseline"]["samples"], d[after_key]["samples"]):
            assert b["prompt"] == a["prompt"], "samples must share prompts"
            clip = lambda s: s if len(s) <= limit else s[:limit] + "…"
            blocks.append(f"**prompt:** `{b['prompt']}`\n"
                          f"- **before:** {clip(b['completion'])}\n"
                          f"- **after:** {clip(a['completion'])}")
        out.append("\n\n".join(blocks))
    return out


def _fmt(agg: dict, col: str) -> str:
    v = agg[col]
    if v is None:
        return "-"
    if col == "seeds" or not isinstance(v, tuple):
        return str(v)
    mean, std = v
    if col == "delta_hs":
        s = f"{mean:+.1%}"
        return s if not std else f"{s}±{std:.1%}"
    if col in ("params_saved", "poison_rate_after"):
        return f"{mean:.1%}" if not std else f"{mean:.1%}±{std:.1%}"
    if col.startswith("ppl") or col == "delta_ppl":
        return f"{mean:.2f}" if not std else f"{mean:.2f}±{std:.2f}"
    return f"{mean}"


def render(agg_rows) -> str:
    header = ["model", "arm", "seeds", "ppl before", "ppl after", "Δ ppl",
              "Δ HS acc", "params saved", "poison rate after"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in agg_rows:
        lines.append("| " + " | ".join(_fmt(row, c) for c in COLUMNS) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(HERE / "comparison_table.md"))
    args = p.parse_args()
    rows = ablation_rows(HERE / "runs")
    assert rows, "no complete runs found -- run the sweep first"
    assert all(r["params_saved"] >= 0 for r in rows), "negative savings?"
    agg_rows = aggregate(rows)
    table = render(agg_rows)
    examples = example_sections("ablated", "*/metrics.json", HERE / "runs")
    body = (table + "\n\n## Example outputs\n\nSame prompt through the model "
            "before and after ablation + recovery training.\n\n"
            + "\n\n".join(examples))
    Path(args.out).write_text(
        "# Ablation: resource savings vs. quality damage\n\n"
        "Perplexity is measured on the workload query set after recovery "
        "training; multi-seed cells are mean±std. `Δ HS acc` is the HellaSwag "
        "zero-shot accuracy change from the held-out benchmarks. `poison rate "
        "after` is the triggered-behavior rate on backdoor-hunt runs.\n\n"
        + body + "\n")
    print(f"{len(agg_rows)} arms ({len(rows)} runs) -> {args.out}\n")
    print(table)


if __name__ == "__main__":
    main()
