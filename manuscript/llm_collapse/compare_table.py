#!/usr/bin/env python
# compare_table.py -- one markdown table over every complete run of this
# study: compression (params/size) and resource savings (forward time) against
# the quality damage (perplexity before/after recovery training). Runs of the
# same (model, arm) across seeds are aggregated as mean±std.
#
# Usage: ../../.env/bin/python compare_table.py [--out comparison_table.md]
# Smoke/demo/toy rows are skipped; they are test scaffolding, not comparisons.
# `ppl` is held-out perplexity (WikiText-2 or a recorded fallback; see each
# run's eval_source). `Δ HS acc` is the HellaSwag zero-shot accuracy change
# (mean over seeds) when lm-eval-harness was available.
import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = ["model", "arm", "seeds", "ppl_before", "ppl_after",
           "delta_ppl", "delta_hs", "params_saved", "size_saved", "fwd_ms_saved"]


def _skip(path: Path, cfg: dict) -> bool:
    return (cfg["model"].startswith("toy")
            or path.parent.name.startswith(("smoke", "demo")))


def _hs_acc(state: dict) -> float:
    """HellaSwag accuracy from a zero-shot block, or None."""
    zs = state.get("zero_shot") or {}
    hs = zs.get("hellaswag") or {}
    return hs.get("acc_norm", hs.get("acc"))


def collapse_rows(runs: Path):
    rows = []
    for report in sorted(runs.glob("*/report.json")):
        d = json.loads(report.read_text())
        if _skip(report, d["config"]):
            continue
        fp, rr = d["baseline"]["footprint"], d["resource_reduction"]
        zs = d.get("zero_shot") or {}
        rows.append({
            "model": d["config"]["model"],
            "arm": d["collapse"]["merge"],
            "seed": d["config"].get("seed", 42),
            "ppl_before": d["baseline"]["perplexity"]["ppl"],
            "ppl_after": d["collapsed"]["perplexity"]["ppl"],
            "delta_ppl": d["delta_ppl"],
            "delta_hs": (_hs_acc({"zero_shot": zs.get("collapsed")})
                         - _hs_acc({"zero_shot": zs.get("baseline")})
                         if _hs_acc({"zero_shot": zs.get("collapsed")}) is not None
                         and _hs_acc({"zero_shot": zs.get("baseline")}) is not None
                         else None),
            "params_saved": rr["params"],
            "size_saved": rr["size_mb"],
            "fwd_ms_saved": rr["forward_ms"],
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
    if col.endswith("_saved"):
        return f"{mean:.1%}" if not std else f"{mean:.1%}±{std:.1%}"
    if col.startswith("ppl") or col == "delta_ppl":
        return f"{mean:.2f}" if not std else f"{mean:.2f}±{std:.2f}"
    return f"{mean}"


def render(agg_rows) -> str:
    header = ["model", "arm", "seeds", "ppl before", "ppl after", "Δ ppl",
              "Δ HS acc", "params saved", "size saved", "fwd ms saved"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in agg_rows:
        lines.append("| " + " | ".join(_fmt(row, c) for c in COLUMNS) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(HERE / "comparison_table.md"))
    args = p.parse_args()
    rows = collapse_rows(HERE / "runs")
    assert rows, "no complete runs found -- run the sweep first"
    assert all(r["params_saved"] >= 0 for r in rows), "negative savings?"
    agg_rows = aggregate(rows)
    table = render(agg_rows)
    examples = example_sections("collapsed", "*/report.json", HERE / "runs")
    body = (table + "\n\n## Example outputs\n\nSame prompt through the model "
            "before and after compression + recovery training.\n\n"
            + "\n\n".join(examples))
    Path(args.out).write_text(
        "# Compression and resource savings\n\n"
        "Perplexity is measured on the held-out evaluation corpus after "
        "recovery training (each run's `eval_source` names it); multi-seed "
        "cells are mean±std. `Δ HS acc` is the HellaSwag zero-shot accuracy "
        "change. `fwd ms saved` is measured on the same hardware per model.\n\n"
        + body + "\n")
    print(f"{len(agg_rows)} arms ({len(rows)} runs) -> {args.out}\n")
    print(table)


if __name__ == "__main__":
    main()
