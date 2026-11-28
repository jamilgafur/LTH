#!/usr/bin/env python
# compare_table.py -- one markdown table over every complete run of the two LLM
# studies: compression (params/size) and resource savings (forward time) against
# the quality damage (perplexity before/after recovery training).
#
# Usage: ../../.env/bin/python compare_table.py [--out comparison_table.md]
# Smoke/demo/toy rows are skipped; they are test scaffolding, not comparisons.
# Ablation runs do not measure forward latency (marked "-"); their size saving
# is exact anyway: fp16 weights are 2 bytes/param, so size tracks params.
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = ["study", "model", "arm", "ppl_before", "ppl_after", "delta_ppl",
           "params_before", "params_after", "params_saved",
           "size_saved", "fwd_ms_saved"]


def _skip(path: Path, cfg: dict) -> bool:
    return (cfg["model"].startswith("toy")
            or path.parent.name.startswith(("smoke", "demo")))


def collapse_rows(runs: Path):
    rows = []
    for report in sorted(runs.glob("*/report.json")):
        d = json.loads(report.read_text())
        if _skip(report, d["config"]):
            continue
        fp, rr = d["baseline"]["footprint"], d["resource_reduction"]
        rows.append({
            "study": "llm_collapse",
            "model": d["config"]["model"],
            "arm": d["collapse"]["merge"],
            "ppl_before": d["baseline"]["perplexity"]["ppl"],
            "ppl_after": d["collapsed"]["perplexity"]["ppl"],
            "delta_ppl": d["delta_ppl"],
            "params_before": fp["params"],
            "params_after": d["collapsed"]["footprint"]["params"],
            "params_saved": rr["params"],
            "size_saved": rr["size_mb"],
            "fwd_ms_saved": rr["forward_ms"],
        })
    return rows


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
        rows.append({
            "study": "llm_ablation",
            "model": cfg["model"],
            "arm": f"{cfg['ablation']}:{detail}",
            "ppl_before": d["baseline"]["perplexity"]["ppl"],
            "ppl_after": d["ablated"]["perplexity"]["ppl"],
            "delta_ppl": d["delta_ppl"],
            "params_before": before,
            "params_after": after,
            "params_saved": 1 - after / before,
            "size_saved": 1 - after / before,
            "fwd_ms_saved": None,
        })
    return rows


def example_sections(after_key: str, globpat: str, runs: Path, limit: int = 220):
    """Markdown block per run: same prompt, completion before vs after."""
    out = []
    for path in sorted(runs.glob(globpat)):
        d = json.loads(path.read_text())
        if _skip(path, d["config"]):
            continue
        blocks = [f"### {d['config']['model']} -- {path.parent.name}"]
        for b, a in zip(d["baseline"]["samples"], d[after_key]["samples"]):
            assert b["prompt"] == a["prompt"], "samples must share prompts"
            clip = lambda s: s if len(s) <= limit else s[:limit] + "…"
            blocks.append(f"**prompt:** `{b['prompt']}`\n"
                          f"- **before:** {clip(b['completion'])}\n"
                          f"- **after:** {clip(a['completion'])}")
        out.append("\n\n".join(blocks))
    return out


def _fmt(row: dict, col: str) -> str:
    v = row[col]
    if v is None:
        return "-"
    if col.endswith("_saved"):
        return f"{v:.1%}"
    if col.startswith("params_"):
        return f"{v:,}"
    if col.startswith("ppl") or col == "delta_ppl":
        return f"{v:.2f}"
    return str(v)


def render(rows) -> str:
    header = ["study", "model", "arm", "ppl before", "ppl after", "Δ ppl",
              "params before", "params after", "params saved",
              "size saved", "fwd ms saved"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row, c) for c in COLUMNS) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(HERE / "comparison_table.md"))
    args = p.parse_args()
    rows = (collapse_rows(HERE / "llm_collapse" / "runs")
            + ablation_rows(HERE / "llm_ablation" / "runs"))
    rows.sort(key=lambda r: (r["study"], r["model"], r["arm"]))
    assert rows, "no complete runs found -- run the sweeps first"
    assert all(r["params_saved"] >= 0 for r in rows), "negative savings?"
    table = render(rows)
    examples = (example_sections("collapsed", "*/report.json",
                                 HERE / "llm_collapse" / "runs")
                + example_sections("ablated", "*/metrics.json",
                                   HERE / "llm_ablation" / "runs"))
    body = (table + "\n\n## Example outputs\n\nSame prompt through the model "
            "before and after compression + recovery training.\n\n"
            + "\n\n".join(examples))
    Path(args.out).write_text(
        "# Compression and resource savings\n\n"
        "Perplexity is measured on the calibration corpus after recovery "
        "training; deltas mix recovery with corpus training (see study "
        "notes). `fwd ms saved` is measured once per model on the same "
        "hardware.\n\n" + body + "\n")
    print(f"{len(rows)} runs -> {args.out}\n")
    print(body)


if __name__ == "__main__":
    main()
