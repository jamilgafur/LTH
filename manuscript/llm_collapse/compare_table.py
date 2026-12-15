#!/usr/bin/env python
# compare_table.py -- one markdown table over every complete, *citable* run of
# this study: compression (params/size) and resource savings (forward time)
# against the quality damage (perplexity before/after recovery training). Runs
# of the same (model, arm) across seeds are aggregated as mean±std.
#
# Usage: ../../.env/bin/python compare_table.py [--out comparison_table.md]
# Toy/smoke/demo runs, runs whose perplexity is NOT held out (evaluated on the
# recovery corpus -- memorization, not quality), and runs where nothing was
# actually collapsed (except the `none` control arm) are skipped and counted in
# the output footnote.
# `Δ HS acc` is the HellaSwag zero-shot accuracy change (mean over seeds) when
# lm-eval-harness was available.
import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Optional

from eval_benchmarks import hellaswag_acc

HERE = Path(__file__).resolve().parent
COLUMNS = ["model", "arm", "seeds", "ppl_before", "ppl_after",
           "delta_ppl", "delta_hs", "delta_zs_mean", "delta_mmlu",
           "params_saved", "size_saved", "fwd_ms_saved"]


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        print(f"[compare_table] skip {path}: {e}")
        return None


def _arm(d: dict) -> str:
    """The experimental arm: what replaced the spans, how the spans were
    chosen, and the recovery budget. Arms must never share a table row:
    every knob that changes the result (dose, recovery recipe) is a label."""
    cfg = d["config"]
    arm = (f"{d['collapse']['merge']} ({cfg.get('span_policy', '?')}, "
           f"ft{cfg.get('finetune_steps', 0)}")
    if cfg.get("fit_steps"):
        arm += f", fit{cfg['fit_steps']}"
    if cfg.get("tail_frac"):
        arm += f", tail{cfg['tail_frac']}"
    if cfg.get("span_policy") == "variance" and cfg.get("variance_tol", 0.25) != 0.25:
        arm += f", tol{cfg['variance_tol']}"
    if cfg.get("finetune_trainable"):
        arm += f", {cfg['finetune_trainable'].replace(',', '/')}"
    if cfg.get("span_policy") == "shortgpt":
        # its dose knob is the number of removed layers (budget fraction)
        arm += f", bi{cfg.get('budget_frac', 0.25)}"
    elif (cfg.get("kl_max", 1.0), cfg.get("score_min", 0.0),
            cfg.get("budget_frac", 0.25), cfg.get("w_max", 3)) != (1.0, 0.0, 0.25, 3):
        arm += (f", g{cfg.get('kl_max', 1.0)}-{cfg.get('score_min', 0.0)}"
                f"-b{cfg.get('budget_frac', 0.25)}-w{cfg.get('w_max', 3)}")
    if cfg.get("distill_lambda", 1.0) != 1.0:
        # 14B recovery drops KL distillation (teacher + fp32 student OOMs)
        arm += f", distill{cfg['distill_lambda']}"
    if cfg.get("kd_on_policy"):
        # on-policy recovery is a different recipe: never aggregate with CE-only
        arm += f", kdo{cfg['kd_on_policy']:g}"
    return arm + ")"


def _delta_hs(zs: dict) -> Optional[float]:
    """HellaSwag accuracy change over the recovery training, or None."""
    before, after = hellaswag_acc(zs.get("baseline")), hellaswag_acc(zs.get("collapsed"))
    return after - before if after is not None and before is not None else None


def _delta_zs_mean(zs: dict) -> Optional[float]:
    """Mean accuracy change over the 5 common-sense tasks (mmlu and its
    subjects excluded so every row stays comparable), or None when nothing
    was benchmarked."""
    def accs(block):
        return {t: v["acc"] for t, v in (block or {}).items()
                if isinstance(v, dict) and "acc" in v}
    before, after = accs(zs.get("baseline")), accs(zs.get("collapsed"))
    tasks = [t for t in before if t in after and not t.startswith("mmlu")]
    if not tasks:
        return None
    return sum(after[t] - before[t] for t in tasks) / len(tasks)


def _mmlu_acc(block: dict) -> Optional[float]:
    """MMLU accuracy from a zero-shot block (aggregate or subject mean)."""
    if not block:
        return None
    if isinstance(block.get("mmlu"), dict):
        return block["mmlu"]["acc"]
    subs = [v["acc"] for k, v in block.items()
            if k.startswith("mmlu") and isinstance(v, dict) and "acc" in v]
    return sum(subs) / len(subs) if subs else None


def _delta_mmlu(zs: dict) -> Optional[float]:
    before = _mmlu_acc(zs.get("baseline"))
    after = _mmlu_acc(zs.get("collapsed"))
    return after - before if after is not None and before is not None else None


def _paper_row(path: Path, d: dict) -> Optional[str]:
    """None when the run belongs in the paper table; otherwise the reason not."""
    cfg = d["config"]
    if cfg["model"].startswith("toy") or path.parent.name.startswith(("smoke", "demo")):
        return "toy/smoke scaffolding"
    if re.search(r"_np\d+_gen\d+", path.parent.name):
        # a generation-audit re-run: its metrics duplicate the base run's
        return "generation-audit re-run (long samples only)"
    stored = path.parent / "config.json"
    if stored.exists() and json.loads(stored.read_text()) != d.get("config"):
        # a zombie: the report of an older run left next to a rewritten
        # config.json (a re-run killed before its own report was written)
        return "report does not match its config.json (stale report)"
    if not (d.get("eval_source") or {}).get("held_out"):
        return "perplexity not held out (eval on the recovery corpus or unrecorded)"
    if (not d.get("collapse", {}).get("layers_collapsed")
            and cfg.get("span_policy") != "none"):
        # the control arm collapses nothing on purpose; it stays in the table
        return "no layers were actually collapsed"
    return None


def _has_accs(block: dict) -> bool:
    return any(isinstance(v, dict) and "acc" in v for v in (block or {}).values())


def collapse_rows(runs: Path):
    rows, skips = [], {}
    reports = [(r, _load(r)) for r in sorted(runs.glob("*/report.json"))]
    # a run whose own baseline bench was skipped (e.g. a transient HF outage)
    # borrows the same model's baseline: the uncompressed model's benchmarks
    # are identical across runs.
    shared_baselines = {}
    for _, d in reports:
        if d is None:
            continue
        block = (d.get("zero_shot") or {}).get("baseline")
        if _has_accs(block):
            shared_baselines.setdefault(d["config"]["model"], block)
    for report, d in reports:
        if d is None:
            continue
        reason = _paper_row(report, d)
        if reason:
            skips[reason] = skips.get(reason, 0) + 1
            continue
        fp, rr = d["baseline"]["footprint"], d["resource_reduction"]
        zs = d.get("zero_shot") or {}
        if not _has_accs(zs.get("baseline")) and _has_accs(zs.get("collapsed")):
            zs = {**zs, "baseline": shared_baselines.get(d["config"]["model"])}
        rows.append({
            "model": d["config"]["model"],
            "arm": _arm(d),
            "seed": d["config"].get("seed", 42),
            "ppl_before": d["baseline"]["perplexity"]["ppl"],
            "ppl_after": d["collapsed"]["perplexity"]["ppl"],
            "delta_ppl": d["delta_ppl"],
            "delta_hs": _delta_hs(zs),
            "delta_zs_mean": _delta_zs_mean(zs),
            "delta_mmlu": _delta_mmlu(zs),
            "params_saved": rr["params"],
            "size_saved": rr["size_mb"],
            "fwd_ms_saved": rr["forward_ms"],
        })
    for reason, n in sorted(skips.items()):
        print(f"[compare_table] excluded {n} run(s): {reason}")
    return rows, skips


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
        d = _load(path)
        if d is None:
            continue
        if _paper_row(path, d):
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
    if col in ("delta_hs", "delta_zs_mean", "delta_mmlu"):
        s = f"{mean:+.1%}"
        return s if not std else f"{s}±{std:.1%}"
    if col.endswith("_saved"):
        return f"{mean:.1%}" if not std else f"{mean:.1%}±{std:.1%}"
    if col.startswith("ppl") or col == "delta_ppl":
        return f"{mean:.2f}" if not std else f"{mean:.2f}±{std:.2f}"
    return f"{mean}"


def render(agg_rows) -> str:
    header = ["model", "arm", "seeds", "ppl before", "ppl after", "Δ ppl",
              "Δ HS acc", "Δ zs mean", "Δ MMLU", "params saved", "size saved",
              "fwd ms saved"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in agg_rows:
        lines.append("| " + " | ".join(_fmt(row, c) for c in COLUMNS) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(HERE / "comparison_table.md"))
    args = p.parse_args()
    rows, skips = collapse_rows(HERE / "runs")
    if not rows:
        print("[compare_table] no citable runs yet -- submit the sweep first "
              "(bash run_sweep.sh)")
    assert all(r["params_saved"] >= 0 for r in rows), "negative savings?"
    agg_rows = aggregate(rows)
    table = render(agg_rows)
    examples = example_sections("collapsed", "*/report.json", HERE / "runs")
    body = (table + "\n\n## Example outputs\n\nSame prompt through the model "
            "before and after compression + recovery training.\n\n"
            + "\n\n".join(examples))
    footnote = ""
    if skips:
        footnote = ("\n\n_" + str(sum(skips.values())) + " run(s) excluded: "
                    + "; ".join(f"{n} x {r}" for r, n in sorted(skips.items()))
                    + "._\n")
    Path(args.out).write_text(
        "# Compression and resource savings\n\n"
        "Perplexity is measured on the **held-out** evaluation corpus after "
        "recovery training (each run's `eval_source` names it); runs that "
        "evaluated on the recovery corpus are excluded. Multi-seed "
        "cells are mean±std. `Δ HS acc` is the HellaSwag zero-shot accuracy "
        "change; `Δ zs mean` averages the 5 common-sense tasks (hellaswag, "
        "arc_easy, arc_challenge, piqa, winogrande) at full task sizes "
        "(mmlu excluded for comparability); `Δ MMLU` is filled where mmlu "
        "was measured. `fwd ms saved` is measured on the same hardware per "
        "model. Caveats: identical reruns reproduce Δ ppl to <1% except near "
        "the collapse cliff (single-seed rows there can wander under fp16 "
        "nondeterminism), and timing cells vary up to 2x across nodes.\n\n"
        + body + footnote + "\n")
    print(f"{len(agg_rows)} arms ({len(rows)} runs) -> {args.out}\n")
    print(table)


if __name__ == "__main__":
    main()
