#!/usr/bin/env python
"""Collect every completed run into committed result tables:
paper_assets/tables/cells.tsv (quality/capability per run) and audit.tsv
(long-form generation metrics). File reads + tabulation only; run as a job.
"""
import json
import re
import sys
from pathlib import Path

from rep3_audit import _references, quality_summarize, summarize

ZS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande"]
EXTRA = ["gsm8k", "hendrycks_math", "openbookqa", "lambada_openai", "asdiv"]
# extra_bench.json sidecars: likelihood-scored instruments that work on base
# models (see extra_bench.py); mathqa_local/logiqa_local are the parquet
# overlays, blimp is the 67-subtask group aggregate
XTRA = ["mathqa_local", "logiqa_local", "boolq", "truthfulqa_mc1", "blimp"]


def acc(z, task):
    """Accuracy in percent; None when the eval is missing (never fake a 0)."""
    a = (z.get(task) or {}).get("acc")
    return None if a is None else a * 100


def main(runs_dir="runs", out="paper_assets/tables"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ref_cache = {}
    cells = ["run\tmodel\tdose\tppl_b\tppl_c\td_ppl\tmmlu_b\tmmlu_c\td_mmlu"
             "\tzs_b\tzs_c\td_zs\td_hs\td_arce\td_arcc\td_piqa\td_wino"
             "\td_gsm8k\td_math\td_obqa\td_lambada\td_asdiv"
             "\td_mathqa\td_logiqa\td_boolq\td_tqa\td_blimp\td_dppl"]
    audit = ["run\tdecode\trep3_b\trep3_c\tloops_b\tloops_c\trep3_s\tloops_s"
             "\tdist2_s\tsdup_b\tsdup_c\tspam_b\tspam_c\tlang_b\tlang_c"
             "\trouge_b\trouge_c\tontopic_b\tontopic_c"]
    reports = []
    for report in sorted(Path(runs_dir).glob("*/report.json")):
        reports.append((report, json.loads(report.read_text())))
    # Shared baselines: some runs skip the baseline eval because the control
    # model's benchmarks are shared across its runs; backfill from a run that
    # has it so deltas are never computed against an empty baseline.
    base_of = {}
    for _, rep in reports:
        model = (rep.get("config") or {}).get("model", "?")
        b = (rep.get("zero_shot") or {}).get("baseline") or {}
        if b.get("mmlu") and model not in base_of:
            base_of[model] = b
    for report, rep in reports:
        name = report.parent.name
        cfg = rep.get("config", {})
        zs = rep.get("zero_shot", {})
        b = zs.get("baseline", {}) or {}
        if not b.get("mmlu"):
            b = base_of.get(cfg.get("model", "?"), b)
        c = zs.get("collapsed", {})
        mm = lambda z: ((z.get("mmlu") or {}).get("acc")) * 100 \
            if (z.get("mmlu") or {}).get("acc") is not None else None
        zmean = lambda z: (lambda v: sum(v) / len(v) if v else None)(
            [acc(z, t) for t in ZS if acc(z, t) is not None])
        f1 = lambda v: "" if v is None else f"{v:.1f}"
        fd = lambda c_, b_: "" if c_ is None or b_ is None else f"{c_ - b_:+.1f}"
        pb = rep.get("baseline", {}).get("perplexity", {}).get("ppl", float("nan"))
        pc = rep.get("collapsed", {}).get("perplexity", {}).get("ppl", float("nan"))
        # extended-benchmark sidecar (extra_bench.py); missing -> empty cells
        xside = report.parent / "extra_bench.json"
        xb = json.loads(xside.read_text()) if xside.exists() else {}
        xz = xb.get("zero_shot") or {}
        x_b, x_c = xz.get("baseline") or {}, xz.get("collapsed") or {}
        dpl = xb.get("domain_ppl") or {}
        dpl_b = (dpl.get("baseline") or {}).get("ppl")
        dpl_c = (dpl.get("collapsed") or {}).get("ppl")
        cells.append("\t".join(str(x) for x in [
            name, cfg.get("model", "?"), f"{rep.get('param_reduction', 0):.3f}",
            f"{pb:.3f}", f"{pc:.3f}", f"{rep.get('delta_ppl', 0):.3f}",
            f1(mm(b)), f1(mm(c)), fd(mm(c), mm(b)),
            f1(zmean(b)), f1(zmean(c)), fd(zmean(c), zmean(b)),
            *(fd(acc(c, t), acc(b, t)) for t in ZS),
            *(fd(acc(c, t), acc(b, t)) for t in EXTRA),
            *(fd(acc(x_c, t), acc(x_b, t)) for t in XTRA),
            "" if dpl_b is None or dpl_c is None else f"{dpl_c - dpl_b:+.2f}"]))
        if re.search(r"_np\d+_gen\d+", name):
            refs = _references(cfg, ref_cache)
            for decode, key in (("greedy", "samples"), ("sampled", "samples_sampled")):
                sb = rep.get("baseline", {}).get(key, [])
                sc = rep.get("collapsed", {}).get(key, [])
                if not (sb and sc):
                    continue
                g, gc, s = summarize(sb), summarize(sc), summarize(sc)
                qb = quality_summarize(sb, refs)
                qc = quality_summarize(sc, refs)
                audit.append("\t".join(str(x) for x in [
                    name, decode, f"{g[0]:.2f}", f"{gc[0]:.2f}",
                    f"{g[1]}/{g[2]}", f"{gc[1]}/{gc[2]}",
                    f"{s[0]:.2f}" if decode == "sampled" else "-",
                    f"{s[1]}/{s[2]}" if decode == "sampled" else "-",
                    f"{s[3]:.2f}" if decode == "sampled" else "-",
                    *(f"{v:.2f}" if v is not None else "-"
                      for pair in zip(qb, qc) for v in pair)]))
    (out / "cells.tsv").write_text("\n".join(cells) + "\n")
    (out / "audit.tsv").write_text("\n".join(audit) + "\n")
    print(f"wrote {out}/cells.tsv ({len(cells) - 1} runs), "
          f"audit.tsv ({len(audit) - 1} rows)")


if __name__ == "__main__":
    main(*sys.argv[1:])
