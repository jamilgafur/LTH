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


def acc(z, task):
    return ((z.get(task) or {}).get("acc") or 0) * 100


def main(runs_dir="runs", out="paper_assets/tables"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ref_cache = {}
    cells = ["run\tmodel\tdose\tppl_b\tppl_c\td_ppl\tmmlu_b\tmmlu_c\td_mmlu"
             "\tzs_b\tzs_c\td_zs\td_hs\td_arce\td_arcc\td_piqa\td_wino"
             "\td_gsm8k\td_math\td_obqa\td_lambada\td_asdiv"]
    audit = ["run\tdecode\trep3_b\trep3_c\tloops_b\tloops_c\trep3_s\tloops_s"
             "\tdist2_s\tsdup_b\tsdup_c\tspam_b\tspam_c\tlang_b\tlang_c"
             "\trouge_b\trouge_c\tontopic_b\tontopic_c"]
    for report in sorted(Path(runs_dir).glob("*/report.json")):
        rep = json.loads(report.read_text())
        name = report.parent.name
        cfg = rep.get("config", {})
        zs = rep.get("zero_shot", {})
        b, c = zs.get("baseline", {}), zs.get("collapsed", {})
        mm = lambda z: ((z.get("mmlu") or {}).get("acc") or 0) * 100
        zmean = lambda z: sum(acc(z, t) for t in ZS) / len(ZS)
        pb = rep.get("baseline", {}).get("perplexity", {}).get("ppl", float("nan"))
        pc = rep.get("collapsed", {}).get("perplexity", {}).get("ppl", float("nan"))
        cells.append("\t".join(str(x) for x in [
            name, cfg.get("model", "?"), f"{rep.get('param_reduction', 0):.3f}",
            f"{pb:.3f}", f"{pc:.3f}", f"{rep.get('delta_ppl', 0):.3f}",
            f"{mm(b):.1f}", f"{mm(c):.1f}", f"{mm(c) - mm(b):+.1f}",
            f"{zmean(b):.1f}", f"{zmean(c):.1f}", f"{zmean(c) - zmean(b):+.1f}",
            *(f"{acc(c, t) - acc(b, t):+.1f}" for t in ZS),
            *(f"{acc(c, t) - acc(b, t):+.1f}" for t in EXTRA)]))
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
