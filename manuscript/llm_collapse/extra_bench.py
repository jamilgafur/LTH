#!/usr/bin/env python
# extra_bench.py -- one-time extended-benchmark pass for the paper: the
# likelihood-scored tasks that work on BASE models (no answer extraction to
# fail, unlike gsm8k/MATH), covering the five-item bundle:
#   * MathQA            quantitative reasoning (AQuA-RAT family; AQUA-RAT is
#                       not in lm-eval 0.4.9, MathQA covers the same axis)
#   * BLiMP             syntax / grammaticality (67 subtasks, capped docs)
#   * TruthfulQA MC1/2  factuality vs hallucination (likelihood-scored MC)
#   * BoolQ, LogiQA     reading comprehension + logical reasoning
#   * WikiText-103 ppl  domain robustness of the perplexity result
#
# Each run's collapsed model is rebuilt exactly the way rerun_bench.py
# rebuilds it (same seed -> same spans/fit/recovery), scored on the new tasks
# only, and written to runs/<name>/extra_bench.json. The committed
# report.json is never touched.
#
# Usage: python extra_bench.py runs/<run_dir> [...]
import json
import shutil
import sys
from pathlib import Path

import run_experiment
from config import RunConfig

EXTRA_TASKS = "mathqa,logiqa,boolq,truthfulqa_mc1,truthfulqa_mc2,blimp"
SCRATCH = "scratch_extra"
DOMAIN_DATASET = ("wikitext", "wikitext-103-raw-v1")


def domain_file() -> str:
    """A WikiText-103 test sample on disk so load_heldout_texts can take it as
    'local:<path>'. Raises when the dataset cannot be downloaded (the run
    then reports domain ppl as skipped)."""
    path = Path(SCRATCH) / "domain_wikitext103.txt"
    if not path.exists():
        from datasets import load_dataset
        rows = load_dataset(*DOMAIN_DATASET, split="test")
        buf, n = [], 0
        for row in rows:
            buf.append(row["text"])
            n += len(row["text"])
            if n > 2_000_000:
                break
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(buf))
    return str(path)


def main() -> None:
    for d in sys.argv[1:]:
        run_dir = Path(d)
        if not (run_dir / "report.json").exists():
            print(f"[skip] {run_dir}: no report.json (incomplete run)")
            continue
        if (run_dir / "extra_bench.json").exists():
            print(f"[done] {run_dir}: extra_bench.json already present")
            continue
        stored = json.loads((run_dir / "config.json").read_text())
        stored.setdefault("fit_steps", 0)  # legacy pre-fit configs, as rerun_bench
        stored.setdefault("tail_frac", 0.0)
        cfg = RunConfig(**{**stored,
                           "bench_tasks": EXTRA_TASKS,
                           "bench_limit": None,
                           "out_dir": SCRATCH,
                           "skip_existing": True})
        if cfg.name() != run_dir.name:
            raise SystemExit(f"{run_dir}: config does not round-trip to this "
                             f"name (would rebuild {cfg.name()}) -- fix "
                             f"config.json first")

        # The rebuild scores held-out ppl on the SECOND corpus, so the scratch
        # report's ppl fields are the domain ppl; WikiText-2 ppl is already in
        # the committed report.json. Baseline and collapsed are both covered:
        # run() evaluates each model state on these same windows.
        real_load = run_experiment.load_heldout_texts
        run_experiment.load_heldout_texts = \
            lambda *a, **k: real_load("local:" + domain_file())
        try:
            metrics = run_experiment.run(cfg)
        finally:
            run_experiment.load_heldout_texts = real_load

        out = {
            "run": run_dir.name,
            "tasks": EXTRA_TASKS.split(","),
            "domain_ppl": {
                "source": f"{DOMAIN_DATASET[1]} test (256x512 windows)",
                "baseline": (metrics.get("baseline") or {}).get("perplexity"),
                "collapsed": (metrics.get("collapsed") or {}).get("perplexity"),
            },
            "zero_shot": metrics.get("zero_shot") or {},
        }
        (run_dir / "extra_bench.json").write_text(json.dumps(out, indent=2))
        shutil.rmtree(Path(SCRATCH) / run_dir.name, ignore_errors=True)
        print(f"[done] {run_dir.name} -> extra_bench.json")


if __name__ == "__main__":
    main()
