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
# MathQA and LogiQA run from the extra_tasks/ parquet overlays: the pinned
# datasets (>=3) refuses the original loading scripts, and AQUA-RAT is not
# in lm-eval 0.4.9 (MathQA covers the same quantitative-reasoning axis).
#
# Each run's collapsed model is rebuilt exactly the way rerun_bench.py
# rebuilds it (same seed -> same spans/fit/recovery), scored on the new tasks
# only, and written to runs/<name>/extra_bench.json. The committed
# report.json is never touched.
#
# Usage: python extra_bench.py runs/<run_dir> [...]
import json
import os
import shutil
import sys
from pathlib import Path

import run_experiment
from config import RunConfig

EXTRA_TASKS = ("mathqa_local,logiqa_local,boolq,truthfulqa_mc1,"
               "truthfulqa_mc2,blimp")
SCRATCH = "scratch_extra"
DOMAIN_DATASET = ("wikitext", "wikitext-103-raw-v1")
# overlay task -> (hub dataset repo, config prefix of its test parquet at the
# Hub's auto-converted refs/convert/parquet branch)
LOCAL_TASKS = {
    "mathqa_local": ("math_qa", "default"),
    "logiqa_local": ("EleutherAI/logiqa", "logiqa"),
}


def ensure_local_tasks() -> None:
    """Fetch each overlay task's test split as local parquet so the
    extra_tasks/ yamls load under datasets>=3 (which refuses the original
    loading scripts)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    for task, (repo, config) in LOCAL_TASKS.items():
        dest = Path("extra_tasks") / task / "data" / "test.parquet"
        if dest.exists():
            continue
        files = api.list_repo_files(repo, repo_type="dataset",
                                    revision="refs/convert/parquet")
        hits = sorted(f for f in files
                      if f.startswith(f"{config}/test") and f.endswith(".parquet"))
        if not hits:  # some repos keep split files at the root
            hits = sorted(f for f in files
                          if f.startswith("test") and f.endswith(".parquet"))
        if not hits:
            raise SystemExit(f"{repo}: no test parquet at refs/convert/parquet")
        if len(hits) > 1:
            raise SystemExit(f"{repo}: {len(hits)} test shards, expected one -- "
                             f"teach the yaml about shards first")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(hf_hub_download(repo, hits[0], repo_type="dataset",
                                    revision="refs/convert/parquet"), dest)
        print(f"[tasks] {task}: {hits[0]} -> {dest}")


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
    os.chdir(Path(__file__).resolve().parent)  # overlay data paths are relative
    ensure_local_tasks()
    # run() resolves both its tasks and its held-out windows through these
    # module globals: the wrapper injects the extra_tasks/ overlay, and the
    # rebuild scores held-out ppl on the SECOND corpus so the scratch
    # report's ppl fields are the domain ppl (WikiText-2 ppl is already in
    # the committed report.json). Baseline and collapsed are both covered:
    # run() evaluates each model state on these same windows.
    real_zs = run_experiment.zero_shot
    real_load = run_experiment.load_heldout_texts
    run_experiment.zero_shot = \
        lambda m, t, tasks, limit=None: real_zs(m, t, tasks, limit,
                                                include_path="extra_tasks")
    run_experiment.load_heldout_texts = \
        lambda *a, **k: real_load("local:" + domain_file())
    for d in sys.argv[1:]:
        run_dir = Path(d)
        # EXTRA_ONLY=boolq: repair mode -- re-run just these tasks on a fresh
        # rebuild and merge them into the existing sidecar (e.g. for a task
        # that OOM'd or 429'd on the first pass)
        only = os.environ.get("EXTRA_ONLY", "")
        tasks = only or EXTRA_TASKS
        if not (run_dir / "report.json").exists():
            print(f"[skip] {run_dir}: no report.json (incomplete run)")
            continue
        if (run_dir / "extra_bench.json").exists() and not only:
            print(f"[done] {run_dir}: extra_bench.json already present")
            continue
        if only and not (run_dir / "extra_bench.json").exists():
            raise SystemExit(f"{run_dir}: EXTRA_ONLY repair needs an existing "
                             f"extra_bench.json to merge into")
        stored = json.loads((run_dir / "config.json").read_text())
        stored.setdefault("fit_steps", 0)  # legacy pre-fit configs, as rerun_bench
        stored.setdefault("tail_frac", 0.0)
        cfg = RunConfig(**{**stored,
                           "bench_tasks": tasks,
                           "bench_limit": None,
                           "out_dir": SCRATCH,
                           "skip_existing": True})
        if cfg.name() != run_dir.name:
            raise SystemExit(f"{run_dir}: config does not round-trip to this "
                             f"name (would rebuild {cfg.name()}) -- fix "
                             f"config.json first")

        metrics = run_experiment.run(cfg)

        if only:  # repair: merge just the re-run tasks into the sidecar
            out = json.loads((run_dir / "extra_bench.json").read_text())
            for state, block in (metrics.get("zero_shot") or {}).items():
                out.setdefault("zero_shot", {}).setdefault(state, {}).update(block)
            print(f"[done] {run_dir.name} -> extra_bench.json (merged {only})")
        else:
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
            print(f"[done] {run_dir.name} -> extra_bench.json")
        (run_dir / "extra_bench.json").write_text(json.dumps(out, indent=2))
        shutil.rmtree(Path(SCRATCH) / run_dir.name, ignore_errors=True)


if __name__ == "__main__":
    main()
