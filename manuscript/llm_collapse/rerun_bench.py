#!/usr/bin/env python
# rerun_bench.py -- re-run stored runs with FULL zero-shot benchmarks.
# The table's HS numbers were collected with --bench-limit 100 (±5% stderr,
# not citable). bench_limit is not part of the run name, so each run rebuilds
# in place: same seed -> same spans/fit/recovery, only the benchmark changes.
# Usage: python rerun_bench.py runs/<run_dir> [...]
import json
import sys
from pathlib import Path

import run_experiment
from config import RunConfig

for d in sys.argv[1:]:
    run_dir = Path(d)
    stored = json.loads((run_dir / "config.json").read_text())
    # legacy pre-fit runs have no fit fields; their suffix-free names mean
    # exactly fit-off, so backfill zeros to round-trip the name
    stored.setdefault("fit_steps", 0)
    stored.setdefault("tail_frac", 0.0)
    if "mmlu" not in stored.get("bench_tasks", ""):
        stored["bench_tasks"] = stored.get("bench_tasks", "") + ",mmlu"
    cfg = RunConfig(**{**stored, "bench_limit": None, "skip_existing": True})
    if cfg.name() != run_dir.name:
        raise SystemExit(f"{run_dir}: config no longer round-trips to this "
                         f"name (would write {cfg.name()}) -- fix config.json first")
    print(f"[full-bench] {run_dir}", flush=True)
    run_experiment.run(cfg)
