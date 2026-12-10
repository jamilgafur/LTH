#!/usr/bin/env python
# score_damage.py -- do the span heuristics PREDICT collapse damage?
#
# The paper's core claim is that activation similarity identifies safe spans.
# This script tests that claim directly: probe every contiguous span of a given
# width, score it with the heuristics (Relative Variance, Block Redundancy,
# Prediction Shift, Collapse Score), collapse ONLY that span (no recovery
# training), and measure the held-out perplexity damage. Then rank-correlate
# each score against the measured damage (Spearman rho).
#
# A useful score must correlate with damage: high Collapse Score (or low
# Prediction Shift) should mean small damage. We report rho per score and a
# scatter figure (fig5_score_damage) per model.
#
# Usage: ../../.env/bin/python score_damage.py --model opt-350m \
#            --device cuda --eval-windows 64 [--width 2]
#        ../../.env/bin/python score_damage.py --model toy-lm --device cpu
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

import torch

from pyPrune.collapseMethods import collapse_only

from config import RunConfig
from eval_benchmarks import held_out_flag, load_heldout_texts
from evaluate import perplexity
from heuristics import (collapse_score, group_by_sliding_window,
                        layer_activation_stats, span_redundancy,
                        virtual_bypass_kl)
from model_io import load_corpus, load_model, resolve_device

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def spearman(xs, ys):
    """Spearman rank correlation (no scipy dependency)."""
    def ranks(v):
        # average-tie ranks
        _, inv = np.unique(v, return_inverse=True)
        counts = np.bincount(inv)
        means = np.cumsum(counts) - counts / 2.0
        return means[inv]
    rx, ry = ranks(np.asarray(xs, float)), ranks(np.asarray(ys, float))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def probe_spans(model, tokenizer, calib_texts, eval_texts, width, stack,
                eval_max_length, max_length, progress_path=None,
                fingerprint=None):
    """Score and damage every contiguous span of `width` layers.

    Damage is the held-out perplexity change from collapsing ONLY that span
    (mean merge, no recovery training): the raw cost the score must predict.
    `progress_path` caches probed rows so a killed job resubmitted to Slurm
    resumes at the first unprobed span (skipped when `fingerprint` differs)."""
    rows, base = [], None
    if progress_path and Path(progress_path).exists():
        try:
            prog = json.loads(Path(progress_path).read_text())
        except (OSError, ValueError):
            prog = {}
        if prog.get("fingerprint") == fingerprint:
            rows, base = prog.get("rows", []), prog.get("base")
            print(f"[probe] resuming: {len(rows)} span(s) already probed")
    stats = layer_activation_stats(model, tokenizer, calib_texts, max_length, stack)
    var = stats["var"]
    n = len(var)
    global_median = sorted(var)[n // 2]
    if base is None:
        base = perplexity(model, tokenizer, eval_texts, eval_max_length)["ppl"]
    done = {tuple(r["span"]) for r in rows}
    for start in range(0, n - width + 1):
        end = start + width - 1
        if (start, end) in done:
            continue
        rel_var = (sorted(var[start:end + 1])[(end - start) // 2] / global_median
                   if global_median > 0 else 1.0)
        red = span_redundancy(model, tokenizer, calib_texts, (start, end),
                              max_length, stack)
        kl = virtual_bypass_kl(model, tokenizer, calib_texts, (start, end),
                               max_length, stack)
        collapsed = collapse_only(model=model, compression_set=[(start, end)],
                                  merge="mean", stack_name=stack,
                                  device=str(next(model.parameters()).device))
        ppl = perplexity(collapsed, tokenizer, eval_texts, eval_max_length)["ppl"]
        del collapsed
        rows.append({"span": [start, end], "rel_var": rel_var, "redundancy": red,
                     "kl": kl, "score": collapse_score(red, rel_var, kl),
                     "ppl_base": base, "ppl_collapsed": ppl,
                     "damage": ppl - base})
        print(f"[probe] span ({start},{end}) damage={rows[-1]['damage']:+.3f} "
              f"score={rows[-1]['score']:.3f} kl={kl:.3f} red={red:.3f}")
        if progress_path:
            # atomic swap: a kill during the write keeps the previous rows
            Path(progress_path).parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(progress_path).with_suffix(".tmp")
            tmp.write_text(json.dumps({"fingerprint": fingerprint,
                                       "base": base, "rows": rows}))
            tmp.replace(Path(progress_path))
    return rows


def write_report(model_name, width, rows, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    damages = [r["damage"] for r in rows]
    corrs = {}
    for key in ("score", "kl", "redundancy", "rel_var"):
        corrs[key] = spearman([r[key] for r in rows], damages)
    # the sign convention: score and redundancy are "higher = safer", kl is
    # "higher = more damage", so a good score has rho<0 vs damage for
    # score/redundancy and rho>0 for kl.
    lines = [f"# Heuristic scores vs. measured collapse damage ({model_name}, "
             f"width {width}, n={len(rows)})",
             "",
             "Damage is the held-out perplexity change from collapsing only the "
             "span (mean merge, no recovery). Spearman rho against damage; a "
             "predictive score must be non-zero in its expected direction "
             "(score/redundancy: negative; kl: positive; rel_var: negative).",
             "",
             "| score | spearman rho vs damage |",
             "|---|---|"]
    for key, rho in corrs.items():
        lines.append(f"| {key} | {rho:.3f} |")
    lines += ["", "| span | rel_var | redundancy | kl | score | damage |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['span']} | {r['rel_var']:.3f} | {r['redundancy']:.3f} "
                     f"| {r['kl']:.3f} | {r['score']:.3f} | {r['damage']:+.3f} |")
    (out / "score_damage.md").write_text("\n".join(lines) + "\n")
    (out / "score_damage.json").write_text(
        json.dumps({"model": model_name, "width": width, "correlations": corrs,
                    "rows": rows}, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("score", "kl")):
        ax.scatter([r[key] for r in rows], damages)
        for r in rows:
            ax.annotate(f"{r['span'][0]}-{r['span'][1]}",
                        (r[key], r["damage"]), fontsize=6)
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xlabel(key)
        ax.set_ylabel("held-out ppl damage (collapsed - base)")
        ax.set_title(f"{key}: rho={corrs[key]:.2f}")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Score vs. damage, {model_name} (width {width})")
    fig.tight_layout()
    fig.savefig(out / "fig5_score_damage.png", dpi=150)
    fig.savefig(out / "fig5_score_damage.pdf")
    print(f"[score_damage] wrote {out}/score_damage.md and fig5_score_damage.*")
    return corrs


def main():
    defaults = RunConfig()
    p = argparse.ArgumentParser(description="validate span scores against damage")
    p.add_argument("--model", default="toy-lm")
    p.add_argument("--width", type=int, default=2, help="span width to probe")
    p.add_argument("--variance-tol", type=float, default=defaults.variance_tol,
                   help="tolerance, used only for the span-grouping sanity check")
    p.add_argument("--corpus", default=defaults.corpus)
    p.add_argument("--max-length", type=int, default=defaults.max_length)
    p.add_argument("--eval-source", default=defaults.eval_source)
    p.add_argument("--eval-windows", type=int, default=64)
    p.add_argument("--eval-max-length", type=int, default=defaults.eval_max_length)
    p.add_argument("--device", default=defaults.device)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--stack", default=None)
    p.add_argument("--out", default=str(HERE / "paper_assets" / "score_damage"))
    a = p.parse_args()

    model, tokenizer, _ = load_model(a.model, a.device, a.dtype)
    # same calibration cap as run_experiment: scoring passes are
    # O(corpus x spans) forwards and die on the 23k-paragraph corpus
    calib_texts = load_corpus(a.corpus)[:64]
    eval_texts, meta = load_heldout_texts(
        a.eval_source, a.eval_windows, a.eval_max_length, fallback=a.corpus)
    meta["held_out"] = held_out_flag(meta, a.corpus)
    if not meta["held_out"]:
        print(f"[score_damage] WARNING: eval is NOT held out ({meta.get('source')}) "
              "-- correlations are still meaningful (same eval for all spans) "
              "but the absolute damages are not citable")

    rows = probe_spans(model, tokenizer, calib_texts, eval_texts, a.width,
                       a.stack, a.eval_max_length, a.max_length,
                       progress_path=Path(a.out) / "progress.json",
                       fingerprint={k: v for k, v in vars(a).items()
                                    if k not in ("out", "device", "dtype")})
    # sanity: what the variance grouping would have picked
    stats = layer_activation_stats(model, tokenizer, calib_texts, a.max_length, a.stack)
    groups = group_by_sliding_window(stats["var"], tol=a.variance_tol)
    print(f"[score_damage] variance grouping (tol={a.variance_tol}) -> {groups}")
    write_report(a.model, a.width, rows, Path(a.out))


if __name__ == "__main__":
    main()
