#!/usr/bin/env python
# eval_benchmarks.py -- held-out evaluation for this study.
#
# The calibration / recovery corpus is NOT a valid evaluation set (recovery
# training runs on it, which flatters the compressed model), so paper numbers
# come from here:
#   * held-out perplexity: WikiText-2 test split (via `datasets`), or a local
#     held-out file as an offline fallback;
#   * zero-shot accuracy: lm-evaluation-harness tasks, if installed.
#
# Both degrade gracefully: an unavailable benchmark is reported as
# {"skipped": "<reason>"} so study runs never fail on missing optional deps.
#
# Usage (offline eval of any saved checkpoint, e.g. runs/<run>/ablated_model):
#   python eval_benchmarks.py --model-path runs/<run>/ablated_model --out bench.json
import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_TASKS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande"]
# scored-by-generation stems (gsm8k, MATH, asdiv, drop, ...) -- see _task_limit
GEN_TASK_STEMS = ("gsm", "hendrycks_math", "minerva_math", "asdiv", "drop")
GEN_LIMIT = 256
# per-task doc caps on top of the caller's limit: BLiMP is 67 subtasks x 1k
# docs each, far more than its aggregate delta needs (250/subtask still pools
# ~17k judgments)
TASK_LIMITS = {"blimp": 250}


def _chunk_text(text: str, chunk_chars: int) -> List[str]:
    """Split into contiguous windows of ~chunk_chars (one eval window each)."""
    return [text[i:i + chunk_chars] for i in range(0, len(text), chunk_chars)]


def load_heldout_texts(source: str = "wikitext2", windows: int = 256,
                       max_length: int = 512,
                       fallback: Optional[str] = None) -> Tuple[List[str], dict]:
    """Held-out eval windows plus a metadata dict describing where they came
    from. `source` is 'wikitext2' (downloaded once via `datasets`), or
    'local:<path>'. If the dataset is unavailable (no `datasets`, no network),
    falls back to `fallback` text file and says so in the metadata.
    """
    meta = {"source": source, "windows_requested": windows,
            "max_length": max_length}
    chunk_chars = max_length * 6  # ~4 chars/token; perplexity() truncates exactly
    texts: List[str] = []
    if source.startswith("local:"):
        path = Path(source[len("local:"):])
        meta["source"] = f"local:{path}"
        texts = [t for t in _chunk_text(path.read_text(), chunk_chars) if t.strip()]
    else:
        try:
            from datasets import load_dataset
            # hub ids must be namespaced: bare "wikitext" is rejected by
            # current `datasets`, and the except below would silently fall
            # back to the recovery corpus (a memorized ppl, not quality)
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                              split="test")
            texts = [t for t in _chunk_text("\n".join(ds["text"]), chunk_chars)
                     if t.strip()]
            meta["dataset"] = "Salesforce/wikitext:wikitext-2-raw-v1:test"
        except Exception as exc:  # offline / missing dep -> honest fallback
            meta["fallback_used"] = f"{type(exc).__name__}: {exc}"
            if fallback and Path(fallback).exists():
                path = Path(fallback)
                texts = [t for t in _chunk_text(path.read_text(), chunk_chars)
                         if t.strip()]
                meta["source"] = f"local:{path}"
    texts = texts[:windows]
    meta["windows"] = len(texts)
    if not texts:
        raise ValueError("no evaluable held-out texts; pass --eval-source local:<file>")
    return texts, meta


def held_out_flag(meta: dict, recovery_corpus: str) -> bool:
    """True when the eval windows do NOT come from the recovery corpus.
    Evaluating on the text the recovery training just fit measures
    memorization, so paper tables must only cite held-out runs. Unknown
    provenance counts as not held-out."""
    src = str(meta.get("source", ""))
    if not src:
        return False
    return not (src.startswith("local:")
                and Path(src[len("local:"):]).resolve()
                == Path(recovery_corpus).resolve())


def perplexity(model, tokenizer, texts: Sequence[str], max_length: int = 512
               ) -> Dict[str, float]:
    """Mean next-token NLL / perplexity over the held-out windows."""
    import torch

    device = next(model.parameters()).device
    total_nll, total_tok = 0.0, 0
    with torch.no_grad():
        for text in texts:
            ids = tokenizer.encode(text)[:max_length]
            if len(ids) < 2:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=inp, labels=inp)
            n = inp.shape[1] - 1  # causal shift
            total_nll += out.loss.item() * n
            total_tok += n
    if total_tok == 0:
        raise ValueError("No evaluable tokens; texts are too short.")
    nll = total_nll / total_tok
    return {"nll": nll, "ppl": math.exp(min(nll, 20.0)), "tokens": total_tok}


def _metric(metrics: dict, name: str):
    """Metric lookup across lm-eval versions: >=0.4.5 keys metrics
    '<metric>,<filter>' (e.g. 'acc_norm,none'), older releases use '<metric>'."""
    for k, v in metrics.items():
        if k == name or k.startswith(f"{name},"):
            return v
    return None


def _task_limit(task: str, limit: Optional[int]) -> Optional[int]:
    """Generation tasks score by decoding; the full math suites would mean
    hours of generation (MATH alone is 5k problems), so those get a doc cap."""
    if task.startswith(GEN_TASK_STEMS):
        return min(limit, GEN_LIMIT) if limit else GEN_LIMIT
    cap = TASK_LIMITS.get(task)
    if cap is not None:
        return min(limit, cap) if limit else cap
    return limit


def zero_shot(model, tokenizer, tasks: Sequence[str] = DEFAULT_TASKS,
              limit: Optional[int] = None,
              include_path: Optional[str] = None) -> Dict:
    """Zero-shot accuracy via lm-evaluation-harness; {"skipped": reason} when
    the package is not installed. Tasks are scored one at a time so a single
    bad task name only drops that task, and group tasks (e.g. hendrycks_math)
    additionally store their aggregate under the group name. `include_path`,
    if given, registers a local task overlay (e.g. extra_tasks/) first."""
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
        task_manager = None
        if include_path:
            from lm_eval.tasks import TaskManager
            task_manager = TaskManager(include_path=include_path)
    except ImportError as exc:
        return {"skipped": f"lm-eval-harness not installed ({exc})"}
    try:
        # batch_size="auto": lm-eval scores batch 1 by default (60k forwards
        # for the 5-task suite); auto finds the largest batch that fits
        # max_batch_size: the auto-detected 64 OOMs on long-context tasks
        # (boolq) at 7B+ while the distillation teacher is still resident
        lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size="auto",
                  max_batch_size=16)
    except Exception as exc:  # never kill a run over an eval
        return {"skipped": f"{type(exc).__name__}: {exc}"}
    out = {}
    for task in tasks:
        try:
            res = lm_eval.simple_evaluate(model=lm, tasks=[task],
                                          limit=_task_limit(task, limit),
                                          num_fewshot=0,
                                          task_manager=task_manager)
        except Exception as exc:  # task download failures etc.
            out[task] = {"skipped": f"{type(exc).__name__}: {exc}"}
            continue
        blocks = dict(res.get("results", {}))
        blocks.update(res.get("groups") or {})
        for name, m in blocks.items():
            acc_norm = _metric(m, "acc_norm")
            acc = acc_norm if acc_norm is not None else _metric(m, "acc")
            err_key = "acc_norm_stderr" if acc_norm is not None else "acc_stderr"
            out[name] = {"acc": acc, "acc_norm": acc_norm,
                         "stderr": _metric(m, err_key)}
    return out


def hellaswag_acc(zs: Optional[dict]) -> Optional[float]:
    """HellaSwag accuracy from a zero-shot task block (acc_norm preferred),
    None when that task is missing or was skipped. Never falls back to
    another task's number."""
    task = (zs or {}).get("hellaswag") or {}
    acc_norm = task.get("acc_norm")
    return acc_norm if acc_norm is not None else task.get("acc")


def run_benchmarks(model, tokenizer, source: str = "wikitext2",
                   windows: int = 256, max_length: int = 512,
                   tasks: Sequence[str] = DEFAULT_TASKS,
                   fallback: Optional[str] = None,
                   limit: Optional[int] = None) -> Dict:
    """The full held-out evaluation for one model state: held-out perplexity
    + zero-shot suite. Never raises: an unavailable benchmark is reported as
    {"skipped": reason}."""
    try:
        texts, meta = load_heldout_texts(source, windows, max_length, fallback)
        heldout = {**meta, **perplexity(model, tokenizer, texts, max_length)}
    except Exception as exc:
        print(f"[benchmarks] held-out ppl skipped: {type(exc).__name__}: {exc}")
        heldout = {"skipped": f"{type(exc).__name__}: {exc}"}
    zs = (zero_shot(model, tokenizer, tasks, limit) if tasks
          else {"skipped": "no tasks requested"})
    return {"heldout": heldout, "zero_shot": zs}


def main():
    p = argparse.ArgumentParser(description="held-out benchmark evaluation")
    p.add_argument("--model-path", required=True,
                   help="HF checkpoint dir (e.g. runs/<run>/ablated_model)")
    p.add_argument("--tokenizer-path", default=None)
    p.add_argument("--eval-source", default="wikitext2")
    p.add_argument("--eval-windows", type=int, default=256)
    p.add_argument("--eval-max-length", type=int, default=512)
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--limit", type=int, default=None,
                   help="cap items per zero-shot task (smoke tests)")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float32",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--out", default="benchmark.json")
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = a.device if a.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    tok_src = a.tokenizer_path or a.model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    model = AutoModelForCausalLM.from_pretrained(
        a.model_path,
        dtype=getattr(torch, a.dtype)).to(device).eval()
    bench = run_benchmarks(model, tokenizer, a.eval_source, a.eval_windows,
                           a.eval_max_length,
                           [t.strip() for t in a.tasks.split(",") if t.strip()],
                           limit=a.limit)
    Path(a.out).write_text(json.dumps(bench, indent=2))
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
