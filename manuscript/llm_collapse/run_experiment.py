# run_experiment.py -- one paper run: load an LLM, evaluate the baseline,
# identify the contiguous layer spans whose feature representations are
# similar (the four Transfer heuristics in heuristics.py), collapse ALL of
# them into single collapsed layers with pyPrune.collapseMethods in one pass,
# fine-tune once, re-evaluate, and save the run record.
#
# One run = one paper data point:
#   runs/<name>/report.json    all metrics before/after the collapse
#   runs/<name>/config.json    the exact configuration
import argparse
import copy
import gc
import importlib
import json
import random
import sys
from pathlib import Path
from typing import List

# repo root on sys.path so `pyPrune` imports without installation
# (eval_benchmarks.py lives in this study folder)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from pyPrune.collapseMethods import collapse_only, find_decoder_stack, remove_layers

from config import RunConfig
from model_io import load_corpus, load_model, resolve_device, sample_prompt_set
from evaluate import (benchmark, best_window, footprint, generate_samples,
                      layer_block_influence,
                      layer_relevance, perplexity)
from eval_benchmarks import held_out_flag, load_heldout_texts, zero_shot
from finetune import finetune, fit_collapsed
from replacements import build_surrogate
import wandb_utils
from heuristics import analyze_spans, gate_spans, span_mergeable


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _load_replacement(spec: str):
    """'pkg.mod.Class' -> the user's replacement model class."""
    mod_name, _, cls_name = spec.rpartition(".")
    if not mod_name:
        raise ValueError(f"--replacement must be a dotted path like 'mymod.MyLayer', got {spec!r}")
    return getattr(importlib.import_module(mod_name), cls_name)


PHASE_KEYS = ("pretrain", "baseline", "heuristics", "fit", "finetune", "collapse",
              "collapsed", "zero_shot")


def collapsed_param_names(model, stack_name, spans) -> List[str]:
    """Module-name prefixes (e.g. 'model.layers.9.') of the layers installed in
    place of `spans`, for finetune()'s trainable filter. The trailing dot keeps
    'layers.1.' from also matching 'layers.10.'."""
    _, stack = find_decoder_stack(model, stack_name)
    want, off = set(), 0
    for s, e in sorted(spans):
        want.add(id(stack[s - off]))
        off += e - s
    return [f"{n}." for n, m in model.named_modules() if id(m) in want]


def _load_progress(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _save_progress(path: Path, payload: dict) -> None:
    # atomic swap: a kill during the write leaves the previous progress intact
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def parse_args() -> RunConfig:
    p = argparse.ArgumentParser(description="contiguous layer collapse for LLMs")
    defaults = RunConfig()
    p.add_argument("--model", default=defaults.model)
    p.add_argument("--span-policy", default=defaults.span_policy,
                   choices=["variance", "relevance", "random", "tiling", "shortgpt", "none"],
                   help="'none' = the control arm: collapse nothing but run "
                        "the identical recovery training + eval")
    p.add_argument("--variance-tol", type=float, default=defaults.variance_tol)
    p.add_argument("--collapse-width", type=int, default=defaults.collapse_width)
    p.add_argument("--collapse-start", type=int, default=defaults.collapse_start)
    p.add_argument("--w-max", type=int, default=defaults.w_max,
                   help="dose cap per span (variance policy chunking)")
    p.add_argument("--kl-max", type=float, default=defaults.kl_max,
                   help="acceptance gate: max virtual-bypass KL in nats")
    p.add_argument("--score-min", type=float, default=defaults.score_min,
                   help="acceptance gate: min Collapse Score")
    p.add_argument("--budget-frac", type=float, default=defaults.budget_frac,
                   help="dose budget: max fraction of layers collapsed")
    p.add_argument("--stem-frac", type=float, default=defaults.stem_frac,
                   help="depth gate: stem fraction demoted in span ranking")
    p.add_argument("--tail-frac", type=float, default=defaults.tail_frac,
                   help="depth gate: stack-top fraction demoted in span ranking "
                        "(0 = historical behavior, no tail protection)")
    p.add_argument("--fit-steps", type=int, default=defaults.fit_steps,
                   help="fit each collapsed layer to the span it replaces before "
                        "recovery (0 = blind weight merge, historical arm)")
    p.add_argument("--fit-lr", type=float, default=defaults.fit_lr,
                   help="AdamW lr of the per-layer fit")
    p.add_argument("--span-loss", choices=["rel", "chan"], default=defaults.span_loss,
                   help="surrogate fit loss: rel = historical relative MSE, "
                        "chan = per-channel relative MSE (anti-smoothing)")
    p.add_argument("--surrogate-ratio", type=float, default=defaults.surrogate_ratio,
                   help="replace each span with one shrunken decoder layer "
                        "(FFN width ratio, e.g. 0.25); 0 = off")
    p.add_argument("--surrogate-init", default=defaults.surrogate_init,
                   choices=["random", "mag"],
                   help="shrunken-FFN init: random re-init (historical) or "
                        "'mag' = keep the trained sandwich's top units")
    p.add_argument("--collapse-mode", default=defaults.collapse_mode,
                   choices=["merge", "drop"],
                   help="'merge' collapses each span into one layer (ours); "
                        "'drop' removes it outright (layer-drop baseline at "
                        "matched spans)")
    p.add_argument("--merge", default=defaults.merge, choices=["mean", "middle", "first", "last"])
    p.add_argument("--replacement", default=defaults.replacement,
                   help="dotted path to a user model class (module.Class) installed "
                        "in place of each collapsed span; overrides --merge")
    p.add_argument("--pretrain-steps", type=int, default=defaults.pretrain_steps,
                   help="train the baseline before evaluating (needed for random-init toy models)")
    p.add_argument("--finetune-steps", type=int, default=defaults.finetune_steps,
                   help="post-collapse retraining steps for recovery")
    p.add_argument("--finetune-lr", type=float, default=defaults.finetune_lr)
    p.add_argument("--distill-lambda", type=float, default=defaults.distill_lambda,
                   help="recovery loss = CE + lambda*KL(pre-collapse model || student)")
    p.add_argument("--kd-on-policy", type=float, default=defaults.kd_on_policy,
                   help="fraction of recovery steps distilling on the student's own "
                        "generated continuations (LLM-QAT anti-loop recipe); "
                        "0 = teacher-forced corpus windows only")
    p.add_argument("--on-policy-len", type=int, default=defaults.on_policy_len,
                   help="tokens per on-policy window (prefix + generated)")
    p.add_argument("--on-policy-kl", choices=["sum", "mean"],
                   default=defaults.on_policy_kl,
                   help="on-policy KL scale: sum (historical batchmean) or "
                        "mean (per-token, CE-scale corrective gradient)")
    p.add_argument("--finetune-trainable", default=defaults.finetune_trainable,
                   help="comma list of param-name substrings to train during "
                        "recovery (e.g. 'norm,bias'); default: everything")
    p.add_argument("--corpus", default=defaults.corpus)
    p.add_argument("--max-length", type=int, default=defaults.max_length)
    p.add_argument("--eval-source", default=defaults.eval_source,
                   help="held-out evaluation corpus: 'wikitext2' or 'local:<file>'; "
                        "falls back to --corpus offline (never trained on it beyond "
                        "recovery, see README)")
    p.add_argument("--eval-windows", type=int, default=defaults.eval_windows)
    p.add_argument("--eval-max-length", type=int, default=defaults.eval_max_length)
    p.add_argument("--bench-tasks", default=defaults.bench_tasks,
                   help="comma list of lm-eval-harness zero-shot tasks ('' to skip)")
    p.add_argument("--bench-limit",
                   type=lambda s: None if str(s).lower() == "none" else int(s),
                   default=defaults.bench_limit,
                   help="cap items per zero-shot task (smoke tests)")
    p.add_argument("--max-new-tokens", type=int, default=defaults.max_new_tokens)
    p.add_argument("--sample-prompts", type=int, default=defaults.sample_prompts,
                   help="number of qualitative generation prompts (audit: 8)")
    p.add_argument("--sample-prompt-mode",
                   choices=("truncated", "sentences", "both"),
                   default=defaults.sample_prompt_mode,
                   help="generation prompt set: historical truncated titles, "
                        "held-out test-split sentences, or both")
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--stack", default=defaults.stack,
                   help="decoder stack path for encoder-decoder/multi-tower models")
    p.add_argument("--device", default=defaults.device)
    p.add_argument("--dtype", default=defaults.dtype)
    p.add_argument("--out-dir", default=defaults.out_dir)
    p.add_argument("--wandb", action="store_true", help="log metrics to Weights & Biases")
    p.add_argument("--wandb-project", default="lth-llm-collapse")
    p.add_argument("--run-name", default=defaults.run_name)
    p.add_argument("--skip-existing", action="store_true")
    cfg = RunConfig(**vars(p.parse_args()))
    if cfg.surrogate_ratio and cfg.replacement:
        raise SystemExit("--surrogate-ratio and --replacement are mutually exclusive")
    if cfg.surrogate_ratio and cfg.collapse_mode == "drop":
        raise SystemExit("--surrogate-ratio needs collapse-mode merge (drop installs nothing)")
    if cfg.surrogate_init != "random" and not cfg.surrogate_ratio:
        raise SystemExit("--surrogate-init only applies to --surrogate-ratio spans")
    return cfg


def run(cfg: RunConfig) -> dict:
    run_dir = Path(cfg.out_dir) / cfg.name()
    stored = (json.loads((run_dir / "config.json").read_text())
              if (run_dir / "config.json").exists() else {})
    volatile = {"skip_existing", "out_dir", "run_name", "device",
                "wandb", "wandb_project"}
    cfg_now = cfg.to_dict()
    # a stored config missing a key predates that knob and behaved as its
    # default: filling defaults keeps old runs reusable when fields are added
    defaults = RunConfig().to_dict()
    filled = {**{k: defaults[k] for k in cfg_now if k not in stored}, **stored}
    same = ({k: v for k, v in filled.items() if k not in volatile}
            == {k: v for k, v in cfg_now.items() if k not in volatile})
    if cfg.skip_existing and (run_dir / "report.json").exists():
        if same:
            print(f"[skip] {run_dir} already complete")
            return json.loads((run_dir / "report.json").read_text())
        print(f"[skip] {run_dir} exists but was made with a different config -- re-running")
    run_dir.mkdir(parents=True, exist_ok=True)
    for p in run_dir.glob("*.tmp"):
        p.unlink()  # half-written checkpoints never promoted: quota garbage
    phase_path = run_dir / "phase.json"  # phase progress (resume a killed job)
    if stored and not same:
        # a training checkpoint or report from another config would resume or
        # answer the wrong run: a killed re-run must not leave the old
        # report.json behind for --skip-existing to later call "complete"
        for p in run_dir.glob("*_ckpt.pt"):
            p.unlink()
        phase_path.unlink(missing_ok=True)
        (run_dir / "report.json").unlink(missing_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    pretrain_ckpt, finetune_ckpt = run_dir / "pretrain_ckpt.pt", run_dir / "finetune_ckpt.pt"
    wb = wandb_utils.init_run(cfg.wandb_project, cfg.name(), cfg.to_dict(), cfg.wandb)

    set_seed(cfg.seed)
    model, tokenizer, load_report = load_model(cfg.model, cfg.device, cfg.dtype,
                                               seed=cfg.seed)
    texts = load_corpus(cfg.corpus)
    # heuristics calibration is capped: their scoring passes are
    # O(corpus x spans) forwards and the nightly run died inside them when
    # the corpus became 23k paragraphs. Recovery training uses `texts`
    # uncapped -- capping that would be memorization again.
    calib_texts = texts[:64]
    # held-out evaluation: never the recovery corpus (see eval_benchmarks.py)
    eval_texts, eval_meta = load_heldout_texts(
        cfg.eval_source, cfg.eval_windows, cfg.eval_max_length, fallback=cfg.corpus)
    eval_meta["held_out"] = held_out_flag(eval_meta, cfg.corpus)
    if not eval_meta["held_out"]:
        print(f"[eval] WARNING: eval corpus IS the recovery corpus "
              f"({eval_meta.get('source')}) -- perplexity will measure "
              "memorization; paper tables exclude this run (use "
              "--eval-source wikitext2 for citable numbers)")
    prompts = [p for p, _ in sample_prompt_set(cfg.sample_prompt_mode, texts,
                                               cfg.sample_prompts)]
    metrics = {"config": cfg.to_dict(), "load": load_report,
               "eval_source": eval_meta}

    # phase progress: a killed job (e.g. out of time on a preemptible queue)
    # resubmitted with --skip-existing resumes after the last finished phase
    spans, skipped, resumed = None, [], False
    progress = _load_progress(phase_path) if same else {}
    for k in PHASE_KEYS:
        if k in progress:
            metrics[k] = progress[k]
    if "spans" in progress:
        spans = [tuple(s) for s in progress["spans"]]
        skipped = [tuple(s) for s in progress.get("skipped_spans", [])]
        resumed = True
    if progress:
        print(f"[resume] {run_dir}: phases already done "
              f"{sorted(k for k in progress if k in PHASE_KEYS)}")

    def checkpoint():
        payload = {k: metrics[k] for k in PHASE_KEYS if k in metrics}
        if spans is not None:
            payload["spans"] = [list(s) for s in spans]
            payload["skipped_spans"] = [list(s) for s in skipped]
        _save_progress(phase_path, payload)

    # 0. pretrain the baseline (random-init models are meaningless without this)
    if cfg.pretrain_steps:
        if "pretrain" in metrics and pretrain_ckpt.exists():
            state = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
            # "params": trained params only (new); "model": old full-dict format
            model.load_state_dict(state.get("params") or state["model"], strict=False)
            print("[resume] pretrain already done -- loaded its weight snapshot")
        else:
            metrics["pretrain"] = finetune(model, tokenizer, texts, cfg.pretrain_steps,
                                           cfg.finetune_lr, cfg.max_length, cfg.seed,
                                           log_fn=wandb_utils.step_logger(wb, "pretrain/loss"),
                                           ckpt_path=pretrain_ckpt)
            print(f"[pretrain] {metrics['pretrain']}")
            checkpoint()

    # 1. baseline
    bench_tasks = [t.strip() for t in cfg.bench_tasks.split(",") if t.strip()]
    if "baseline" not in metrics:
        metrics["baseline"] = {
            "perplexity": perplexity(model, tokenizer, eval_texts, cfg.eval_max_length),
            "footprint": footprint(model, cfg.stack),
            "benchmark": benchmark(model, tokenizer, eval_texts[0], cfg.max_length),
            "samples": generate_samples(model, tokenizer, prompts, cfg.max_new_tokens),
            "samples_sampled": generate_samples(model, tokenizer, prompts,
                                                cfg.max_new_tokens, do_sample=True),
        }
        metrics["zero_shot"] = {"baseline": zero_shot(model, tokenizer, bench_tasks,
                                                      cfg.bench_limit)} if bench_tasks else {}
        checkpoint()
    else:
        print("[resume] baseline eval already done")
    print(f"[eval] baseline ppl={metrics['baseline']['perplexity']['ppl']:.3f} "
          f"params={metrics['baseline']['footprint']['params']:,} "
          f"layers={metrics['baseline']['footprint']['layers']}")

    # 2. identify the collapse spans with the Transfer heuristics
    stack_name, stack = find_decoder_stack(model, cfg.stack)
    if resumed:
        print(f"[resume] span identification already done -> {spans or '(none)'}")
    elif cfg.span_policy == "variance":
        # dynamic sliding-window grouping (Transfer rule) + per-span scoring
        # (relative variance / redundancy / virtual-bypass KL), then the
        # acceptance gate: width cap, kl <= kl_max, score >= score_min, and
        # a global dose budget (rejections are logged, not silently dropped)
        analysis = analyze_spans(model, tokenizer, calib_texts,
                                 cfg.variance_tol, cfg.max_length,
                                 stack_name=cfg.stack, w_max=cfg.w_max)
        accepted, rejected = gate_spans(analysis["spans"], n_layers=len(stack),
                                        kl_max=cfg.kl_max,
                                        score_min=cfg.score_min,
                                        budget_frac=cfg.budget_frac,
                                        w_max=cfg.w_max,
                                        stem_frac=cfg.stem_frac,
                                        tail_frac=cfg.tail_frac)
        analysis["gate"] = {"accepted": [s["span"] for s in accepted],
                            "rejected": rejected,
                            "kl_max": cfg.kl_max, "score_min": cfg.score_min,
                            "budget_frac": cfg.budget_frac}
        spans = [tuple(s["span"]) for s in accepted]
        metrics["heuristics"] = analysis
        if rejected:
            print(f"[gate] rejected {rejected}")
    elif cfg.span_policy == "relevance":
        relevance = layer_relevance(model, tokenizer, calib_texts, cfg.max_length,
                                      stack_name=cfg.stack)
        start = cfg.collapse_start if cfg.collapse_start is not None \
            else best_window(relevance, cfg.collapse_width)[0]
        spans = [(start, start + cfg.collapse_width - 1)]
        metrics["heuristics"] = {"relevance": relevance}
    elif cfg.span_policy == "random":
        start = cfg.collapse_start if cfg.collapse_start is not None \
            else random.Random(cfg.seed).randrange(0, len(stack) - cfg.collapse_width + 1)
        spans = [(start, start + cfg.collapse_width - 1)]
        metrics["heuristics"] = {}
    elif cfg.span_policy == "tiling":
        # naive baseline: tile the whole stack with spans of collapse_width,
        # no similarity selection (tests whether the selection itself matters)
        spans = [(i, i + cfg.collapse_width - 1)
                 for i in range(0, len(stack) - cfg.collapse_width + 1,
                                cfg.collapse_width)]
        metrics["heuristics"] = {}
    elif cfg.span_policy == "shortgpt":
        # ShortGPT baseline (Men et al. 2024): remove the k lowest
        # block-influence layers, globally over the stack -- so the spans are
        # single layers, and k = budget_frac of the stack (the dose knob)
        bi = layer_block_influence(model, tokenizer, calib_texts, cfg.max_length,
                                   stack_name=cfg.stack)
        k = max(1, int(cfg.budget_frac * len(stack)))
        spans = [(i, i) for i in sorted(sorted(range(len(stack)),
                                               key=bi.__getitem__)[:k])]
        metrics["heuristics"] = {"block_influence": bi, "k": k}
    elif cfg.span_policy == "none":
        # control arm: collapse nothing but run the identical recovery
        # training + eval (separates collapse damage from "just training")
        spans = []
        metrics["heuristics"] = {}
    else:
        raise ValueError(f"unknown span policy {cfg.span_policy!r}")

    # spans crossing a structural boundary (MiMo/DeepSeek dense -> MoE)
    # cannot be mean-merged: skip them and collapse the rest
    keep = [s for s in spans if span_mergeable(model, s, cfg.stack)]
    # += keeps the restored skips of a resumed run (its spans are pre-filtered)
    skipped += [s for s in spans if s not in keep]
    if skipped:
        print(f"[span] skipped unmergeable spans {skipped} "
              "(structurally different layers, e.g. a dense->MoE boundary)")
    spans = keep
    print(f"[span] policy={cfg.span_policy}: collapsing {spans or '(none)'}")
    checkpoint()

    # 3. collapse ALL identified spans into one layer each, in a single pass
    #    (Transfer study: the whole compression set goes before retraining).
    #    --collapse-mode drop removes the spans outright instead (baseline).
    #    The distillation teacher is snapshotted NOW: after the merge the
    #    pre-collapse weights no longer exist anywhere.
    teacher = None
    needs_fit = cfg.fit_steps > 0 and spans and cfg.collapse_mode != "drop"
    if needs_fit or (cfg.finetune_steps > 0 and cfg.distill_lambda > 0):
        # fit_collapsed needs the span's true inputs/outputs, and distillation
        # needs the pre-collapse logits: after the merge those weights no
        # longer exist anywhere
        teacher = copy.deepcopy(model)
    if cfg.span_policy == "none":
        reports, merge_desc = [], "control"
    elif cfg.collapse_mode == "drop":
        # remove spans outright, but never the entire stack: a span set that
        # would drop the last layer is skipped and reported
        reports, done, kept_layers = [], [], len(stack)
        for s, e in sorted(spans, reverse=True):
            w = e - s + 1
            if kept_layers - w < 1:
                skipped.append((s, e))
                print(f"[span] drop: skipping {s, e} -- would remove all layers")
                continue
            reports.append(remove_layers(model, s, w, cfg.stack))
            kept_layers -= w
            done.append((s, e))
        spans = done
        merge_desc = "drop"
    else:
        if cfg.surrogate_ratio:
            replacement = build_surrogate(model, cfg.surrogate_ratio,
                                          cfg.surrogate_init)
            merge_desc = (f"surrogate{cfg.surrogate_ratio}"
                          + ("" if cfg.surrogate_init == "random"
                             else f"-{cfg.surrogate_init}"))
        elif cfg.replacement:
            replacement = _load_replacement(cfg.replacement)
            merge_desc = f"replacement:{cfg.replacement}"
        else:
            replacement, merge_desc = None, cfg.merge
        model = collapse_only(model=model, compression_set=spans, merge=cfg.merge,
                              replacement=replacement,
                              stack_name=cfg.stack,
                              inplace=True,  # the deepcopy alone doubles peak mem at 7B+
                              device=str(resolve_device(cfg.device)))
        reports = getattr(model, "_collapse_reports", [])
    metrics["collapse"] = {
        "spans": [list(s) for s in spans],
        "mode": cfg.collapse_mode,
        "merge": merge_desc,
        "stack": stack_name,
        "reports": reports,
        "layers_collapsed": sum(e - s + 1 for s, e in spans),
        "skipped_spans": [list(s) for s in skipped],
    }

    # 3b. fit every collapsed layer to the span it replaces (Transfer's
    #     function-preserving surrogate init; see finetune.fit_collapsed).
    #     Not part of the phase-progress cache: it is deterministic and the
    #     finetune checkpoint, when present, overwrites its weights anyway.
    if needs_fit and "collapsed" not in metrics:
        metrics["fit"] = fit_collapsed(model, teacher, tokenizer, texts, spans,
                                       cfg.fit_steps, cfg.fit_lr, cfg.max_length,
                                       cfg.seed,
                                       log_fn=wandb_utils.step_logger(wb, "fit/loss"),
                                       stack_name=cfg.stack,
                                       loss_mode=cfg.span_loss)
        print(f"[fit] initial={metrics['fit']['initial_loss']:.4f} "
              f"final={metrics['fit']['final_loss']:.4f} "
              f"trained={metrics['fit']['trained_params']:,}")

    # 4. one post-collapse fine-tuning phase (recovery)
    if cfg.finetune_steps > 0:
        if "collapsed" in metrics:
            print("[resume] recovery training + collapsed eval already done")
        else:
            trainable = (cfg.finetune_trainable.split(",")
                         if cfg.finetune_trainable else None)
            if trainable is not None and needs_fit:
                # the collapsed layers are the surgery site: a restricted
                # recovery (e.g. norm,bias) must still be allowed to tune them
                trainable = trainable + collapsed_param_names(model, cfg.stack, spans)
            if teacher is not None and cfg.distill_lambda == 0:
                # fit is done; without KL recovery the fp16 teacher only eats
                # memory -- at 13B+ it collides with finetune's fp32 student.
                # Move to CPU first: some hidden ref survived plain `= None`
                # (14B OOMed with the teacher's 29GB still allocated), and
                # .to("cpu") frees the GPU storage regardless of who holds it.
                teacher.to("cpu")
                teacher = None
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[mem] pre-finetune "
                      f"{torch.cuda.memory_allocated() / 2**30:.1f}GiB")
            metrics["finetune"] = finetune(model, tokenizer, texts,
                                           cfg.finetune_steps, cfg.finetune_lr,
                                           cfg.max_length, cfg.seed,
                                           log_fn=wandb_utils.step_logger(wb, "finetune/loss"),
                                           trainable=trainable,
                                           ckpt_path=finetune_ckpt,
                                           teacher=teacher,
                                           distill_lambda=cfg.distill_lambda,
                                           kd_on_policy=cfg.kd_on_policy,
                                           on_policy_len=cfg.on_policy_len,
                                           on_policy_kl=cfg.on_policy_kl)
            print(f"[finetune] {metrics['finetune']}")
            checkpoint()

    # 5. re-evaluate the collapsed model
    if "collapsed" not in metrics:
        metrics["collapsed"] = {
            "perplexity": perplexity(model, tokenizer, eval_texts, cfg.eval_max_length),
            "footprint": footprint(model, cfg.stack),
            "benchmark": benchmark(model, tokenizer, eval_texts[0], cfg.max_length),
            "samples": generate_samples(model, tokenizer, prompts, cfg.max_new_tokens),
            "samples_sampled": generate_samples(model, tokenizer, prompts,
                                                cfg.max_new_tokens, do_sample=True),
        }
        if bench_tasks:
            metrics["zero_shot"]["collapsed"] = zero_shot(model, tokenizer, bench_tasks,
                                                          cfg.bench_limit)
        checkpoint()
    else:
        print("[resume] collapsed eval already done")
    metrics["delta_ppl"] = (metrics["collapsed"]["perplexity"]["ppl"]
                            - metrics["baseline"]["perplexity"]["ppl"])
    metrics["param_reduction"] = (1.0 - metrics["collapsed"]["footprint"]["params"]
                                  / metrics["baseline"]["footprint"]["params"])
    b, c = metrics["baseline"], metrics["collapsed"]
    metrics["resource_reduction"] = {
        "params": metrics["param_reduction"],
        "size_mb": 1.0 - c["footprint"]["size_mb"] / b["footprint"]["size_mb"],
        "forward_ms": 1.0 - c["benchmark"]["forward_ms"] / b["benchmark"]["forward_ms"],
    }
    print(f"[eval] collapsed ppl={metrics['collapsed']['perplexity']['ppl']:.3f} "
          f"(delta {metrics['delta_ppl']:+.3f}), params -{metrics['param_reduction']:.1%}")

    (run_dir / "report.json").write_text(json.dumps(metrics, indent=2))
    for p in (pretrain_ckpt, finetune_ckpt, phase_path):
        p.unlink(missing_ok=True)  # run complete: the snapshots are dead weight
    wandb_utils.log_scalars(wb, metrics)  # non-numeric leaves (samples) are skipped
    wandb_utils.finish(wb)
    print(f"[done] {run_dir}")
    return metrics


if __name__ == "__main__":
    run(parse_args())
