# finetune.py -- post-collapse fine-tuning, the LLM counterpart of the
# post-compression fine-tuning in the CNN study (../Tranfer). Short LM training
# on the calibration corpus recovers what the collapse lost, and fit_collapsed
# fits each collapsed layer to the span it replaces (the CNN study's LSQ
# function-preserving surrogate init, solved by optimization for decoder
# layers).
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

# repo root on sys.path so `pyPrune` imports without installation
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pyPrune.collapseMethods import find_decoder_stack


def _save_ckpt(path, named, opt, rng, losses, step, kls=None) -> None:
    # atomic swap: a kill during the write leaves the previous checkpoint intact.
    # Only the trained params are stored: the frozen model is rebuilt by the
    # deterministic pipeline, and a full state_dict is a 13-55GB write whose
    # tail the home quota kept truncating (zip corruption killed whole waves).
    tmp = Path(path).with_suffix(".tmp")
    torch.save({"params": {n: p.detach() for n, p in named},
                "opt": opt.state_dict(),
                "rng": rng.getstate(), "losses": losses,
                "kls": kls or [], "step": step}, tmp)
    os.replace(tmp, path)


def finetune(model, tokenizer, texts: List[str], steps: int = 50,
             lr: float = 1e-4, max_length: int = 128, seed: int = 42,
             log_fn=None, trainable: Optional[List[str]] = None,
             ckpt_path=None, ckpt_every: int = 250,
             teacher: Optional[torch.nn.Module] = None,
             distill_lambda: float = 0.0,
             kd_on_policy: float = 0.0,
             on_policy_len: int = 256,
             on_policy_kl: str = "sum") -> Dict[str, float]:
    """Take `steps` AdamW steps on random corpus windows; returns a small report.
    `log_fn(step, loss)`, if given, receives each training step's loss.
    `trainable`, if given, restricts training to params whose name contains one
    of the substrings (e.g. ["norm", "bias"] for a BitFit-style recovery).
    `teacher`, if given, is the frozen pre-collapse model: recovery then
    minimizes CE + `distill_lambda` * KL(teacher || student) (Minitron-style
    -- it keeps the student near the base distribution instead of
    letting a short high-LR run destroy its knowledge; the nightly run's
    control arm lost 8x held-out ppl to pure recovery training).
    `kd_on_policy` (0..1) is the fraction of steps that distill on the
    student's OWN generated continuations instead of corpus windows
    (LLM-QAT): teacher-forced-only recovery never visits the free-running
    states where compressed models degenerate into repetition loops, so
    those states get no corrective gradient. On-policy steps carry KL only --
    CE on the student's own text would reinforce whatever it just emitted.
    `ckpt_path`, if given, is snapshotted every `ckpt_every` steps (trained
    weights, AdamW state, data order, step) so a killed job restarts
    mid-training; the caller deletes the file once the run's report.json is
    written."""
    device = next(model.parameters()).device
    rng = random.Random(seed)

    # Train in float32: fp16/bf16 AdamW states overflow (fp16) or drop small
    # updates (bf16), which NaNs or stalls recovery. Frozen params get no
    # grad/state, so big models stay affordable with a narrow trainable set.
    src_dtype = next(model.parameters()).dtype
    if src_dtype != torch.float32:
        model.float()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if trainable is not None:
        keep = set(trainable)
        named = [(n, p) for n, p in named if any(k in n for k in keep)]
        for _, p in named:
            p.requires_grad_(True)
        frozen = {id(p) for _, p in named}
        for _, p in model.named_parameters():
            if id(p) not in frozen:
                p.requires_grad_(False)
        if not named:
            raise ValueError(f"no parameters match trainable={trainable}")

    distilling = teacher is not None and distill_lambda > 0
    if distilling:
        teacher.eval()  # stays in its own (often half) dtype: a frozen fp16
        for p in teacher.parameters():  # teacher is one forward, not one model
            p.requires_grad_(False)
    opt = torch.optim.AdamW((p for _, p in named), lr=lr)
    model.train()
    losses, kls, kls_op = [], [], []
    start = 0
    if ckpt_path and Path(ckpt_path).exists():
        # map_location="cpu": restoring onto the GPU doubles peak memory (the
        # live model is already there) and OOMs 14B; load_state_dict copies in
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # strict=False: "params" holds only the trained params (frozen ones are
        # rebuilt by the deterministic pipeline); "model" is the old full-dict
        # format, kept loadable for checkpoints written before the change
        model.load_state_dict(state.get("params") or state["model"], strict=False)
        opt.load_state_dict(state["opt"])
        rng.setstate(state["rng"])
        losses = state["losses"]
        kls = state.get("kls") or []  # pre-kls checkpoints resume with []
        start = state["step"]
        print(f"[finetune] resuming from checkpoint at step {start}/{steps}")
    for step in range(start, steps):
        if distilling and kd_on_policy > 0 and rng.random() < kd_on_policy:
            # on-policy step: the student free-runs from a corpus prefix, the
            # teacher scores the states the student actually visits
            pre = tokenizer.encode(rng.choice(texts))[:max(2, on_policy_len // 4)]
            if len(pre) < 2:
                continue
            inp0 = torch.tensor([pre], dtype=torch.long, device=device)
            model.eval()  # generate dropout-free; restore train() below
            with torch.no_grad():
                inp = model.generate(inp0,
                                     max_new_tokens=max(1, on_policy_len - len(pre)),
                                     do_sample=rng.random() < 0.5)
            model.train()
            out = model(input_ids=inp)
            with torch.no_grad():
                t_logits = teacher(input_ids=inp).logits
            kl = F.kl_div(F.log_softmax(out.logits.float(), -1),
                          F.softmax(t_logits.float(), -1), reduction="batchmean")
            if on_policy_kl == "mean":
                # per-token scale: batchmean SUMS over positions, so a 256-token
                # window's KL dwarfs the CE mean and the corrective gradient
                # explodes (kdo0.5 sum-KL made the loops worse); mean keeps it
                # at the teacher-forced KL's per-token scale
                kl = kl / inp.shape[1]
            loss = distill_lambda * kl
            kls_op.append(kl.item())
        else:
            text = rng.choice(texts)
            ids = tokenizer.encode(text)[:max_length]
            if len(ids) < 2:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=inp, labels=inp)
            loss = out.loss
            if distilling:
                with torch.no_grad():
                    t_logits = teacher(input_ids=inp).logits
                kl = F.kl_div(F.log_softmax(out.logits.float(), -1),
                              F.softmax(t_logits.float(), -1), reduction="batchmean")
                loss = loss + distill_lambda * kl
        if distilling:
            kls.append(kl.item())
        opt.zero_grad()
        loss.backward()
        # grad clip: 1e-4-era runs destroyed pretrained models in 500 steps
        torch.nn.utils.clip_grad_norm_((p for _, p in named), 1.0)
        opt.step()
        losses.append(loss.item())
        if log_fn is not None:
            log_fn(len(losses), loss.item())
        if ckpt_path and (step + 1) % ckpt_every == 0:
            _save_ckpt(ckpt_path, named, opt, rng, losses, step + 1, kls)
    if ckpt_path:
        # final snapshot: a restart during the post-training evaluation skips
        # straight to step `steps` instead of retraining
        _save_ckpt(ckpt_path, named, opt, rng, losses, steps, kls)
    model.eval()
    if src_dtype != torch.float32:
        del opt  # AdamW states can be GBs; don't hold them during the cast
        model.to(src_dtype)
    # `steps` counts real optimizer updates: too-short windows are skipped
    return {"steps": len(losses), "requested_steps": steps, "lr": lr,
            "resumed_from": start if start else None,
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "mean_kl": sum(kls) / len(kls) if kls else None,
            "mean_kl_on_policy": (sum(kls_op) / len(kls_op)
                                  if kls_op else None),
            "kd_on_policy": kd_on_policy if distilling else 0.0,
            "on_policy_len": on_policy_len,
            "on_policy_kl": on_policy_kl,
            "distill_lambda": distill_lambda if distilling else 0.0,
            "losses": losses,
            "trained_params": sum(p.numel() for _, p in named)}


def _fp32_tree(x):
    """Recursively cast floating-point tensors (captured layer call args)."""
    if torch.is_tensor(x):
        return x.to(torch.float32) if x.is_floating_point() else x
    if isinstance(x, tuple):
        return tuple(_fp32_tree(v) for v in x)
    if isinstance(x, list):
        return [_fp32_tree(v) for v in x]
    if isinstance(x, dict):
        return {k: _fp32_tree(v) for k, v in x.items()}
    return x


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def fit_collapsed(model, teacher, tokenizer, texts: List[str], spans,
                  steps: int = 300,
                  lr: float = 1e-3, max_length: int = 128, seed: int = 42,
                  log_fn=None, stack_name=None,
                  loss_mode: str = "rel") -> Dict[str, float]:
    """Fit every collapsed layer to the contiguous span it replaces.

    The LLM analogue of the CNN study's function-preserving surrogate init
    (../Tranfer `pyPrune/collapse/replace.py::_init_surrogate_lsq`): find
    `collapsed(x) ~= y` for the span's real inputs x and outputs y, captured
    from the frozen pre-collapse teacher. A decoder layer is not a single
    linear map, so the regression is solved by optimization -- a few hundred
    AdamW steps on relative hidden-state MSE -- and only the collapsed layers'
    own weights move. `initial_loss`/`final_loss` measure that match on one
    fixed window before/after training.
    """
    device = next(model.parameters()).device
    src_dtype = next(model.parameters()).dtype
    rng = random.Random(seed)
    _, t_stack = find_decoder_stack(teacher, stack_name)
    _, s_stack = find_decoder_stack(model, stack_name)
    # map every original span onto the one layer that replaced it
    targets, off = [], 0
    for s, e in sorted(spans):
        targets.append({"start": t_stack[s], "end": t_stack[e],
                        "mod": s_stack[s - off]})
        off += e - s  # a width-w span removed w-1 layers before this one
    modules = [t["mod"] for t in targets]
    for m in modules:  # fp16/bf16 AdamW states overflow or stall (see above)
        m.to(torch.float32)
    params = [p for m in modules for p in m.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr)
    teacher.eval()
    for m in modules:  # deterministic fit: dropout off, grads still flow
        m.eval()

    cached = {}

    def start_hook(i):
        def hook(module, args, kwargs, output):
            cached[i] = [_fp32_tree(args), _fp32_tree(kwargs)]
        return hook

    def end_hook(i):
        def hook(module, args, kwargs, output):
            cached[i].append(_fp32_tree(_hidden(output).detach()))
        return hook

    handles = []
    for i, t in enumerate(targets):
        # start hook first: on a width-1 span both hooks share one module and
        # must fire input-then-output
        handles.append(t["start"].register_forward_hook(start_hook(i), with_kwargs=True))
        handles.append(t["end"].register_forward_hook(end_hook(i), with_kwargs=True))

    def span_loss():
        loss = 0.0
        for i, t in enumerate(targets):
            args, kwargs, y = cached[i]
            h = _hidden(t["mod"](*args, **kwargs))
            if loss_mode == "chan":
                # per-channel relative MSE: rare low-energy directions count
                # as much as dominant ones, so the fit cannot smooth away
                # features that corpus-average MSE ignores (the ppl-vs-MMLU
                # split signature)
                dims = tuple(range(y.dim() - 1))
                w = y.pow(2).mean(dim=dims, keepdim=True).clamp_min(1e-8)
                loss = loss + ((h - y).pow(2) / w).mean()
            else:  # "rel": historical per-tensor relative MSE
                loss = loss + F.mse_loss(h, y) / y.pow(2).mean().clamp_min(1e-8)
        return loss

    def window(text):
        ids = tokenizer.encode(text)[:max_length]
        return (torch.tensor([ids], dtype=torch.long, device=device)
                if len(ids) >= 2 else None)

    try:
        batches = [w for w in (window(t) for t in texts) if w is not None]
        if not batches:
            raise ValueError("no calibration windows were evaluable")
        probe = batches[0]

        def evaluate():
            with torch.no_grad():
                teacher(input_ids=probe)
                return span_loss().item()

        initial_loss = evaluate()
        losses = []
        for step in range(steps):
            inp = rng.choice(batches)
            with torch.no_grad():
                teacher(input_ids=inp)
            loss = span_loss()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(loss.item())
            if log_fn is not None:
                log_fn(step + 1, loss.item())
        final_loss = evaluate()
    finally:
        for h in handles:
            h.remove()
        for p in model.parameters():
            p.requires_grad_(True)
        for m in modules:  # back to the model's dtype for the shared forwards
            m.to(src_dtype)
        model.eval()
    return {"steps": len(losses), "lr": lr,
            "initial_loss": initial_loss, "final_loss": final_loss,
            "losses": losses,
            "trained_params": sum(p.numel() for p in params)}
