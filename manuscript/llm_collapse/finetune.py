# finetune.py -- post-collapse fine-tuning, the LLM counterpart of the
# post-compression fine-tuning in the CNN study (../Tranfer). Short LM training
# on the calibration corpus recovers what the collapse lost.
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F


def _save_ckpt(path, model, opt, rng, losses, step) -> None:
    # atomic swap: a kill during the write leaves the previous checkpoint intact
    tmp = Path(path).with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "rng": rng.getstate(), "losses": losses, "step": step}, tmp)
    os.replace(tmp, path)


def finetune(model, tokenizer, texts: List[str], steps: int = 50,
             lr: float = 1e-4, max_length: int = 128, seed: int = 42,
             log_fn=None, trainable: Optional[List[str]] = None,
             ckpt_path=None, ckpt_every: int = 250,
             teacher: Optional[torch.nn.Module] = None,
             distill_lambda: float = 0.0) -> Dict[str, float]:
    """Take `steps` AdamW steps on random corpus windows; returns a small report.
    `log_fn(step, loss)`, if given, receives each training step's loss.
    `trainable`, if given, restricts training to params whose name contains one
    of the substrings (e.g. ["norm", "bias"] for a BitFit-style recovery).
    `teacher`, if given, is the frozen pre-collapse model: recovery then
    minimizes CE + `distill_lambda` * KL(teacher || student) (Minitron-style
    distillation -- it keeps the student near the base distribution instead of
    letting a short high-LR run destroy its knowledge; the nightly run's
    control arm lost 8x held-out ppl to pure recovery training).
    `ckpt_path`, if given, is snapshotted every `ckpt_every` steps (weights,
    AdamW state, data order, step) so a killed job restarts mid-training; the
    caller deletes the file once the run's report.json is written."""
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
    losses, kls = [], []
    start = 0
    if ckpt_path and Path(ckpt_path).exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.setstate(state["rng"])
        losses = state["losses"]
        start = state["step"]
        print(f"[finetune] resuming from checkpoint at step {start}/{steps}")
    for step in range(start, steps):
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
            _save_ckpt(ckpt_path, model, opt, rng, losses, step + 1)
    if ckpt_path:
        # final snapshot: a restart during the post-training evaluation skips
        # straight to step `steps` instead of retraining
        _save_ckpt(ckpt_path, model, opt, rng, losses, steps)
    model.eval()
    if src_dtype != torch.float32:
        model.to(src_dtype)
    # `steps` counts real optimizer updates: too-short windows are skipped
    return {"steps": len(losses), "requested_steps": steps, "lr": lr,
            "resumed_from": start if start else None,
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "mean_kl": sum(kls) / len(kls) if kls else None,
            "distill_lambda": distill_lambda if distilling else 0.0,
            "losses": losses,
            "trained_params": sum(p.numel() for _, p in named)}
