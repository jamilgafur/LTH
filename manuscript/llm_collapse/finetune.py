# finetune.py -- post-collapse fine-tuning, the LLM counterpart of the
# post-compression fine-tuning in the CNN study (../Tranfer). Short LM training
# on the calibration corpus recovers what the collapse lost.
import random
from typing import Dict, List, Optional

import torch


def finetune(model, tokenizer, texts: List[str], steps: int = 50,
             lr: float = 1e-4, max_length: int = 128, seed: int = 42,
             log_fn=None, trainable: Optional[List[str]] = None) -> Dict[str, float]:
    """Take `steps` AdamW steps on random corpus windows; returns a small report.
    `log_fn(step, loss)`, if given, receives each training step's loss.
    `trainable`, if given, restricts training to params whose name contains one
    of the substrings (e.g. ["norm", "bias"] for a BitFit-style recovery)."""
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

    opt = torch.optim.AdamW((p for _, p in named), lr=lr)
    model.train()
    losses = []
    for step in range(steps):
        text = rng.choice(texts)
        ids = tokenizer.encode(text)[:max_length]
        if len(ids) < 2:
            continue
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        loss = model(input_ids=inp, labels=inp).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if log_fn is not None:
            log_fn(len(losses), loss.item())
    model.eval()
    if src_dtype != torch.float32:
        model.to(src_dtype)
    return {"steps": steps, "lr": lr,
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "losses": losses,
            "trained_params": sum(p.numel() for _, p in named)}
