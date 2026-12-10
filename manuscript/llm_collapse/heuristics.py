# heuristics.py -- the four collapse heuristics of the CNN study
# (../Tranfer/transfer.py), adapted to decoder layers, plus the
# activation-variance grouping that *identifies* the collapse spans.
#
# CNN study (there): per-layer activation mean/variance over a baseline pass,
#   Relative Variance = median block variance / global median layer variance
#   Block Redundancy  = cosine(block input, block output)  (feature similarity)
#   Prediction Shift  = KL after a virtual bypass (block output <- block input)
#   Collapse Score    = sim / (rel_var * (1 + kl))   (higher = safer)
# Contiguous blocks whose feature representations are similar are collapsed --
# ALL of them before one retraining phase. Here the "features" are decoder
# hidden states (B, T, D), a "layer" is a decoder block, and the same four
# metrics decide which contiguous spans carry similar representations and can
# be merged into one.
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from pyPrune.collapseMethods import find_decoder_stack


# ------------------------------------------------------------- baseline pass
@torch.no_grad()
def layer_activation_stats(model, tokenizer, texts: Sequence[str],
                           max_length: int = 128,
                           stack_name=None) -> Dict[str, List[float]]:
    """Per-decoder-layer mean activation and variance of the output hidden
    states over the calibration texts (analogue of run_baseline_pass: per-channel
    variance over the token dims, averaged over texts)."""
    device = next(model.parameters()).device
    _, stack = find_decoder_stack(model, stack_name)
    vars_, means_, counts = [0.0] * len(stack), [0.0] * len(stack), [0] * len(stack)

    def make_hook(i):
        def hook(module, inp, out):
            y = out[0] if isinstance(out, tuple) else out
            # float64 accumulator: outlier channels (~1e19) overflow fp32's
            # second moment and poisoned a whole profile with `inf`
            vars_[i] += y.to(torch.float64).var(dim=(0, 1)).mean().item()
            means_[i] += y.to(torch.float64).mean().item()
            counts[i] += 1
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(stack)]
    try:
        for text in texts:
            ids = tokenizer.encode(text)[:max_length]
            if len(ids) < 2:
                continue
            model(input_ids=torch.tensor([ids], dtype=torch.long, device=device))
    finally:
        for h in handles:
            h.remove()
    if not any(counts):
        raise ValueError("no calibration texts were evaluable")
    return {"var": [v / c for v, c in zip(vars_, counts)],
            "mean": [m / c for m, c in zip(means_, counts)]}


def group_by_sliding_window(var: Sequence[float], window: int = 5,
                            w_max: int = 3, tol: float = 0.0
                            ) -> List[Tuple[int, int]]:
    """Dynamic span identification, ported 1:1 from the CNN study
    (manuscript/Tranfer `get_dynamic_experiment_config`: "sliding window (5)
    and chunking (3)"). A layer joins the current run while its activation
    variance sits BELOW the mean of the next `window` layers (the sliding
    local baseline -- dynamic, so no depth regime dominates another); `tol`
    lets a layer exceed that local mean by a relative margin, so tol=0 is
    the exact Transfer rule. Every run is then chunked into dose-bounded
    spans of at most `w_max` layers; single layers are not collapsible."""
    n = len(var)
    global_mean = (sum(var) / n) if n else 1e-12
    runs, current = [], []
    for i in range(n):
        ahead = var[i + 1:i + 1 + window]
        mean = sum(ahead) / len(ahead) if len(ahead) else global_mean
        safe = mean if mean > 0 else 1e-12
        h = max(min((var[i] - safe) / safe, 1.0), -1.0)
        if h < tol:
            current.append(i)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    spans = []
    for run in runs:
        for k in range(0, len(run), w_max):  # chunking: dose control
            chunk = run[k:k + w_max]
            if len(chunk) >= 2:
                spans.append((chunk[0], chunk[-1]))
    return spans


# ------------------------------------------------------- per-span heuristics
def _span_io(model, tokenizer, texts, span, max_length, bypass: bool = False,
             stack_name=None):
    """Shared plumbing: run the texts through the model and collect the span's
    input/output hidden states. With bypass=True the span is skipped (virtual
    bypass: span output <- span input) and the logits are returned too."""
    device = next(model.parameters()).device
    _, stack = find_decoder_stack(model, stack_name)
    start, end = span
    cache, io_pairs, base_logits, bypass_logits = {}, [], [], []
    state = {"bypass": False}

    def start_hook(module, inp, out):
        cache["x"] = inp[0].detach()

    def end_hook(module, inp, out):
        y = out[0] if isinstance(out, tuple) else out
        if not state["bypass"]:
            # activation cache only matters for the scoring pass; the bypass
            # pass just swaps the span output for its input (and keeps logits)
            io_pairs.append((cache["x"], y.detach()))
            return None
        x = cache["x"]
        return (x,) + out[1:] if isinstance(out, tuple) else x

    h1 = stack[start].register_forward_hook(start_hook)
    h2 = stack[end].register_forward_hook(end_hook)
    try:
        for text in texts:
            ids = tokenizer.encode(text)[:max_length]
            if len(ids) < 2:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            if bypass:
                base_logits.append(model(input_ids=inp).logits.detach())
                state["bypass"] = True
                bypass_logits.append(model(input_ids=inp).logits.detach())
                state["bypass"] = False
            else:
                model(input_ids=inp)
    finally:
        h1.remove()
        h2.remove()
    return io_pairs, base_logits, bypass_logits


@torch.no_grad()
def span_redundancy(model, tokenizer, texts, span, max_length: int = 128,
                    stack_name=None) -> float:
    """Block Redundancy: cosine(span input, span output) per token, averaged.
    Near 1.0 = the span barely transforms the representation (safe to merge)."""
    io_pairs, _, _ = _span_io(model, tokenizer, texts, span, max_length,
                              stack_name=stack_name)
    sims = [F.cosine_similarity(x.flatten(0, 1), y.flatten(0, 1), dim=1).mean().item()
            for x, y in io_pairs if x.shape == y.shape]
    return sum(sims) / len(sims) if sims else 0.0


@torch.no_grad()
def virtual_bypass_kl(model, tokenizer, texts, span, max_length: int = 128,
                     stack_name=None) -> float:
    """Prediction Shift: skip the span (output <- input) and measure the mean
    per-token KL(base || bypassed) of the next-token distributions."""
    _, base, bypassed = _span_io(model, tokenizer, texts, span, max_length, bypass=True,
                                stack_name=stack_name)
    kls = []
    for b, q in zip(base, bypassed):
        b, q = b.reshape(-1, b.shape[-1]), q.reshape(-1, q.shape[-1])
        kls.append(F.kl_div(F.log_softmax(q, dim=-1), F.softmax(b, dim=-1),
                            reduction="batchmean").item())
    return sum(kls) / len(kls) if kls else 50.0


def collapse_score(redundancy: float, rel_var: float, kl: float) -> float:
    """Composite Collapse Score (higher = safer to collapse), same formula as
    the CNN study."""
    return redundancy / (max(rel_var, 1e-8) * (1.0 + kl))


def span_mergeable(model, span, stack_name=None) -> bool:
    """True when the span's layers can be mean-merged: the first layer owns
    every parameter of the later ones with matching shapes. Spans crossing a
    structural boundary -- e.g. MiMo/DeepSeek's dense first layers into MoE
    layers -- are not mergeable and must be skipped, not forced."""
    _, stack = find_decoder_stack(model, stack_name)
    states = [stack[i].state_dict() for i in range(span[0], span[1] + 1)]
    keys0 = set(states[0])
    for s in states[1:]:
        if set(s) - keys0:
            return False
        if any(tuple(s[k].shape) != tuple(v.shape)
               for k, v in states[0].items() if k in s):
            return False
    return True


def score_spans(model, tokenizer, texts: Sequence[str], spans: Sequence[Tuple[int, int]],
                max_length: int = 128, stack_name=None,
                var: Sequence[float] = None) -> List[dict]:
    """Per-span Relative Variance / Block Redundancy / Prediction Shift /
    Collapse Score for ANY candidate spans (the identification source does
    not matter -- every arm is scored by the same heuristics). `var` reuses
    an existing per-layer variance profile instead of a new calibration pass."""
    if var is None:
        var = layer_activation_stats(model, tokenizer, texts, max_length,
                                     stack_name)["var"]
    global_median_var = sorted(var)[len(var) // 2]
    out = []
    for start, end in spans:
        block_var = sorted(var[start:end + 1])[(end - start) // 2]
        rel_var = block_var / global_median_var if global_median_var > 0 else 1.0
        redundancy = span_redundancy(model, tokenizer, texts, (start, end), max_length,
                                     stack_name=stack_name)
        kl = virtual_bypass_kl(model, tokenizer, texts, (start, end), max_length,
                               stack_name=stack_name)
        out.append({"span": [start, end], "rel_var": rel_var,
                    "redundancy": redundancy, "kl": kl,
                    "score": collapse_score(redundancy, rel_var, kl),
                    "mergeable": span_mergeable(model, (start, end), stack_name)})
    return out


def gate_spans(spans: List[dict], n_layers: int, kl_max: float = 1.0,
               score_min: float = 0.0, budget_frac: float = 0.25,
               w_max: int = 3, stem_frac: float = 0.1, tail_frac: float = 0.15
               ) -> Tuple[List[dict], List[dict]]:
    """Acceptance gate (paper sec. 4.3) plus the global dose budget.

    A candidate survives only if its width <= w_max, its virtual-bypass
    prediction shift kl <= kl_max (the safety core: similarity is necessary
    but not sufficient), and its score >= score_min. Survivors are then taken
    greedily by Transfer's depth-gated score (sigmoid depth gates demote
    stem-adjacent and tail-adjacent spans instead of banning them) until the
    dose budget -- at most max(w_max, budget_frac * n_layers) collapsed
    layers -- is spent. The tail gate is LLM-specific: the damage probe
    (score_damage.py) shows collapse damage grows with depth (a span at the
    top of the stack costs several times one near the bottom), so the top
    `tail_frac` of the stack is demoted exactly like the stem.
    Returns (accepted in depth order, rejection log for the report)."""
    import math
    stem = max(1, round(stem_frac * n_layers))
    tail = max(1, round(tail_frac * n_layers)) if tail_frac else 0
    budget = max(w_max, int(budget_frac * n_layers))

    def gated_score(s):
        rel_depth = (s["span"][0] + 1) / n_layers
        depth_gate = 1.0 / (1.0 + math.exp(-20.0 * (rel_depth - stem / n_layers)))
        rel_end = (s["span"][1] + 1) / n_layers
        tail_gate = (1.0 / (1.0 + math.exp(20.0 * (rel_end - (n_layers - tail) / n_layers)))
                     if tail else 1.0)
        return s["score"] * depth_gate * tail_gate

    accepted, rejected, used = [], [], 0
    for s in sorted(spans, key=gated_score, reverse=True):
        w = s["span"][1] - s["span"][0] + 1
        if w > w_max:
            reason = "width"
        elif s["kl"] > kl_max:
            reason = "kl"
        elif s["score"] < score_min:
            reason = "score"
        elif used + w > budget:
            reason = "budget"
        else:
            accepted.append(s)
            used += w
            continue
        rejected.append({"span": list(s["span"]), "reason": reason})
    accepted.sort(key=lambda s: s["span"])
    return accepted, rejected


def analyze_spans(model, tokenizer, texts: Sequence[str], tol: float = 0.25,
                  max_length: int = 128, stack_name=None,
                  window: int = 5, w_max: int = 3) -> dict:
    """Full identification pass: activation stats -> sliding-window runs
    (Transfer dynamic rule) -> per-span Relative Variance / Block Redundancy /
    Prediction Shift / Collapse Score. Collapsing every identified span is
    the caller's job."""
    stats = layer_activation_stats(model, tokenizer, texts, max_length, stack_name)
    var = stats["var"]
    global_median_var = sorted(var)[len(var) // 2]
    spans = score_spans(model, tokenizer, texts,
                        group_by_sliding_window(var, window=window, w_max=w_max,
                                                tol=tol),
                        max_length, stack_name, var=var)
    return {"global_median_var": global_median_var, "tol": tol,
            "window": window, "w_max": w_max,
            "layers": stats, "spans": spans}
