# replacements.py -- example user-supplied replacement layers for the collapse
# study. Pass any class here via --replacement replacements.<Class>; it is
# built per collapsed span as Class(in_shape, out_shape) and must accept the
# replaced layers' call signature (extra args like masks are ignored).
# build_surrogate() is the paper's operator: one shrunken decoder layer of the
# model's own class per collapsed span (Transfer's smaller-surrogate idea).
import copy
import sys
from pathlib import Path

import torch.nn as nn

# repo root on sys.path so `pyPrune` imports without installation
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pyPrune.collapseMethods import find_decoder_stack


def build_surrogate(model, ratio):
    """Builder closure for the collapse API's `builder(in_shape, out_shape)`
    contract: one shrunken copy of the stack's first decoder block per
    collapsed span. `finetune.fit_collapsed` then fits it to the span's I/O
    (the optimization analogue of Transfer's LSQ surrogate init)."""
    _, stack = find_decoder_stack(model, None)
    template = stack[0]  # captured once: later spans see a mutated stack

    def builder(in_shape, out_shape):
        return _shrink_ffn(copy.deepcopy(template), ratio)
    return builder


def _shrink_ffn(block, ratio):
    """Scale the block's feed-forward inner width: every expansion/projection
    Linear pair sharing one wide dimension (the FFN sandwich) is rebuilt at
    `ratio` of that width. Only FFN-named submodules take part -- attention
    q/o form the same sandwich shape at the head dim (e.g. qwen3-moe
    32->512->32) and must stay whole: a span's function mixes tokens, so the
    surrogate must too. A block with no FFN match is returned unshrunk.
    shortcut: norms sized at the inner width are not resized; break-free on
    every registry arch tested so far, revisit if an arch embeds one."""
    ffn = ("mlp", "ffn", "expert", "feed_forward", "fc")
    linears = [(n, m) for n, m in block.named_modules()
               if isinstance(m, nn.Linear)
               and any(t in n.lower() for t in ffn)]
    exp, proj = {}, {}
    for n, m in linears:
        if m.out_features > m.in_features:
            exp.setdefault(m.out_features, []).append((n, m))
        elif m.in_features > m.out_features:
            proj.setdefault(m.in_features, []).append((n, m))
    for k in set(exp) & set(proj):
        group = exp[k] + proj[k]
        floor = max(min(m.in_features, m.out_features) for _, m in group)
        k2 = max(floor, int(round(ratio * k)))
        if k2 == k:
            continue
        for name, m in group:
            parent, parts = block, name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1],
                    nn.Linear(k2 if m.in_features == k else m.in_features,
                              k2 if m.out_features == k else m.out_features,
                              bias=m.bias is not None))
    return block


class CheapLayer(nn.Module):
    """Minimal replacement decoder layer: LayerNorm + Linear residual."""

    def __init__(self, in_shape, out_shape):
        super().__init__()
        d = in_shape[0]
        self.ln = nn.LayerNorm(d)
        self.fc = nn.Linear(d, d)

    def forward(self, x, *args, **kwargs):
        return x + self.fc(self.ln(x))
