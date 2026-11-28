# replacements.py -- example user-supplied replacement layers for the collapse
# study. Pass any class here via --replacement replacements.<Class>; it is
# built per collapsed span as Class(in_shape, out_shape) and must accept the
# replaced layers' call signature (extra args like masks are ignored).
import torch.nn as nn


class CheapLayer(nn.Module):
    """Minimal replacement decoder layer: LayerNorm + Linear residual."""

    def __init__(self, in_shape, out_shape):
        super().__init__()
        d = in_shape[0]
        self.ln = nn.LayerNorm(d)
        self.fc = nn.Linear(d, d)

    def forward(self, x, *args, **kwargs):
        return x + self.fc(self.ln(x))
