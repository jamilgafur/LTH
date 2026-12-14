# check_shrink.py -- preflight for a new registry model: it must load and its
# first decoder block's FFN sandwich must actually shrink under _shrink_ffn
# (a fused gate_up_proj would silently skip and change the operator).
# Usage: python check_shrink.py <model-name> [ratio]
import sys

from model_io import load_model
from pyPrune.collapseMethods import find_decoder_stack
from replacements import _shrink_ffn


def ffn_widths(block):
    ffn = ("mlp", "ffn", "expert", "feed_forward", "fc")
    return {n: (m.in_features, m.out_features)
            for n, m in block.named_modules()
            if type(m).__name__ == "Linear" and any(t in n.lower() for t in ffn)}


def main() -> int:
    name = sys.argv[1]
    ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    model, _, _ = load_model(name, device="cuda")
    _, stack = find_decoder_stack(model, None)
    block = stack[0]
    before = ffn_widths(block)
    _shrink_ffn(block, ratio, "mag")
    after = ffn_widths(block)
    if not before:
        print(f"FAIL {name}: no FFN-named Linears found")
        return 1
    before_max = max(max(v) for v in before.values())
    after_max = max(max(v) for v in after.values())
    if after_max >= before_max:
        print(f"FAIL {name}: widths unchanged {sorted(set(before.values()))}"
              f" -> {sorted(set(after.values()))}")
        return 1
    print(f"OK {name}: stack depth {len(stack)}, sandwich widths "
          f"{sorted(set(before.values()))} -> {sorted(set(after.values()))}, "
          f"inner {before_max} -> {after_max} at ratio {ratio}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
