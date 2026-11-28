# api.py -- public collapse API: collapse one span (collapse_block), remove one
# span (remove_layers), or collapse every span of a compression_set in a single
# pass before retraining (collapse_only).
import inspect
import logging
import types
from copy import deepcopy
from typing import (Any, Callable, Dict, List, Optional, Sequence, Tuple,
                    Union)

import torch
import torch.nn as nn

from .merge import MERGE_MODES, _merge_blocks
from .stack import (_renumber_layer_idx, _resolve_index, _sync_config,
                    find_decoder_stack)

logger = logging.getLogger(__name__)


def count_params(model: nn.Module) -> int:
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _returns_tuple(block: nn.Module):
    """Return-convention of the replaced layer's forward: True (OPT/GPT-NeoX
    stacks read `outputs[0]`), False (Llama-style bare tensor), or None when
    unannotated -- then _adapted_forward probes the real layer once."""
    ann = inspect.signature(block.forward).return_annotation
    if ann is inspect.Signature.empty:
        return None
    return "tuple" in str(ann).lower()


def _adapted_forward(self, x, *args, **kwargs):
    as_tuple = self._pyprune_as_tuple
    if as_tuple is None:  # unannotated layer (e.g. GPT-NeoX): ask the real one
        probe, self._pyprune_probe_block = self._pyprune_probe_block[0], None
        # unregistered block: follow whatever dtype cast the model got
        probe.to(device=x.device, dtype=x.dtype if x.is_floating_point() else None)
        kwargs = {k: v for k, v in kwargs.items()
                  if "past" not in k and "cache" not in k}  # don't touch caches
        with torch.no_grad(), torch.random.fork_rng():
            as_tuple = isinstance(probe(x, *args, **kwargs), tuple)
        self._pyprune_as_tuple = as_tuple
    out = self._pyprune_user_forward(x, *args, **kwargs)
    if as_tuple and torch.is_tensor(out):
        return (out, None)  # (hidden, attn): slot 1 only read as attn weights
    return out


def _wrap_replacement(mod: nn.Module, blocks: List[nn.Module]) -> nn.Module:
    """Adapt the user module's output to the replaced layers' return convention
    (bare tensor vs (hidden, None) tuple) without changing the module's type.
    The probe keeps the span's first real layer alive only until the first
    forward; it lives in a list so it is not registered as a submodule."""
    mod._pyprune_user_forward = mod.forward
    mod._pyprune_as_tuple = _returns_tuple(blocks[0])
    mod._pyprune_probe_block = [blocks[0]] if mod._pyprune_as_tuple is None else None
    mod.forward = types.MethodType(_adapted_forward, mod)
    return mod


def _make_replacement(model: nn.Module, blocks: List[nn.Module], replacement) -> nn.Module:
    """Build the user's replacement layer for a collapsed span.

    `replacement` is an nn.Module template (deepcopied per span) or a callable
    build(in_shape, out_shape) -> nn.Module -- e.g. a model class -- that keeps
    the span's hidden-state interface. Its forward must also accept the call
    signature of the layers it replaces (hidden states first; take *args,
    **kwargs to ignore masks/caches the surrounding model passes along).
    """
    if isinstance(replacement, nn.Module):
        replacement = deepcopy(replacement)
        ref = next(blocks[0].parameters(), None)
        if ref is not None:
            replacement = replacement.to(
                device=ref.device, dtype=ref.dtype if ref.is_floating_point() else None)
        return _wrap_replacement(replacement, blocks)
    hidden = getattr(getattr(model, "config", None), "hidden_size", None)
    if hidden is None:  # e.g. hand-rolled test models: infer from a layernorm
        hidden = next(p.shape[0] for p in blocks[0].parameters() if p.dim() == 1)
    mod = replacement((hidden,), (hidden,))
    if not isinstance(mod, nn.Module):
        raise TypeError(f"replacement builder returned {type(mod).__name__}, expected nn.Module")
    ref = next(blocks[0].parameters(), None)  # user classes default to CPU/float32
    if ref is not None:
        mod = mod.to(device=ref.device, dtype=ref.dtype if ref.is_floating_point() else None)
    return _wrap_replacement(mod, blocks)


def collapse_block(
    model: nn.Module,
    start: int,
    end: int,
    merge: str = "mean",
    replacement: Optional[Union[nn.Module, Callable]] = None,
    debug: bool = False,
    stack_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Collapse the inclusive layer span [start, end] of the decoder stack into
    a single collapsed layer. Returns a report dict (like the CNN collapse).

    By default the span is weight-merged per `merge`; pass `replacement` to
    install a user-supplied layer instead (see _make_replacement).
    """
    if replacement is None and merge not in MERGE_MODES:
        raise ValueError(f"merge must be one of {MERGE_MODES}, got {merge!r}")
    how = merge if replacement is None else \
        f"replacement:{getattr(replacement, '__name__', type(replacement).__name__)}"
    stack_name, stack = find_decoder_stack(model, stack_name)
    n = len(stack)
    start, end = _resolve_index(stack, start, n), _resolve_index(stack, end, n)
    if start > end:
        start, end = end, start

    pre_params = count_params(model)
    logger.info("collapsing %s.[%d..%d] (%d layers -> 1, merge=%s) params=%d",
                stack_name, start, end, end - start + 1, how, pre_params)
    blocks = list(stack)[start:end + 1]

    collapsed = (_make_replacement(model, blocks, replacement)
                 if replacement is not None else _merge_blocks(blocks, merge))
    stack[start] = collapsed
    for i in reversed(range(start + 1, end + 1)):
        del stack[i]
    _renumber_layer_idx(stack)
    _sync_config(model, len(stack))

    post_params = count_params(model)
    report = {
        "stack": stack_name,
        "layers_before": n,
        "layers_after": len(stack),
        "collapsed": list(range(start, end + 1)),
        "merge": how,
        "params_before": pre_params,
        "params_after": post_params,
    }
    if debug:
        logger.info("collapse report: %s", report)
    return report


def remove_layers(
    model: nn.Module,
    start: int,
    count: int,
    stack_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Remove the contiguous layer span [start, start+count) outright (no
    replacement). Used by the removal ablations in manuscript/llm_ablation."""
    stack_name, stack = find_decoder_stack(model, stack_name)
    n = len(stack)
    start = _resolve_index(stack, start, n)
    if count < 1 or start + count > n:
        raise ValueError(f"span [{start}, {start + count}) outside 0..{n}")
    if n - count < 1:
        raise ValueError(f"would remove all {n} layers")
    drop = list(range(start, start + count))
    for i in reversed(drop):
        del stack[i]
    _renumber_layer_idx(stack)
    _sync_config(model, len(stack))
    return {"layers_before": n, "layers_after": len(stack),
            "removed_layers": drop, "stack": stack_name}


# -----------------------------------------------------------------------------
# Top-level multi-span collapse function (flexible API, like collapse_only)
# -----------------------------------------------------------------------------

def _normalize_compression_set(compression_set) -> List[Tuple[Union[int, str], Union[int, str]]]:
    if isinstance(compression_set, dict):
        items = list(compression_set.values())
    else:
        items = list(compression_set)
    spans = []
    for i, pair in enumerate(items):
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
            raise ValueError(f"compression_set entry #{i} must be a (start, end) pair, got {pair!r}")
        spans.append((pair[0], pair[1]))
    return spans


def collapse_only(
    model: Optional[nn.Module] = None,
    compression_set: Optional[Sequence] = None,
    model_weights_1: Optional[str] = None,
    model_class: Optional[type] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
    merge: str = "mean",
    replacement: Optional[Union[nn.Module, Callable]] = None,
    stack_name: Optional[str] = None,
    inplace: bool = False,
    device: str = "cpu",
    safe_param_reduction: bool = True,
    debug: bool = True,
    dry_run: bool = False,
) -> nn.Module:
    """
    Top-level API to collapse multiple contiguous layer spans with the simple
    replacement policy. Contract mirrors manuscript/Tranfer/collapse.py::
    collapse_only: compression_set is a dict or sequence of (start, end) pairs
    (inclusive; ints or names like 'model.layers.3'), the parameter counts are
    reported around the operation, and the model is deep-copied unless
    inplace=True (set it for large models, where the copy alone doubles peak
    memory).
    """
    if model is None:
        if not (model_weights_1 and model_class):
            raise ValueError("provide either `model` or (`model_weights_1` + `model_class`)")
        model = model_class(**(model_kwargs or {}))
        chk = torch.load(model_weights_1, map_location=device)
        state = chk.get("model", chk) if isinstance(chk, dict) else chk
        model.load_state_dict(state)

    model = model.to(device) if inplace else deepcopy(model).to(device)
    model.eval()

    if not compression_set:
        logger.warning("compression_set is None or empty; skipping collapse")
        return model

    spans = _normalize_compression_set(compression_set)
    stack_name, stack = find_decoder_stack(model, stack_name)
    n = len(stack)
    resolved = sorted(
        (_resolve_index(stack, s, n), _resolve_index(stack, e, n)) for s, e in spans)
    resolved = [(min(s, e), max(s, e)) for s, e in resolved]
    for (a1, b1), (a2, b2) in zip(resolved, resolved[1:]):
        if b1 >= a2:
            raise ValueError(f"overlapping collapse spans ({a1},{b1}) and ({a2},{b2})")

    pre_total = count_params(model)
    reports = []
    if dry_run:
        logger.info("dry_run: would collapse %s in %s (%d -> %d layers)",
                    resolved, stack_name, n, n - sum(b - a for a, b in resolved))
        model._collapsed_blocks = resolved
        return model

    # collapse from the end so earlier indices stay valid
    for start, end in reversed(resolved):
        reports.append(collapse_block(model, start, end, merge=merge,
                                      replacement=replacement,
                                      debug=debug, stack_name=stack_name))

    post_total = count_params(model)
    logger.info("collapse summary: params %d -> %d (%+d), layers %d -> %d",
                pre_total, post_total, post_total - pre_total, n,
                len(find_decoder_stack(model, stack_name)[1]))
    if safe_param_reduction and post_total > pre_total:
        logger.warning("parameter count increased after collapsing - investigate merge policy")
    model._collapsed_blocks = resolved
    model._collapse_reports = reports
    return model
