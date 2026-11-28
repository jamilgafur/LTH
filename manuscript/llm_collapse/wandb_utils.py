# wandb_utils.py -- tiny Weights & Biases wrapper. Silent no-op when wandb is
# not installed or logging is disabled, so the study never hard-fails on it.
from typing import Any, Callable, Dict, Optional


def init_run(project: str, name: str, config: Dict[str, Any],
             enabled: bool = True) -> Optional[Any]:
    if not enabled:
        return None
    try:
        import wandb
    except ImportError:
        print("[wandb] not installed -- logging disabled (pip install wandb)")
        return None
    try:
        return wandb.init(project=project, name=name, config=config)
    except Exception as e:  # no key / not logged in / network down -> run anyway
        print(f"[wandb] init failed ({e}) -- continuing without logging")
        return None


def log_scalars(run, data: Dict[str, Any], prefix: str = "") -> None:
    """Log every int/float/bool leaf of a nested dict, keys joined with '/'."""
    if run is None:
        return
    flat: Dict[str, Any] = {}

    def rec(d: Dict[str, Any], p: str) -> None:
        for k, v in d.items():
            if isinstance(v, dict):
                rec(v, f"{p}{k}/")
            elif isinstance(v, (int, float, bool)):
                flat[f"{p}{k}"] = v

    rec(data, prefix)
    if flat:
        run.log(flat)


def step_logger(run, key: str) -> Optional[Callable[[int, float], None]]:
    """Per-step scalar callback for training loops (wandb auto-steps)."""
    if run is None:
        return None
    return lambda step, value: run.log({key: value})


def finish(run) -> None:
    if run is not None:
        run.finish()
