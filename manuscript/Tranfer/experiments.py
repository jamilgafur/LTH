# experiments.py (updated)

# Standard libraries
import os
import glob
import json
import time
from datetime import datetime
from copy import deepcopy
from collections import OrderedDict
import tempfile
import logging
import sys
from pathlib import Path

# repo root on sys.path so `pyPrune` imports without installation
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logging.basicConfig(level=logging.INFO)  # collapse progress is logged, not printed

from pyPrune.collapseMethods.CNNCollapse import collapse_only, _wrap_pools_safe

# Third-party libraries
import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from fvcore.nn import FlopCountAnalysis


# Local modules
from pyPrune.models.Vgg16 import VGG16
from pyPrune.utils import *
from plots import *
from diagnostic import *
from utils import *
from filemanager import *
from pyPrune.collapseMethods.CNNCollapse import collapse_only
import os
import glob
import torch
import tqdm
import torch.nn as nn
import torch.optim as optim

from trainer import train_one_epoch

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

# -------------------------
# Safe JSON Write (Per-job unique, no lock, no SLURM ID)
# -------------------------
def safe_update_metrics_json(model_root, exp_name, new_data, base_dir="./runs/metrics"):
    """
    Writes metrics to a per-job JSON file with a unique timestamp.
    Fully preserves raw NumPy arrays by converting them to lists.
    """
    ensure_dir(base_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pid = os.getpid()
    json_path = os.path.join(
        base_dir, f"{model_root}_metrics_{timestamp}_{pid}.json"
    )

    try:
        safe_data = convert_ndarrays_to_lists(new_data)

        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=base_dir, prefix="tmp_metrics_", suffix=".json"
        )

        with os.fdopen(tmp_fd, "w") as f:
            json.dump({exp_name: safe_data}, f, indent=4)

        # Atomic replace (prevents corrupted files)
        os.replace(tmp_path, json_path)

        print(f"[✓] Saved metrics for '{exp_name}' → {json_path}")
        return json_path

    except Exception as e:
        print(f"[!] Failed to save metrics JSON: {e}")
        return None


def convert_ndarrays_to_lists(obj):
    """
    Recursively convert NumPy arrays to Python lists so JSON can serialize them.
    """
    if isinstance(obj, dict):
        return {k: convert_ndarrays_to_lists(v) for k, v in obj.items()}

    if isinstance(obj, list):
        return [convert_ndarrays_to_lists(v) for v in obj]

    if isinstance(obj, tuple):
        return [convert_ndarrays_to_lists(v) for v in obj]

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)

    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)

    return obj
# -------------------------
# Merge All Metrics (Hybrid mode)
# -------------------------
def merge_all_metrics(base_dir="./runs/metrics", merged_name="merged_metrics.json"):
    """
    Safely merges all metrics JSON files into one consolidated file.
    Uses temp files and avoids concurrent write collisions.
    """
    ensure_dir(base_dir)
    json_files = glob.glob(os.path.join(base_dir, "*_metrics_*.json"))
    merged_data = {}

    for jf in json_files:
        try:
            if os.path.getsize(jf) == 0:
                print(f"[!] Skipping empty file: {jf}")
                continue
            with open(jf, "r") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    merged_data.update(data)
        except Exception as e:
            print(f"[!] Skipping {jf}: {e}")

    # Write to a temp file first
    tmp_fd, tmp_path = tempfile.mkstemp(dir=base_dir, prefix="tmp_merge_", suffix=".json")
    with os.fdopen(tmp_fd, "w") as tmp_file:
        json.dump(merged_data, tmp_file, indent=4)

    merged_path = os.path.join(base_dir, merged_name)

    # Atomic replace
    os.replace(tmp_path, merged_path)

    print(f"[✓] Merged {len(json_files)} metrics files → {merged_path}")
    return merged_path


# -------------------------
# Helper: normalize collapse_range -> list of 2-tuples
# -------------------------
def _make_compression_set(collapse_range):
    """
    Normalize collapse_range into a flat list of (start_name, end_name) tuples.
    Acceptable inputs:
      - None
      - ("a","b")
      - ["a","b"]  (2-element list)
      - [("a","b"), ("c","d")]
    Returns None when collapse_range is falsy.
    """
    if not collapse_range:
        return None

    # Single pair (tuple or 2-element list of strings)
    if isinstance(collapse_range, (tuple, list)) and len(collapse_range) == 2 and all(isinstance(x, str) for x in collapse_range):
        return [(collapse_range[0], collapse_range[1])]

    # Already a list of pairs
    if isinstance(collapse_range, list):
        compression_set = []
        for idx, item in enumerate(collapse_range):
            if not (isinstance(item, (tuple, list)) and len(item) == 2):
                raise ValueError(f"collapse_range list element #{idx} must be a 2-tuple/list of strings, got: {item!r}")
            if not all(isinstance(x, str) for x in item):
                raise ValueError(f"collapse_range list element #{idx} must contain strings, got: {item!r}")
            compression_set.append((item[0], item[1]))
        return compression_set

    raise ValueError("collapse_range must be None, a 2-tuple, or a list of 2-tuples")


def run_experiment(
    model,
    model_kwargs=None,
    train_loader=None,
    test_loader=None,
    device="cuda",
    epochs=10,
    workflow="default",
    exp_name="experiment",
    collapse_range=None,
    data_shape=(1, 3, 32, 32),
    save_path="./runs",
    post_compress_epochs=False,
    quant=False,
):
    import os, glob, torch, torch.optim as optim
    from torch.cuda.amp import GradScaler

    # Adjust name for quantization if needed
    if quant:
        exp_name += "_quant"

    print(f"[•] Starting experiment '{exp_name}' in workflow '{workflow}'")

    # 1. Directory Setup
    metrics_dir = os.path.join(save_path, "metrics")
    plots_dir = os.path.join(save_path, "plots")
    ensure_dir(metrics_dir); ensure_dir(plots_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 2. Initialize Training Components
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scaler = GradScaler(enabled=quant)

    all_data = {
        "accuracies": [], 
        "losses": [], 
        "best_acc": 0.0, 
        "patience_counter": 0
    }

    # 3. Training Loop
    for epoch in range(1, epochs + 101 if post_compress_epochs else epochs + 1):
        print(f"[•] Epoch {epoch}")

        # Execute one epoch of training
        avg_loss, acc = train_one_epoch(
            model, train_loader, optimizer, device, 
            scaler=scaler, use_autocast=quant
        )

        all_data["accuracies"].append(acc)
        all_data["losses"].append(avg_loss)

        # Logic for Early Stopping / Best Acc tracking
        if acc > all_data["best_acc"] + 0.05: # 0.05 threshold
            all_data["best_acc"] = acc
            all_data["patience_counter"] = 0
        else:
            all_data["patience_counter"] += 1

        # Early Stopping Logic (Post-compression phase)
        if post_compress_epochs and epoch > epochs:
            if all_data["patience_counter"] >= 5:
                print(f"[!] Early stopping triggered at epoch {epoch}")
                break

    # 4. Finalization & Diagnostics
    # Performance Benchmarking
    param_count = count_trainable_params(model)
    infer_time, flops, total_size_mb = benchmark_model(model, test_loader, device, quant=quant)

    all_data.update({
        "param_count": param_count,
        "inference_time": infer_time,
        "flops": flops,
        "total_size_mb": total_size_mb,
        "final_accuracy": all_data["accuracies"][-1] if all_data["accuracies"] else 0,
    })

    # Run remaining diagnostics/plotting
    run_full_diagnostics(model, data_shape, {exp_name: all_data}, plots_dir, exp_name, 
                         test_dataloader=test_loader, collapse_range=collapse_range, 
                         device=device, quant=quant)

    plot_accuracy_loss_curve(all_data["accuracies"], all_data["losses"], workflow, exp_name, plots_dir)

    model_root = f"{model.__class__.__name__}_{train_loader.dataset.__class__.__name__}"
    safe_update_metrics_json(model_root, f"{exp_name}_{workflow}", all_data, metrics_dir)
    merge_all_metrics(metrics_dir)

    print(f"[✓] Experiment '{exp_name}' completed.")
    return all_data




# =====================================================
# === Experiment Entry Point ===
# =====================================================

def run_collapse_experiment(
    experiments,
    train_loader,
    test_loader,
    device,
    epochs,
    model_class=VGG16,
    model_kwargs=None,
    data_shape=None,
    save_path="./runs",
    post_compress_epochs=False,
    quant=False,
    replacement=None,
):
    """Build the model, optionally collapse user-submitted layer spans (each
    replaced by the default conv block or by the user's `replacement` class),
    then train and diagnose. No checkpoints: runs start fresh every time."""
    model_kwargs = model_kwargs or {}
    exp_name, collapse_range = list(experiments.items())[0]

    base_model = model_class(**model_kwargs)
    _wrap_pools_safe(base_model)

    compression_set = _make_compression_set(collapse_range)
    if compression_set:
        print(f"[•] Collapsing ranges {compression_set} for {exp_name}")
        base_model = collapse_only(
            model=base_model,
            compression_set=compression_set,
            input_shape=model_kwargs['one_batch'].shape,
            device=device,
            dry_run=False,
            debug=True,
            handle_skips=True,
            replacement=replacement,
        )
        print(f"[INFO] Collapsed model: {describe_model(base_model, train_loader)}")

    data = run_experiment(
        model=base_model,
        model_kwargs=model_kwargs,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=epochs,
        workflow="default",
        exp_name=exp_name,
        data_shape=data_shape,
        save_path=save_path,
        post_compress_epochs=post_compress_epochs,
        quant=quant,
    )
    return base_model
