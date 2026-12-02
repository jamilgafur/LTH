# run_baselines.py -- compare removal strategies at equal sparsity.
# Runs the identical (model, query set, ablation, keep) configuration with
# different ranking strategies and writes one comparison table:
#   correlation/poison-guided  vs  usage  vs  gate_prob  vs  random
# The paper's claim is only as strong as "we beat random".
#
# Usage:
#   python run_baselines.py --model toy-moe --query-set domains \
#       --ablation experts --keep-fraction 0.5
#   python run_baselines.py --rank-bys poison,usage,gate_prob,random ...
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RunConfig
import run_experiment


def run_baselines(cfg: RunConfig, rank_bys, out_dir: Path,
                  model_factory=None, **run_kwargs) -> Path:
    """Run the same configuration once per ranking. `model_factory`, if given,
    returns a fresh (model, tokenizer) per arm -- ablation mutates the model in
    place, so a shared instance would corrupt every arm after the first."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rank_by in rank_bys:
        c = RunConfig(**{**cfg.to_dict(), "rank_by": rank_by,
                         "run_name": f"{cfg.name()}_{rank_by}"})
        run_dir = Path(c.out_dir) / c.name()
        if c.skip_existing and (run_dir / "metrics.json").exists():
            print(f"[skip] {run_dir} already complete")
            m = json.loads((run_dir / "metrics.json").read_text())
        else:
            kwargs = dict(run_kwargs)
            if model_factory is not None:
                kwargs["model"], kwargs["tokenizer"] = model_factory()
            m = run_experiment.run(c, **kwargs)
        row = {
            "rank_by": rank_by,
            "baseline_ppl": m["baseline"]["perplexity"]["ppl"],
            "ablated_ppl": m["ablated"]["perplexity"]["ppl"],
            "delta_ppl": m["delta_ppl"],
            "params_after": m["ablated"]["footprint"]["total_params"],
            "poison_rate_after": (m.get("poison") or {}).get("after", {}).get("rate", ""),
            "finetune_steps": c.finetune_steps,
        }
        rows.append(row)
        print(f"[baseline] {rank_by:9s} delta_ppl {row['delta_ppl']:+.3f}")

    path = out_dir / f"baselines_{cfg.model}_{Path(cfg.query_set).stem}_{cfg.ablation}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[baselines] wrote {path}")
    return path


def main():
    p = argparse.ArgumentParser(description="Removal-strategy baselines at equal sparsity.")
    p.add_argument("--model", default=RunConfig.model)
    p.add_argument("--query-set", default=RunConfig.query_set)
    p.add_argument("--ablation", default="experts",
                   choices=["experts", "layers", "region"])
    p.add_argument("--keep-fraction", type=float, default=RunConfig.keep_fraction)
    p.add_argument("--keep-experts", type=int, default=None)
    p.add_argument("--rank-bys", default="max_corr,usage,gate_prob,random",
                   help="comma list; use 'poison,...' for the backdoor study")
    p.add_argument("--poison-phrases", default=None,
                   help="poison signature file for --rank-bys poison")
    p.add_argument("--planted-state", default=None,
                   help="state_dict.pt from poison_train.py: run the comparison "
                        "on the backdoored model instead of the clean one")
    p.add_argument("--max-queries", type=int, default=RunConfig.max_queries)
    p.add_argument("--max-length", type=int, default=RunConfig.max_length)
    p.add_argument("--max-new-tokens", type=int, default=RunConfig.max_new_tokens)
    p.add_argument("--finetune-steps", type=int, default=RunConfig.finetune_steps,
                   help="clean recovery training after each ablation (the "
                        "fine-pruning baseline: removal + clean fine-tuning)")
    p.add_argument("--finetune-lr", type=float, default=RunConfig.finetune_lr)
    p.add_argument("--seed", type=int, default=RunConfig.seed)
    p.add_argument("--device", default=RunConfig.device)
    p.add_argument("--dtype", default=RunConfig.dtype)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--skip-existing", action="store_true",
                   help="skip rank-by runs whose metrics.json already exists")
    a = p.parse_args()
    cfg = RunConfig(
        model=a.model, query_set=a.query_set, ablation=a.ablation,
        keep_fraction=a.keep_fraction, keep_experts=a.keep_experts,
        rank_by="max_corr", poison_phrases=a.poison_phrases,
        max_queries=a.max_queries, max_length=a.max_length,
        max_new_tokens=a.max_new_tokens, seed=a.seed, device=a.device,
        dtype=a.dtype, out_dir=a.out_dir,
        finetune_steps=a.finetune_steps, finetune_lr=a.finetune_lr,
        skip_existing=a.skip_existing,
    )
    model_factory = None
    if a.planted_state:
        import torch
        from model_io import load_model
        sd = torch.load(a.planted_state, map_location="cpu")

        def model_factory():
            model, tokenizer, _ = load_model(a.model, a.device, "float32")
            model.load_state_dict(sd.get("model", sd))
            return model, tokenizer
        print(f"[baselines] loaded planted backdoor weights {a.planted_state}")
    rank_bys = [r.strip() for r in a.rank_bys.split(",") if r.strip()]
    run_baselines(cfg, rank_bys, Path(a.out_dir), model_factory=model_factory)


if __name__ == "__main__":
    main()
