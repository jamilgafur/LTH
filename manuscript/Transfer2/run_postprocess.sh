#!/bin/bash

# Define the models and datasets to process
models=("VGG16" "RegNetX_400MF" "XceptionNet" "InceptionNet" "MobileNet" "ConvNeXt")
datasets=("tinyimagenet" "Cifar100" "Cifar10")

# Measurement reps per job (env-overridable, e.g. REPS=3 ./run_postprocess.sh).
# Existing CSVs with fewer than REPS real-GPU rows get resubmitted.
REPS="${REPS:-10}"

# FORCE=1 bypasses the skip gate below entirely: resubmits every combo,
# including ones with 'no_collapsed_regions' verdict rows (use after a fresh
# stage-1/stage-2 rerun changes the region maps).
FORCE="${FORCE:-0}"

# CIFAR-C corruption dir. Empty = ./corruption_data, auto-staged on this login
# node (compute nodes have no internet — see README 'Corruption data staging').
# CORRUPTIONS_DIR=skip disables corruption eval entirely.
# e.g. CORRUPTIONS_DIR=/scratch/$USER/corruptions ./run_postprocess.sh
CORRUPTIONS_DIR="${CORRUPTIONS_DIR:-$PWD/corruption_data}"
if [ "$CORRUPTIONS_DIR" == "skip" ]; then
    CORRUPTIONS_DIR=""
elif [ ! -d "$CORRUPTIONS_DIR/CIFAR-10-C" ] || [ ! -d "$CORRUPTIONS_DIR/CIFAR-100-C" ]; then
    echo "Staging CIFAR-C in $CORRUPTIONS_DIR ..."
    ./download_corruptions.sh "$CORRUPTIONS_DIR" || {
        echo "[WARN] corruption staging failed — submitting without --corruptions-dir"
        CORRUPTIONS_DIR=""
    }
fi

# QUANT_master: set to "True" to run both fp32 and fp16 (new behavior),
# "False" to run only fp32 (legacy behavior). Default: True to use new behavior.
# e.g. QUANT_master=False ./run_postprocess.sh
QUANT_master="${QUANT_master:-True}"

# IMP sweep round cap per config (0 disables). Bounds flat-accuracy sweeps
# that the 5pp collapse rule cannot stop. e.g. IMP_MAX_ROUNDS=15 ./run_postprocess.sh
IMP_MAX_ROUNDS="${IMP_MAX_ROUNDS:-20}"

echo "=== Submitting CKA Post-Processing Jobs ==="

# Epoch configs as "EPOCHS PRETRAIN" pairs (matches temp1/temp2 arg order)
configs=("100 300" "300 100")

for model in "${models[@]}"; do
    for dataset in "${datasets[@]}"; do
        for cfg in "${configs[@]}"; do
            read -r EPOCHS PRETRAIN <<< "$cfg"

            # Target CSV as main.py auto-names it (no _quant suffix since both precisions in one file)
            CSV="cka_results_${model}_${dataset}_pre${PRETRAIN}_post${EPOCHS}.csv"

            # Skip only when the CSV already holds >= REPS real (non-CPU)
            # measurement rows in EVERY required precision (fp32 always, fp16
            # too when --quant runs both), in the current schema (the
            # saturated-energy / loader-floor column set), or when a
            # 'no_collapsed_regions' verdict row exists AND the collapsed
            # artifact is still untrained (nothing to measure; rerun once the
            # artifact lands). Per-precision counting matters: two checkpoints
            # x reps of fp32-only rows must not look 'done'. CPU-only rows (bad
            # node), old-schema rows, 1-byte placeholders and missing files get
            # (re)submitted.
            if [ "$FORCE" != "1" ] && python3 - "$CSV" "$model" "$dataset" "$EPOCHS" "$PRETRAIN" "$REPS" "$QUANT_master" "$CORRUPTIONS_DIR" <<'PY'
import csv, glob, os, sys
csv_path, model, dataset, epochs, pretrain, reps_needed, quant_master, corr_dir = sys.argv[1:9]
try:
    with open(csv_path) as f:
        rows = [r for r in csv.reader(f) if r]
    hdr = rows[0]
    gi = hdr.index("gpu_name")
    si = hdr.index("status") if "status" in hdr else -1
    pi = hdr.index("precision") if "precision" in hdr else -1
    real_rows = [r for r in rows[1:]
                 if len(r) > gi and r[gi].strip() and r[gi].strip().upper() != "CPU"
                 and (si < 0 or len(r) <= si or r[si] != "no_collapsed_regions")]
    verdict = any(si >= 0 and len(r) > si and r[si] == "no_collapsed_regions"
                  for r in rows[1:])
    # Done = >= reps_needed rows in EVERY required precision (fp32 always, fp16
    # too when --quant runs both). A single run writes checkpoints*reps rows per
    # precision, so this holds for 1- and 2-checkpoint configs alike.
    per_prec = {}
    for r in real_rows:
        p = r[pi].strip().lower() if (pi >= 0 and len(r) > pi) else "fp32"
        per_prec[p] = per_prec.get(p, 0) + 1
    required = {"fp32"} | ({"fp16"} if quant_master == "True" else set())
    done = all(per_prec.get(p, 0) >= int(reps_needed) for p in required)
    # Schema gate: rows measured before the saturated-energy / loader-floor
    # columns existed do not count as done, however many reps they have.
    need = ("j_per_img_saturated_collapsed", "loader_joules", "n_power_samples_collapsed",
            "acc_test_collapsed")
    schema_ok = all(c in hdr for c in need)
    artifact = glob.glob(
        f"../Tranfer/{model}_{dataset}_*epochs{epochs}_pretrain{pretrain}"
        f"/checkpoints/final_JF_Dynamic_Region_All_Combined_whole.pt") or glob.glob(
        f"../Tranfer/{model}_{dataset}_*epochs{epochs}_pretrain{pretrain}"
        f"/checkpoints/final_JF_Set_*_whole.pt")
    # Corruption gate: with a staged CIFAR-C dir, CIFAR-10/100 configs are done
    # only with a complete corruption side CSV too — 15 corruptions x 5
    # severities = 75 pairs per required precision (the tidy CSV encodes
    # precision in its 'quant' column: False=fp32, True=fp16). tinyimagenet has
    # no CIFAR-C and is exempt. Verdict rows stay exempt below: a config with
    # no collapsible regions can never write corruption rows, and must not be
    # resubmitted forever.
    corr_ok = True
    if corr_dir and dataset in ("Cifar10", "Cifar100"):
        try:
            with open(f"corruption_{os.path.splitext(csv_path)[0]}.csv") as f:
                crows = [r for r in csv.DictReader(f) if r]
            corr_ok = all(
                len({(r["corruption"], r["severity"]) for r in crows
                     if r.get("quant", "").strip().lower() == ("true" if p == "fp16" else "false")}) >= 75
                for p in required)
        except Exception:
            corr_ok = False
    sys.exit(0 if (done and schema_ok and corr_ok) or (verdict and not artifact) else 1)
except Exception:
    sys.exit(1)   # unreadable / no column / empty placeholder => run
PY
            then
                echo "SKIP (>= $REPS rows per required precision): $CSV"
                continue
            fi

            # Submit the post-processing job using SGE GPU flags
            # With new code, QUANT=True runs both fp32 and fp16 in one job
            # Use UI-GPU queue for GPU access (1 running job per user limit)
            if [ "$QUANT_master" == "True" ]; then
                QUANT_FLAG="True"
            else
                QUANT_FLAG="False"
            fi
            command="qsub -q all.q -l ngpus=1 -v MODEL=\"$model\",DATASET=\"$dataset\",EPOCHS=\"$EPOCHS\",PRETRAIN=\"$PRETRAIN\",REPS=\"$REPS\",CORRUPTIONS_DIR=\"$CORRUPTIONS_DIR\",QUANT=\"$QUANT_FLAG\",IMP_MAX_ROUNDS=\"$IMP_MAX_ROUNDS\" submit_postprocess.pbs"

            echo "Executing: $command"
            eval "$command"

        done
    done
done

echo "All jobs submitted to the queue."
