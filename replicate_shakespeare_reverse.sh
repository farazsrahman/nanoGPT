#!/usr/bin/env bash
# Replication script for the forward vs. reversed Shakespeare experiment.
# Trains nanoGPT with default shakespeare_char settings in both directions
# across 3 seeds and logs validation loss for comparison.
#
# Usage (from the nanoGPT/ directory):
#   bash replicate_shakespeare_reverse.sh
#
# Results land in results/ as CSVs; run results_shakespear_reverse.ipynb to plot.

set -euo pipefail

PYTHON=${PYTHON:-/venv/main/bin/python}
cd "$(dirname "$0")"

echo "Using Python: $PYTHON"
echo "Working directory: $(pwd)"

# --------------------------------------------------------------------------
# 1. Prepare datasets
# --------------------------------------------------------------------------
echo ""
echo "=== Step 1: Prepare forward dataset ==="
$PYTHON data/shakespeare_char/prepare.py

echo ""
echo "=== Step 2: Prepare reversed dataset ==="
$PYTHON data/shakespeare_char_reversed/prepare.py

# --------------------------------------------------------------------------
# 2. Training runs
# --------------------------------------------------------------------------
mkdir -p results

SEEDS=(1 2 3)

echo ""
echo "=== Step 3: Train forward models (L->R) ==="
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "--- Forward | seed=$SEED ---"
    $PYTHON train.py config/train_shakespeare_char.py \
        --seed=$SEED \
        --out_dir=out-shakespeare-forward-seed${SEED} \
        --log_file=results/forward_seed${SEED}.csv \
        --compile=False
done

echo ""
echo "=== Step 4: Train reversed models (R->L) ==="
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "--- Reversed | seed=$SEED ---"
    $PYTHON train.py config/train_shakespeare_char_reversed.py \
        --seed=$SEED \
        --out_dir=out-shakespeare-reversed-seed${SEED} \
        --log_file=results/reversed_seed${SEED}.csv \
        --compile=False
done

# --------------------------------------------------------------------------
# 3. Execute notebook
# --------------------------------------------------------------------------
echo ""
echo "=== Step 5: Execute results notebook ==="
$PYTHON -m jupyter nbconvert --to notebook --execute --inplace \
    results_shakespear_reverse.ipynb

echo ""
echo "Done. Plot saved to results/forward_vs_reversed_val_loss.png"
