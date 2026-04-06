#!/bin/bash
# Preprocess data for all V configs (train + val splits).
# Can run in parallel since each V is independent.
#
# Usage:
#   bash scripts/run_preprocess_all.sh
#   bash scripts/run_preprocess_all.sh --dry-run

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

if [ -f results/final_v_grid.txt ]; then
    mapfile -t V_LIST < results/final_v_grid.txt
    echo "Loaded V grid from results/final_v_grid.txt: ${V_LIST[*]}"
else
    V_LIST=(8192 16384 32768 49152 65536 98304 131072 262144)
    echo "Using default V grid: ${V_LIST[*]}"
fi

echo "Preprocessing train + val for ${#V_LIST[@]} vocab sizes..."

PIDS=()
for V in "${V_LIST[@]}"; do
    echo "  V=$V ..."
    if [ "$DRY_RUN" -eq 0 ]; then
        python scripts/preprocess_data.py --vocab_size "$V" --split train > "data/tokenized/preprocess_V${V}_train.log" 2>&1 &
        PIDS+=($!)
        python scripts/preprocess_data.py --vocab_size "$V" --split val > "data/tokenized/preprocess_V${V}_val.log" 2>&1 &
        PIDS+=($!)
    fi
done

if [ "$DRY_RUN" -eq 0 ]; then
    echo "Waiting for all preprocessing jobs..."
    for pid in "${PIDS[@]}"; do
        wait "$pid"
    done
fi

echo "Done."
