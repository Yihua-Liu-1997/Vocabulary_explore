#!/bin/bash
# Phase 2: Launch all ablation experiments across 8 GPUs.
#
# Usage:
#   bash scripts/run_ablation.sh              # run all seeds
#   bash scripts/run_ablation.sh --seed 42    # run one seed only
#   bash scripts/run_ablation.sh --dry-run    # print commands only
#
# Expects: V grid written to results/final_v_grid.txt (one V per line)
# If not found, falls back to default grid.

set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="configs/base_config.yaml"
SEEDS=(42 123 777)
NUM_GPUS=8
DRY_RUN=0
SINGLE_SEED=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed) SINGLE_SEED="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# Load V grid
if [ -f results/final_v_grid.txt ]; then
    mapfile -t V_LIST < results/final_v_grid.txt
    echo "Loaded V grid from results/final_v_grid.txt: ${V_LIST[*]}"
else
    V_LIST=(8192 16384 32768 49152 65536 98304 131072 262144)
    echo "Using default V grid: ${V_LIST[*]}"
fi

if [ -n "$SINGLE_SEED" ]; then
    SEEDS=("$SINGLE_SEED")
fi

echo "Seeds: ${SEEDS[*]}"
echo "GPUs: $NUM_GPUS"
echo "---"

# Build job queue: (V, seed) pairs
JOBS=()
for seed in "${SEEDS[@]}"; do
    for v in "${V_LIST[@]}"; do
        JOBS+=("${v}:${seed}")
    done
done

echo "Total jobs: ${#JOBS[@]}"

# Launch in batches of NUM_GPUS
batch=0
for ((i=0; i<${#JOBS[@]}; i+=NUM_GPUS)); do
    batch=$((batch + 1))
    echo ""
    echo "=== Batch $batch ==="
    PIDS=()
    
    for ((j=0; j<NUM_GPUS && i+j<${#JOBS[@]}; j++)); do
        IFS=':' read -r V SEED <<< "${JOBS[$((i+j))]}"
        GPU=$j
        
        CMD="CUDA_VISIBLE_DEVICES=$GPU python scripts/train.py \
            --config $CONFIG \
            --vocab_size $V \
            --tokenizer_path tokenizers/bpe_${V}/ \
            --data_path data/tokenized/V${V}/ \
            --seed $SEED \
            --output_dir checkpoints/V${V}_seed${SEED}/ \
            --tb_dir runs/V${V}_seed${SEED}"
        
        echo "  [GPU $GPU] V=$V seed=$SEED"
        
        if [ "$DRY_RUN" -eq 0 ]; then
            eval "$CMD" > "checkpoints/V${V}_seed${SEED}.log" 2>&1 &
            PIDS+=($!)
        fi
    done
    
    if [ "$DRY_RUN" -eq 0 ]; then
        echo "  Waiting for batch $batch (${#PIDS[@]} jobs) ..."
        for pid in "${PIDS[@]}"; do
            wait "$pid"
            echo "  PID $pid finished (exit $?)"
        done
    fi
done

echo ""
echo "All jobs complete."
