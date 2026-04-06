"""Phase 4 - Task 4.1: Aggregate evaluation results across all runs.

Reads per-V eval JSON files and compression stats, produces a combined CSV.
"""

import argparse
import csv
import json
import os
import glob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", default="results/eval")
    parser.add_argument("--compression_csv", default="results/compression_stats.csv")
    parser.add_argument("--output", default="results/all_metrics.csv")
    args = parser.parse_args()

    # Load compression stats
    compression = {}
    with open(args.compression_csv) as f:
        for row in csv.DictReader(f):
            compression[int(row["target_vocab_size"])] = row

    # Load eval results
    eval_files = sorted(glob.glob(os.path.join(args.eval_dir, "V*_eval.json")))
    print(f"Found {len(eval_files)} eval result files")

    rows = []
    for path in eval_files:
        with open(path) as f:
            data = json.load(f)
        v = data["vocab_size"]
        comp = compression.get(v, {})
        row = {
            "vocab_size": v,
            "val_loss_raw": data["val_loss_raw"],
            "val_bits_per_byte": data["val_bits_per_byte"],
            "val_loss_normalized": data["val_loss_normalized"],
            "bytes_per_token": data["bytes_per_token"],
            "compression_ratio": comp.get("compression_ratio", ""),
            "fertility": comp.get("fertility", ""),
        }
        for bin_name, bin_info in data.get("per_freq_bin", {}).items():
            row[f"loss_{bin_name}"] = bin_info["avg_loss"]
        rows.append(row)

    rows.sort(key=lambda r: r["vocab_size"])

    if rows:
        with open(args.output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"Saved to {args.output}")
    else:
        print("No eval results found.")


if __name__ == "__main__":
    main()
