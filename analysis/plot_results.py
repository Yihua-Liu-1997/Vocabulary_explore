"""Phase 4 - Task 4.1: Generate publication-quality plots.

Produces:
  1. V vs normalized loss (bits per byte)
  2. V vs compression ratio with fit
  3. Compute decomposition stacked bar
  4. Per-frequency-bin loss
  5. Parameter efficiency curve
"""

import argparse
import csv
import json
import math
import os
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})


def load_metrics(csv_path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            try:
                r[k] = float(r[k])
            except (ValueError, TypeError):
                pass
    return sorted(rows, key=lambda r: r["vocab_size"])


def load_multi_seed_tb(runs_dir):
    """Load TensorBoard scalars from multiple seeds. Returns dict[V] -> list of final metrics."""
    results = {}
    for path in sorted(glob.glob(os.path.join(runs_dir, "V*_eval.json"))):
        with open(path) as f:
            d = json.load(f)
        v = d["vocab_size"]
        results.setdefault(v, []).append(d)
    return results


def plot_bpb_vs_v(metrics, output_dir):
    """Plot 1: V vs bits per byte."""
    # Group by V for multi-seed
    from collections import defaultdict
    by_v = defaultdict(list)
    for r in metrics:
        by_v[r["vocab_size"]].append(r["val_bits_per_byte"])

    vs = sorted(by_v.keys())
    means = [np.mean(by_v[v]) for v in vs]
    stds = [np.std(by_v[v]) for v in vs]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(vs, means, yerr=stds, fmt="o-", capsize=4, linewidth=2, markersize=6)
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary Size V")
    ax.set_ylabel("Validation Loss (bits per byte)")
    ax.set_title("Vocabulary Size vs Normalized Loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "v_vs_bpb.png"))
    plt.close(fig)
    print("  Saved v_vs_bpb.png")


def plot_per_freq_loss(metrics, output_dir):
    """Plot 4: Per-frequency-bin loss for different V."""
    from collections import defaultdict
    by_v = defaultdict(dict)
    bin_names = ["top100", "100-1K", "1K-10K", "10K+"]

    for r in metrics:
        v = r["vocab_size"]
        for b in bin_names:
            key = f"loss_{b}"
            if key in r and r[key]:
                by_v[v][b] = float(r[key])

    if not by_v:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(bin_names))
    width = 0.8 / len(by_v)

    for i, (v, losses) in enumerate(sorted(by_v.items())):
        vals = [losses.get(b, 0) for b in bin_names]
        ax.bar(x + i * width, vals, width, label=f"V={int(v)}")

    ax.set_xticks(x + width * len(by_v) / 2)
    ax.set_xticklabels(bin_names)
    ax.set_xlabel("Token Frequency Bin")
    ax.set_ylabel("Average Per-Token Loss (nats)")
    ax.set_title("Loss by Token Frequency Bin")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "per_freq_bin_loss.png"))
    plt.close(fig)
    print("  Saved per_freq_bin_loss.png")


def plot_param_efficiency(metrics, model_cfg, output_dir):
    """Plot 5: Total params vs normalized loss."""
    hidden = model_cfg.get("hidden_dim", 2048)
    fig, ax = plt.subplots(figsize=(8, 5))

    vs, bpbs, total_params = [], [], []
    for r in metrics:
        v = r["vocab_size"]
        non_vocab = 800_000_000  # ~0.8B fixed
        vocab = 2 * v * hidden  # embed + output
        total = (non_vocab + vocab) / 1e6
        vs.append(v)
        bpbs.append(r["val_bits_per_byte"])
        total_params.append(total)

    ax.scatter(total_params, bpbs, s=60, zorder=5)
    for v, tp, bpb in zip(vs, total_params, bpbs):
        ax.annotate(f"V={int(v)}", (tp, bpb), textcoords="offset points",
                    xytext=(5, 5), fontsize=8)

    ax.set_xlabel("Total Parameters (M)")
    ax.set_ylabel("Validation Loss (bits per byte)")
    ax.set_title("Parameter Efficiency: Vocab Params vs Loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "param_efficiency.png"))
    plt.close(fig)
    print("  Saved param_efficiency.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="results/all_metrics.csv")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--output_dir", default="results/figures")
    args = parser.parse_args()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.output_dir, exist_ok=True)
    metrics = load_metrics(args.metrics)

    print(f"Loaded {len(metrics)} result rows")
    plot_bpb_vs_v(metrics, args.output_dir)
    plot_per_freq_loss(metrics, args.output_dir)
    plot_param_efficiency(metrics, cfg["model"], args.output_dir)
    print("All plots saved.")


if __name__ == "__main__":
    main()
