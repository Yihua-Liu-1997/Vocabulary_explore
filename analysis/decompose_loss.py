"""Phase 4 - Task 4.2: Decompose loss into compression / parameter / learning difficulty channels.

Three analyses:
1. Compression channel: same model, artificially truncated sequences
2. Parameter channel: compare models with matched total params
3. Learning difficulty channel: correlate token frequency entropy with per-bin loss
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyze_compression_channel(eval_results):
    """Channel 1: How much does sequence compression help?
    
    Compare bits-per-byte across V. The gap attributable to seeing the same
    content in fewer tokens (shorter sequences) is the compression channel.
    """
    print("\n=== Compression Channel ===")
    print("  V-large models see shorter sequences for the same byte content.")
    print("  Compression benefit = reduction in per-byte loss from shorter sequences.\n")

    vs = sorted(eval_results.keys())
    for v in vs:
        r = eval_results[v]
        bpt = r["bytes_per_token"]
        bpb = r["val_bits_per_byte"]
        raw = r["val_loss_raw"]
        print(f"  V={v:>7d}  c(V)={bpt:.3f} bytes/tok  "
              f"raw_loss={raw:.4f} nats/tok  bpb={bpb:.4f}")

    return {v: eval_results[v] for v in vs}


def analyze_parameter_channel(eval_results, hidden_dim=2048):
    """Channel 2: Embedding params vs transformer capacity.
    
    For each V, compute what fraction of total params are in vocabulary layers.
    """
    print("\n=== Parameter Channel ===")
    print("  Larger V -> more params in embedding/output, less relative capacity in transformer.\n")

    non_vocab_params = 800_000_000  # ~0.8B fixed

    records = []
    for v in sorted(eval_results.keys()):
        r = eval_results[v]
        vocab_params = 2 * v * hidden_dim
        total = non_vocab_params + vocab_params
        vocab_pct = vocab_params / total * 100
        records.append({
            "V": v,
            "total_params_M": total / 1e6,
            "vocab_params_M": vocab_params / 1e6,
            "vocab_pct": vocab_pct,
            "bpb": r["val_bits_per_byte"],
        })
        print(f"  V={v:>7d}  total={total/1e6:.0f}M  vocab={vocab_params/1e6:.0f}M ({vocab_pct:.1f}%)  bpb={r['val_bits_per_byte']:.4f}")

    return records


def analyze_learning_difficulty(eval_results):
    """Channel 3: Token frequency distribution and per-bin loss.
    
    Larger V -> more skewed frequency distribution -> different learning difficulty profile.
    """
    print("\n=== Learning Difficulty Channel ===")
    print("  Per-frequency-bin loss shows where larger V helps/hurts.\n")

    bin_names = ["top100", "100-1K", "1K-10K", "10K+"]
    for v in sorted(eval_results.keys()):
        r = eval_results[v]
        bins = r.get("per_freq_bin", {})
        parts = [f"{b}={bins[b]['avg_loss']:.3f}" for b in bin_names if b in bins]
        print(f"  V={v:>7d}  " + "  ".join(parts))

    return {v: eval_results[v].get("per_freq_bin", {}) for v in sorted(eval_results.keys())}


def make_decomposition_plot(eval_results, hidden_dim, output_dir):
    """Summary decomposition figure."""
    vs = sorted(eval_results.keys())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Compression
    ax = axes[0]
    bpts = [eval_results[v]["bytes_per_token"] for v in vs]
    bpbs = [eval_results[v]["val_bits_per_byte"] for v in vs]
    ax.plot(bpts, bpbs, "o-", linewidth=2)
    for v, bpt, bpb in zip(vs, bpts, bpbs):
        ax.annotate(f"{v//1000}K", (bpt, bpb), fontsize=8, textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("bytes/token c(V)")
    ax.set_ylabel("bits per byte")
    ax.set_title("Compression Channel")
    ax.grid(True, alpha=0.3)

    # Panel 2: Parameter allocation
    ax = axes[1]
    non_vocab = 800_000_000
    vocab_pcts = [2 * v * hidden_dim / (non_vocab + 2 * v * hidden_dim) * 100 for v in vs]
    ax.plot(vocab_pcts, bpbs, "s-", linewidth=2, color="C1")
    for v, vp, bpb in zip(vs, vocab_pcts, bpbs):
        ax.annotate(f"{v//1000}K", (vp, bpb), fontsize=8, textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("Vocab params share (%)")
    ax.set_ylabel("bits per byte")
    ax.set_title("Parameter Channel")
    ax.grid(True, alpha=0.3)

    # Panel 3: Learning difficulty
    ax = axes[2]
    bin_names = ["top100", "100-1K", "1K-10K", "10K+"]
    x = np.arange(len(bin_names))
    n_v = len(vs)
    w = 0.7 / n_v
    for i, v in enumerate(vs):
        bins = eval_results[v].get("per_freq_bin", {})
        vals = [bins.get(b, {}).get("avg_loss", 0) for b in bin_names]
        ax.bar(x + i * w, vals, w, label=f"{v//1000}K")
    ax.set_xticks(x + w * n_v / 2)
    ax.set_xticklabels(bin_names)
    ax.set_ylabel("Per-token loss (nats)")
    ax.set_title("Learning Difficulty Channel")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "loss_decomposition.png"), dpi=150)
    plt.close(fig)
    print(f"\nSaved: {output_dir}/loss_decomposition.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", default="results/eval")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--output_dir", default="results/figures")
    args = parser.parse_args()

    import yaml, glob
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.output_dir, exist_ok=True)

    eval_files = sorted(glob.glob(os.path.join(args.eval_dir, "V*_eval.json")))
    eval_results = {}
    for path in eval_files:
        with open(path) as f:
            d = json.load(f)
        eval_results[d["vocab_size"]] = d

    if not eval_results:
        print("No eval results found.")
        return

    analyze_compression_channel(eval_results)
    analyze_parameter_channel(eval_results, cfg["model"]["hidden_dim"])
    analyze_learning_difficulty(eval_results)
    make_decomposition_plot(eval_results, cfg["model"]["hidden_dim"], args.output_dir)


if __name__ == "__main__":
    main()
