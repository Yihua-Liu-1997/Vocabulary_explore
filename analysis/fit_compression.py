"""Phase 0 - Task 0.4: Fit c(V) power law and recommend final V grid.

Reads compression_stats.csv, fits c(V) = alpha * V^beta, computes marginal
gains, and outputs a suggested V grid for LLM training.
"""

import argparse
import os
import csv
import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def power_law(v, alpha, beta):
    return alpha * np.power(v, beta)


def load_stats(csv_path):
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    vs = np.array([int(r["target_vocab_size"]) for r in rows])
    cs = np.array([float(r["compression_ratio"]) for r in rows])
    idx = np.argsort(vs)
    return vs[idx], cs[idx]


def fit_power_law(vs, cs):
    log_v = np.log(vs)
    log_c = np.log(cs)
    popt, pcov = curve_fit(lambda x, a, b: a + b * x, log_v, log_c)
    alpha = np.exp(popt[0])
    beta = popt[1]
    cs_pred = power_law(vs, alpha, beta)
    ss_res = np.sum((cs - cs_pred) ** 2)
    ss_tot = np.sum((cs - np.mean(cs)) ** 2)
    r2 = 1 - ss_res / ss_tot
    return alpha, beta, r2


def compute_marginal_gain(vs, cs):
    """Compute percent change in c(V) between adjacent V."""
    gains = []
    for i in range(1, len(vs)):
        delta_c_pct = (cs[i] - cs[i - 1]) / cs[i - 1] * 100
        gains.append((vs[i - 1], vs[i], delta_c_pct))
    return gains


def suggest_v_grid(vs, cs, gains, min_gain_pct=2.0, target_n=8):
    """Suggest V grid by pruning adjacent V with <min_gain_pct improvement."""
    keep = [True] * len(vs)
    for i, (v_lo, v_hi, gain_pct) in enumerate(gains):
        if abs(gain_pct) < min_gain_pct:
            keep[i + 1] = False

    selected = [v for v, k in zip(vs, keep) if k]

    # Always keep endpoints
    if vs[0] not in selected:
        selected.insert(0, vs[0])
    if vs[-1] not in selected:
        selected.append(vs[-1])

    return sorted(set(selected))


def predict_flops_decomposition(vs, cs, hidden_dim=2048, n_layers=24, ffn_dim=5632,
                                 n_heads=16, seq_len=2048):
    """Predict FLOPs breakdown for different V, assuming 50B bytes training."""
    target_bytes = 50e9
    records = []
    for v, c in zip(vs, cs):
        n_tokens = target_bytes / c
        n_seqs = n_tokens / seq_len

        # per-token FLOPs (forward pass, approx 2 * params per token)
        emb_flops = 2 * v * hidden_dim  # embedding lookup (matmul equivalent)
        attn_flops = 2 * 4 * hidden_dim * hidden_dim + 2 * 2 * seq_len * hidden_dim  # QKV proj + attn
        ffn_flops = 2 * 3 * hidden_dim * ffn_dim  # SwiGLU: gate + up + down
        output_flops = 2 * hidden_dim * v  # output projection

        attn_total = n_layers * attn_flops * n_tokens
        ffn_total = n_layers * ffn_flops * n_tokens
        emb_total = emb_flops * n_tokens
        out_total = output_flops * n_tokens

        total = attn_total + ffn_total + emb_total + out_total

        records.append({
            "V": v,
            "tokens": n_tokens,
            "attention_pct": attn_total / total * 100,
            "ffn_pct": ffn_total / total * 100,
            "embedding_pct": emb_total / total * 100,
            "output_proj_pct": out_total / total * 100,
            "total_pflops": total / 1e15,
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/compression_stats.csv")
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    vs, cs = load_stats(args.input)

    # --- Power law fit ---
    alpha, beta, r2 = fit_power_law(vs, cs)
    print(f"Power law fit: c(V) = {alpha:.4f} * V^{beta:.4f}")
    print(f"R² = {r2:.6f}")

    # --- Marginal gains ---
    gains = compute_marginal_gain(vs, cs)
    print("\nMarginal gains:")
    for v_lo, v_hi, g in gains:
        print(f"  {v_lo:>7d} -> {v_hi:>7d}:  Δc = {g:+.2f}%")

    # --- Suggested grid ---
    suggested = suggest_v_grid(vs, cs, gains)
    print(f"\nSuggested V grid ({len(suggested)} points): {suggested}")

    # --- FLOPs decomposition ---
    flops = predict_flops_decomposition(vs, cs)
    print("\nPredicted FLOPs decomposition:")
    print(f"  {'V':>7s}  {'tokens':>12s}  {'attn%':>6s}  {'ffn%':>6s}  {'emb%':>6s}  {'out%':>6s}  {'PFLOPs':>8s}")
    for r in flops:
        print(f"  {r['V']:>7d}  {r['tokens']:>12.2e}  {r['attention_pct']:>6.1f}  "
              f"{r['ffn_pct']:>6.1f}  {r['embedding_pct']:>6.1f}  {r['output_proj_pct']:>6.1f}  "
              f"{r['total_pflops']:>8.2f}")

    # === Plots ===
    vs_dense = np.logspace(np.log10(vs.min()), np.log10(vs.max()), 200)
    cs_fit = power_law(vs_dense, alpha, beta)

    # 1. Fit curve
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.scatter(vs, cs, s=60, zorder=5, label="measured")
    ax.plot(vs_dense, cs_fit, "r--", label=f"fit: {alpha:.3f}·V^{{{beta:.3f}}}  R²={r2:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary Size V")
    ax.set_ylabel("c(V) [bytes/token]")
    ax.set_title("Compression Ratio Fit")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Residuals
    cs_pred = power_law(vs, alpha, beta)
    residuals = cs - cs_pred
    ax = axes[1]
    ax.bar(range(len(vs)), residuals, tick_label=[str(v) for v in vs])
    ax.set_xlabel("V")
    ax.set_ylabel("Residual (measured - fit)")
    ax.set_title("Fit Residuals")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "compression_fit.png"), dpi=150)
    print(f"\nSaved: {args.output_dir}/compression_fit.png")

    # 3. Compute decomposition
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    v_labels = [str(r["V"]) for r in flops]
    attn = [r["attention_pct"] for r in flops]
    ffn = [r["ffn_pct"] for r in flops]
    emb = [r["embedding_pct"] for r in flops]
    out = [r["output_proj_pct"] for r in flops]
    x = np.arange(len(flops))
    w = 0.6
    ax2.bar(x, attn, w, label="Attention")
    ax2.bar(x, ffn, w, bottom=attn, label="FFN")
    bot2 = [a + f for a, f in zip(attn, ffn)]
    ax2.bar(x, emb, w, bottom=bot2, label="Embedding")
    bot3 = [b + e for b, e in zip(bot2, emb)]
    ax2.bar(x, out, w, bottom=bot3, label="Output Proj")
    ax2.set_xticks(x)
    ax2.set_xticklabels(v_labels, rotation=45)
    ax2.set_xlabel("Vocabulary Size V")
    ax2.set_ylabel("FLOPs share (%)")
    ax2.set_title("Predicted FLOPs Decomposition (50B bytes training)")
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")
    fig2.tight_layout()
    fig2.savefig(os.path.join(args.output_dir, "compute_decomposition_predicted.png"), dpi=150)
    print(f"Saved: {args.output_dir}/compute_decomposition_predicted.png")


if __name__ == "__main__":
    main()
