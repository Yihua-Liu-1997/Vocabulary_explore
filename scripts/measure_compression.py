"""Phase 0 - Task 0.3: Measure compression ratio c(V) for each tokenizer.

Computes:
  - c(V) = total_bytes / total_tokens  (bytes per token)
  - fertility = avg tokens per whitespace-separated word
  - token length stats
"""

import argparse
import csv
import os
import json
import yaml
from tokenizers import Tokenizer
from tqdm import tqdm


def measure_one(tokenizer_path: str, test_text: str):
    tok = Tokenizer.from_file(tokenizer_path)

    text_bytes = len(test_text.encode("utf-8"))
    encoded = tok.encode(test_text)
    n_tokens = len(encoded.ids)

    compression_ratio = text_bytes / n_tokens if n_tokens > 0 else 0.0

    words = test_text.split()
    n_words = len(words)
    word_tokens = 0
    for i in range(0, n_words, 10000):
        batch = " ".join(words[i : i + 10000])
        word_tokens += len(tok.encode(batch).ids)
    fertility = word_tokens / n_words if n_words > 0 else 0.0

    vocab = tok.get_vocab()
    vocab_size = len(vocab)
    token_lengths = [len(t.encode("utf-8")) for t in vocab.keys()]
    avg_token_len = sum(token_lengths) / len(token_lengths) if token_lengths else 0
    max_token_len = max(token_lengths) if token_lengths else 0
    single_byte_ratio = sum(1 for l in token_lengths if l == 1) / len(token_lengths)

    return {
        "vocab_size": vocab_size,
        "total_bytes": text_bytes,
        "total_tokens": n_tokens,
        "compression_ratio": compression_ratio,
        "fertility": fertility,
        "avg_token_byte_len": avg_token_len,
        "max_token_byte_len": max_token_len,
        "single_byte_token_ratio": single_byte_ratio,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--test_file", default="data/compression_test.txt")
    parser.add_argument("--tokenizer_dir", default="tokenizers")
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    v_list = cfg["phase0"]["v_candidates"]
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading test text from {args.test_file} ...")
    with open(args.test_file, "r", encoding="utf-8") as f:
        test_text = f.read()
    print(f"  {len(test_text.encode('utf-8')) / 1e6:.1f} MB loaded")

    results = []
    for v in tqdm(v_list, desc="Measuring compression"):
        tok_path = os.path.join(args.tokenizer_dir, f"bpe_{v}", "tokenizer.json")
        if not os.path.exists(tok_path):
            print(f"  V={v}: tokenizer not found, skipping")
            continue
        r = measure_one(tok_path, test_text)
        r["target_vocab_size"] = v
        results.append(r)
        print(f"  V={v:>7d}  c(V)={r['compression_ratio']:.3f} bytes/tok  "
              f"fertility={r['fertility']:.3f}  avg_len={r['avg_token_byte_len']:.2f}")

    csv_path = os.path.join(args.output_dir, "compression_stats.csv")
    fieldnames = list(results[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)
    print(f"\nSaved to {csv_path}")

    # Quick plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        vs = [r["target_vocab_size"] for r in results]
        cs = [r["compression_ratio"] for r in results]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(vs, cs, "o-", linewidth=2)
        ax.set_xscale("log")
        ax.set_xlabel("Vocabulary Size V")
        ax.set_ylabel("Compression Ratio c(V)  [bytes/token]")
        ax.set_title("Compression Ratio vs Vocabulary Size")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.output_dir, "compression_curve.png"), dpi=150)
        print(f"Plot saved to {args.output_dir}/compression_curve.png")
    except ImportError:
        print("matplotlib not available, skipping plot")


if __name__ == "__main__":
    main()
