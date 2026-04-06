"""Phase 3: Evaluation script.

1. Compute validation loss (raw + normalized as bits-per-byte)
2. Per-token-frequency-bin loss analysis
3. Export results for downstream lm-eval-harness benchmarks

Usage:
  python scripts/eval.py --checkpoint checkpoints/V32768_seed42/best.pt \
                          --data_path data/tokenized/V32768/ \
                          --vocab_size 32768
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer

from model import build_model_from_yaml


@torch.no_grad()
def compute_val_loss(model, data, seq_len, batch_size, device, n_batches=50):
    """Raw validation loss."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for _ in range(n_batches):
        ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum"
        )
        total_loss += loss.item()
        total_tokens += y.numel()
    return total_loss / total_tokens


@torch.no_grad()
def per_frequency_bin_loss(model, data, tokenizer, seq_len, device, n_batches=30, batch_size=4):
    """Compute per-token loss grouped by token frequency bins."""
    vocab = tokenizer.get_vocab()
    vocab_size = len(vocab)

    # Count token frequencies in data (sample)
    sample_size = min(len(data), 10_000_000)
    sample = data[:sample_size]
    freq = np.bincount(sample, minlength=vocab_size)
    freq_rank = np.argsort(-freq)  # most frequent first
    rank_of = np.empty(vocab_size, dtype=np.int64)
    rank_of[freq_rank] = np.arange(vocab_size)

    bins = {
        "top100": (0, 100),
        "100-1K": (100, 1000),
        "1K-10K": (1000, 10000),
        "10K+": (10000, vocab_size),
    }

    bin_loss = {name: 0.0 for name in bins}
    bin_count = {name: 0 for name in bins}

    model.eval()
    for _ in range(n_batches):
        ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix]).to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(x)

        per_token_loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1), reduction="none"
        )
        targets_flat = y.view(-1).cpu().numpy()
        losses_flat = per_token_loss.cpu().float().numpy()
        ranks = rank_of[targets_flat]

        for name, (lo, hi) in bins.items():
            mask = (ranks >= lo) & (ranks < hi)
            bin_loss[name] += losses_flat[mask].sum()
            bin_count[name] += mask.sum()

    result = {}
    for name in bins:
        if bin_count[name] > 0:
            result[name] = {
                "avg_loss": float(bin_loss[name] / bin_count[name]),
                "count": int(bin_count[name]),
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--vocab_size", type=int, required=True)
    parser.add_argument("--tokenizer_dir", default="tokenizers")
    parser.add_argument("--output_dir", default="results/eval")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = cfg["data"]["seq_len"]

    # Load model
    model = build_model_from_yaml(cfg, args.vocab_size).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded {args.checkpoint}")

    # Load validation data
    val_bin = os.path.join(args.data_path, "val.bin")
    val_meta_path = os.path.join(args.data_path, "val_meta.json")
    with open(val_meta_path) as f:
        val_meta = json.load(f)
    val_data = np.memmap(val_bin, dtype=np.uint32, mode="r")
    bytes_per_token = val_meta["compression_ratio"]

    # Load tokenizer
    tok_path = os.path.join(args.tokenizer_dir, f"bpe_{args.vocab_size}", "tokenizer.json")
    tokenizer = Tokenizer.from_file(tok_path)

    # 1. Validation loss
    print("Computing validation loss ...")
    val_loss = compute_val_loss(model, val_data, seq_len, args.batch_size, device)
    val_bpb = val_loss / (math.log(2) * bytes_per_token)
    normalized_loss = val_loss / math.log(args.vocab_size)
    print(f"  raw_loss={val_loss:.4f}  bpb={val_bpb:.4f}  normalized={normalized_loss:.4f}")

    # 2. Per-frequency-bin loss
    print("Computing per-frequency-bin loss ...")
    bin_results = per_frequency_bin_loss(model, val_data, tokenizer, seq_len, device)
    for name, info in bin_results.items():
        print(f"  {name}: avg_loss={info['avg_loss']:.4f}  count={info['count']}")

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    result = {
        "vocab_size": args.vocab_size,
        "checkpoint": args.checkpoint,
        "val_loss_raw": val_loss,
        "val_bits_per_byte": val_bpb,
        "val_loss_normalized": normalized_loss,
        "bytes_per_token": bytes_per_token,
        "per_freq_bin": bin_results,
    }
    out_path = os.path.join(args.output_dir, f"V{args.vocab_size}_eval.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
