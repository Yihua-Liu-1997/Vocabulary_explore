"""Phase 1 - Task 1.2: Tokenize raw text to numpy memmap via streaming.

Streams SlimPajama, tokenizes on-the-fly, saves as contiguous uint32 memmap.
All V configs read the exact same raw bytes (guaranteed by deterministic streaming order).

Usage:
  python scripts/preprocess_data.py --vocab_size 32768 --target_bytes 50000000000
  python scripts/preprocess_data.py --vocab_size 32768 --target_bytes 50000000000 --split val
"""

import argparse
import os
import json
import numpy as np
import yaml
from tokenizers import Tokenizer
from datasets import load_dataset
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--vocab_size", type=int, required=True)
    parser.add_argument("--tokenizer_dir", default="tokenizers")
    parser.add_argument("--output_dir", default="data/tokenized")
    parser.add_argument("--target_bytes", type=int, default=None,
                        help="Override target bytes from config")
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--val_bytes", type=int, default=500_000_000,
                        help="Bytes for validation set (default 500MB)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    target = args.target_bytes or cfg["training"]["target_bytes"]
    if args.split == "val":
        target = args.val_bytes

    tok_path = os.path.join(args.tokenizer_dir, f"bpe_{args.vocab_size}", "tokenizer.json")
    tokenizer = Tokenizer.from_file(tok_path)

    out_dir = os.path.join(args.output_dir, f"V{args.vocab_size}")
    os.makedirs(out_dir, exist_ok=True)
    memmap_path = os.path.join(out_dir, f"{args.split}.bin")
    meta_path = os.path.join(out_dir, f"{args.split}_meta.json")

    # For val split, skip the training bytes first to ensure non-overlap
    hf_split = "validation" if args.split == "val" else "train"
    ds = load_dataset("cerebras/SlimPajama-627B", split=hf_split, streaming=True)

    # Phase 1: count tokens to know memmap size
    print(f"[{args.split}] Tokenizing V={args.vocab_size}, target={target/1e9:.1f}GB ...")
    print("  Pass 1: counting tokens ...")

    all_tokens = []
    total_bytes = 0
    total_tokens = 0
    n_docs = 0

    eos_id = tokenizer.token_to_id("<|endoftext|>")

    for doc in tqdm(ds, desc="tokenizing"):
        text = doc["text"]
        text_bytes = len(text.encode("utf-8"))
        ids = tokenizer.encode(text).ids
        if eos_id is not None:
            ids.append(eos_id)

        all_tokens.extend(ids)
        total_bytes += text_bytes
        total_tokens += len(ids)
        n_docs += 1

        if total_bytes >= target:
            break

    print(f"  {n_docs} docs, {total_bytes/1e9:.2f} GB, {total_tokens:,} tokens")
    print(f"  Effective c(V) = {total_bytes/total_tokens:.3f} bytes/token")

    # Write memmap
    print(f"  Writing memmap to {memmap_path} ...")
    arr = np.array(all_tokens, dtype=np.uint32)
    mm = np.memmap(memmap_path, dtype=np.uint32, mode="w+", shape=arr.shape)
    mm[:] = arr[:]
    mm.flush()
    del mm

    meta = {
        "vocab_size": args.vocab_size,
        "split": args.split,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "n_docs": n_docs,
        "compression_ratio": total_bytes / total_tokens,
        "dtype": "uint32",
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Done. Memmap: {os.path.getsize(memmap_path)/1e9:.2f} GB")


if __name__ == "__main__":
    main()
