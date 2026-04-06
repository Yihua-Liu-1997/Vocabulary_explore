"""Phase 0 - Task 0.1: Extract tokenizer training corpus from SlimPajama via streaming.

No full download needed. Streams data from HuggingFace and writes to local text files.
Produces two non-overlapping splits:
  1. tokenizer_corpus.txt  (~1GB) for BPE training
  2. compression_test.txt  (~100MB) for compression ratio measurement

For users in China, set HF_ENDPOINT before running:
  export HF_ENDPOINT=https://hf-mirror.com
"""

import argparse
import os
import yaml
from datasets import load_dataset
from tqdm import tqdm


def stream_slimpajama_text(target_bytes, skip_bytes=0):
    """Yield text documents from SlimPajama streaming, tracking byte count."""
    ds = load_dataset(
        "cerebras/SlimPajama-627B",
        split="train",
        streaming=True,
    )
    accumulated = 0
    skipped = 0
    for doc in ds:
        text = doc["text"]
        text_bytes = len(text.encode("utf-8"))
        if skipped < skip_bytes:
            skipped += text_bytes
            continue
        yield text
        accumulated += text_bytes
        if accumulated >= target_bytes:
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--output_dir", default="data")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    tok_bytes = cfg["phase0"]["tokenizer_corpus_bytes"]
    test_bytes = cfg["phase0"]["compression_test_bytes"]
    os.makedirs(args.output_dir, exist_ok=True)

    tok_path = os.path.join(args.output_dir, "tokenizer_corpus.txt")
    test_path = os.path.join(args.output_dir, "compression_test.txt")

    # --- tokenizer training corpus ---
    print(f"Streaming ~{tok_bytes / 1e9:.1f}GB for tokenizer training corpus...")
    written = 0
    with open(tok_path, "w", encoding="utf-8") as f:
        for text in tqdm(stream_slimpajama_text(tok_bytes), desc="tokenizer corpus"):
            f.write(text + "\n")
            written += len(text.encode("utf-8"))
            if written >= tok_bytes:
                break
    print(f"  -> {tok_path}  ({written / 1e9:.2f} GB)")

    # --- compression test set (non-overlapping, skip the first chunk) ---
    print(f"Streaming ~{test_bytes / 1e6:.0f}MB for compression test set...")
    written2 = 0
    with open(test_path, "w", encoding="utf-8") as f:
        for text in tqdm(
            stream_slimpajama_text(test_bytes, skip_bytes=tok_bytes),
            desc="compression test",
        ):
            f.write(text + "\n")
            written2 += len(text.encode("utf-8"))
            if written2 >= test_bytes:
                break
    print(f"  -> {test_path}  ({written2 / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
