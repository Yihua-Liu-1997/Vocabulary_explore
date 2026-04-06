"""Phase 0 - Task 0.2: Train BPE tokenizers for each vocabulary size.

Uses HuggingFace `tokenizers` library with ByteLevel pre-tokenizer (GPT-2 style).
All tokenizers share the same training corpus; only vocab_size differs.
"""

import argparse
import os
import json
import yaml
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors


SPECIAL_TOKENS = ["<|endoftext|>", "<|padding|>"]


def train_bpe_tokenizer(corpus_path: str, vocab_size: int, output_dir: str):
    """Train a BPE tokenizer and save it."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        min_frequency=2,
    )

    tokenizer.train([corpus_path], trainer)

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "tokenizer.json")
    tokenizer.save(save_path)

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "target_vocab_size": vocab_size,
        "corpus": corpus_path,
    }
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  V={vocab_size:>7d} -> actual {tokenizer.get_vocab_size():>7d}  saved to {output_dir}")
    return tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--corpus", default="data/tokenizer_corpus.txt")
    parser.add_argument("--output_dir", default="tokenizers")
    parser.add_argument("--vocab_sizes", nargs="*", type=int, default=None,
                        help="Override V list from config")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    v_list = args.vocab_sizes or cfg["phase0"]["v_candidates"]

    print(f"Training {len(v_list)} tokenizers on {args.corpus}")
    print(f"V list: {v_list}")

    for v in v_list:
        out = os.path.join(args.output_dir, f"bpe_{v}")
        if os.path.exists(os.path.join(out, "tokenizer.json")):
            print(f"  V={v} already exists, skipping")
            continue
        train_bpe_tokenizer(args.corpus, v, out)

    print("All tokenizers trained.")


if __name__ == "__main__":
    main()
