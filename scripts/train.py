"""Phase 2: Main single-GPU pretraining script.

Usage:
  CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
    --config configs/base_config.yaml \
    --vocab_size 32768 \
    --tokenizer_path tokenizers/bpe_32768/ \
    --data_path data/tokenized/V32768/ \
    --seed 42 \
    --output_dir checkpoints/V32768_seed42/
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.tensorboard import SummaryWriter

from model import LLaMAModel, ModelConfig, build_model_from_yaml


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class MemmapDataset:
    """Reads pre-tokenized memmap and yields random contiguous chunks."""

    def __init__(self, data_path: str, seq_len: int):
        meta_path = os.path.join(data_path, "train_meta.json")
        with open(meta_path) as f:
            self.meta = json.load(f)
        bin_path = os.path.join(data_path, "train.bin")
        self.data = np.memmap(bin_path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len
        self.n_tokens = len(self.data)
        self.bytes_per_token = self.meta["compression_ratio"]

    def get_batch(self, batch_size: int, device: torch.device):
        ix = torch.randint(0, self.n_tokens - self.seq_len - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(self.data[i : i + self.seq_len].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1 : i + 1 + self.seq_len].astype(np.int64)) for i in ix])
        return x.to(device), y.to(device)


class MemmapValDataset:
    def __init__(self, data_path: str, seq_len: int):
        meta_path = os.path.join(data_path, "val_meta.json")
        bin_path = os.path.join(data_path, "val.bin")
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.data = np.memmap(bin_path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len
        self.n_tokens = len(self.data)
        self.bytes_per_token = self.meta["compression_ratio"]

    def get_batch(self, batch_size: int, device: torch.device):
        ix = torch.randint(0, self.n_tokens - self.seq_len - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(self.data[i : i + self.seq_len].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1 : i + 1 + self.seq_len].astype(np.int64)) for i in ix])
        return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------
def get_lr(step: int, warmup: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / (max_steps - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------
def save_checkpoint(model, optimizer, step, best_val_loss, args, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "args": vars(args),
    }, path)


def load_checkpoint(path, model, optimizer=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("step", 0), ckpt.get("best_val_loss", float("inf"))


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, val_dataset, cfg, device, n_batches=20):
    model.eval()
    total_loss = 0.0
    for _ in range(n_batches):
        x, y = val_dataset.get_batch(cfg["training"]["micro_batch_size"], device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total_loss += loss.item()
    model.train()
    avg_loss = total_loss / n_batches
    bpb = avg_loss * val_dataset.bytes_per_token / math.log(2)  # bits per byte... wait
    # bits_per_byte = nats_per_token / bytes_per_token / ln(2)... 
    # Actually: loss is nats/token, bpb = loss / (bytes_per_token * ln(2))... no.
    # loss (CE) = nats per token
    # bits per token = loss / ln(2)
    # bits per byte = bits_per_token / bytes_per_token = loss / (ln(2) * bytes_per_token)
    bpb = avg_loss / (math.log(2) * val_dataset.bytes_per_token)
    return avg_loss, bpb


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--vocab_size", type=int, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--tb_dir", type=str, default=None, help="TensorBoard log dir (default: output_dir/tb)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg["training"]

    # Data
    train_ds = MemmapDataset(args.data_path, cfg["data"]["seq_len"])
    val_ds = MemmapValDataset(args.data_path, cfg["data"]["seq_len"])

    # Compute max_steps from target bytes
    tokens_per_step = tcfg["micro_batch_size"] * cfg["data"]["seq_len"] * tcfg["grad_accum_steps"]
    bytes_per_step = tokens_per_step * train_ds.bytes_per_token
    max_steps = int(tcfg["target_bytes"] / bytes_per_step)
    print(f"V={args.vocab_size}  c(V)={train_ds.bytes_per_token:.3f}")
    print(f"tokens/step={tokens_per_step:,}  bytes/step={bytes_per_step:,.0f}")
    print(f"max_steps={max_steps:,}  (for {tcfg['target_bytes']/1e9:.0f}B bytes)")

    # Model
    model = build_model_from_yaml(cfg, args.vocab_size).to(device)
    counts = model.param_counts()
    print(f"Parameters: total={counts['total']/1e6:.1f}M  "
          f"vocab={counts['vocab']/1e6:.1f}M  non-vocab={counts['non_vocab']/1e6:.1f}M")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg["lr"],
        betas=(tcfg["beta1"], tcfg["beta2"]),
        weight_decay=tcfg["weight_decay"],
    )

    # Resume
    start_step = 0
    best_val_loss = float("inf")
    if args.resume:
        start_step, best_val_loss = load_checkpoint(args.resume, model, optimizer)
        print(f"Resumed from step {start_step}")

    # TensorBoard
    tb_dir = args.tb_dir or os.path.join(args.output_dir, "tb")
    writer = SummaryWriter(log_dir=tb_dir)

    # Compile if available
    if hasattr(torch, "compile"):
        print("Compiling model with torch.compile ...")
        model = torch.compile(model)

    model.train()
    os.makedirs(args.output_dir, exist_ok=True)

    # Save run config
    run_meta = {
        "vocab_size": args.vocab_size,
        "seed": args.seed,
        "max_steps": max_steps,
        "tokens_per_step": tokens_per_step,
        "bytes_per_step": bytes_per_step,
        "param_counts": counts,
        "config": cfg,
    }
    with open(os.path.join(args.output_dir, "run_meta.json"), "w") as f:
        json.dump(run_meta, f, indent=2)

    # --- Training loop ---
    t0 = time.time()
    total_tokens_processed = start_step * tokens_per_step
    total_bytes_processed = start_step * bytes_per_step

    for step in range(start_step, max_steps):
        lr = get_lr(step, tcfg["warmup_steps"], max_steps, tcfg["lr"], tcfg["min_lr"])
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for micro in range(tcfg["grad_accum_steps"]):
            x, y = train_ds.get_batch(tcfg["micro_batch_size"], device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
                loss = loss / tcfg["grad_accum_steps"]
            loss.backward()
            accum_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()

        total_tokens_processed += tokens_per_step
        total_bytes_processed += bytes_per_step

        # --- Logging ---
        if (step + 1) % tcfg["log_interval"] == 0:
            dt = time.time() - t0
            tokens_sec = tokens_per_step * tcfg["log_interval"] / dt
            bytes_sec = bytes_per_step * tcfg["log_interval"] / dt
            bpb = accum_loss / (math.log(2) * train_ds.bytes_per_token)

            print(f"step {step+1:>6d}/{max_steps} | loss {accum_loss:.4f} | bpb {bpb:.4f} | "
                  f"lr {lr:.2e} | gnorm {grad_norm:.2f} | "
                  f"tok/s {tokens_sec:.0f} | bytes/s {bytes_sec:.0f} | "
                  f"bytes {total_bytes_processed/1e9:.1f}G")

            writer.add_scalar("train/loss", accum_loss, step + 1)
            writer.add_scalar("train/bits_per_byte", bpb, step + 1)
            writer.add_scalar("train/lr", lr, step + 1)
            writer.add_scalar("train/grad_norm", grad_norm, step + 1)
            writer.add_scalar("train/tokens_per_sec", tokens_sec, step + 1)
            writer.add_scalar("train/bytes_per_sec", bytes_sec, step + 1)
            writer.add_scalar("train/total_bytes", total_bytes_processed, step + 1)
            writer.add_scalar("train/total_tokens", total_tokens_processed, step + 1)
            t0 = time.time()

        # --- Eval ---
        if (step + 1) % tcfg["eval_interval"] == 0:
            val_loss, val_bpb = evaluate(model, val_ds, cfg, device)
            print(f"  [eval] step {step+1} val_loss={val_loss:.4f} val_bpb={val_bpb:.4f}")
            writer.add_scalar("val/loss", val_loss, step + 1)
            writer.add_scalar("val/bits_per_byte", val_bpb, step + 1)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, step + 1, best_val_loss, args,
                                os.path.join(args.output_dir, "best.pt"))

        # --- Save ---
        if (step + 1) % tcfg["save_interval"] == 0:
            save_checkpoint(model, optimizer, step + 1, best_val_loss, args,
                            os.path.join(args.output_dir, f"step_{step+1}.pt"))

    # Final save
    save_checkpoint(model, optimizer, max_steps, best_val_loss, args,
                    os.path.join(args.output_dir, "final.pt"))
    writer.close()
    print(f"Training complete. Total bytes: {total_bytes_processed/1e9:.1f}G")


if __name__ == "__main__":
    main()
