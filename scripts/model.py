"""LLaMA-style decoder-only Transformer.

Features: RMSNorm, SwiGLU FFN, Rotary Position Embedding (RoPE).
Non-vocabulary parameters are fixed regardless of vocab_size.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    n_layers: int = 24
    hidden_dim: int = 2048
    n_heads: int = 16
    ffn_dim: int = 5632
    max_seq_len: int = 2048
    tie_embeddings: bool = False
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_freqs(dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, freqs)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """x: (B, n_heads, S, head_dim)"""
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    cos = cos[:x.shape[2]].unsqueeze(0).unsqueeze(0)  # (1, 1, S, d2)
    sin = sin[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.hidden_dim // cfg.n_heads
        self.wq = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.wk = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.wv = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.wo = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def forward(self, x, cos, sin):
        B, S, _ = x.shape
        q = self.wq(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, S, -1)
        return self.dropout(self.wo(out))


class SwiGLUFFN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.hidden_dim, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.hidden_dim, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.hidden_dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_dim)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.hidden_dim)
        self.ffn = SwiGLUFFN(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class LLaMAModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.hidden_dim)
        self.output = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.output.weight = self.tok_emb.weight

        rope_cos, rope_sin = precompute_rope_freqs(
            cfg.hidden_dim // cfg.n_heads, cfg.max_seq_len
        )
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
        # Scale residual projections
        for layer in self.layers:
            nn.init.normal_(layer.attn.wo.weight, mean=0.0,
                            std=std / math.sqrt(2 * self.cfg.n_layers))
            nn.init.normal_(layer.ffn.w_down.weight, mean=0.0,
                            std=std / math.sqrt(2 * self.cfg.n_layers))

    def forward(self, input_ids, targets=None):
        """
        input_ids: (B, S)  token ids
        targets:   (B, S)  next-token labels, or None
        Returns: (logits, loss) where loss is None if targets is None
        """
        x = self.tok_emb(input_ids)

        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)

        x = self.norm(x)
        logits = self.output(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    def param_counts(self):
        """Return parameter breakdown: vocab vs non-vocab."""
        vocab_params = sum(p.numel() for p in [self.tok_emb.weight, self.output.weight])
        if self.cfg.tie_embeddings:
            vocab_params = self.tok_emb.weight.numel()
        total = sum(p.numel() for p in self.parameters())
        non_vocab = total - vocab_params
        return {"total": total, "vocab": vocab_params, "non_vocab": non_vocab}


def build_model_from_yaml(config_dict: dict, vocab_size: int) -> LLaMAModel:
    mcfg = config_dict["model"]
    cfg = ModelConfig(
        vocab_size=vocab_size,
        n_layers=mcfg["n_layers"],
        hidden_dim=mcfg["hidden_dim"],
        n_heads=mcfg["n_heads"],
        ffn_dim=mcfg["ffn_dim"],
        max_seq_len=mcfg["max_seq_len"],
        tie_embeddings=mcfg.get("tie_embeddings", False),
    )
    return LLaMAModel(cfg)
