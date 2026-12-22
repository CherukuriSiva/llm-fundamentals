"""A very small decoder-only Transformer (GPT-style) language model.

Data flow for one batch of token IDs, shape (B, T):

    token IDs (B, T)
      -> token embedding + position embedding   (B, T, C)
      -> N x TransformerBlock                   (B, T, C)
           x = x + CausalSelfAttention(LayerNorm(x))
           x = x + FeedForward(LayerNorm(x))
      -> final LayerNorm                        (B, T, C)
      -> linear output projection ("LM head")   (B, T, vocab_size)  = logits

B = batch size, T = number of tokens, C = embedding_dim.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.tokenizer import WordTokenizer


@dataclass
class ModelConfig:
    vocab_size: int
    embedding_dim: int = 32
    num_heads: int = 4
    num_layers: int = 2
    context_length: int = 32
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention written with basic tensor operations."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.embedding_dim % config.num_heads == 0
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        c = config.embedding_dim
        self.query = nn.Linear(c, c)  # "what am I looking for?"
        self.key = nn.Linear(c, c)  # "what do I contain?"
        self.value = nn.Linear(c, c)  # "what do I share if someone attends to me?"
        self.out_proj = nn.Linear(c, c)  # mixes the heads back together
        self.dropout = nn.Dropout(config.dropout)
        # Lower-triangular matrix of True values: token i may look at tokens 0..i only.
        mask = torch.tril(torch.ones(config.context_length, config.context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)
        self.last_attention: torch.Tensor | None = None  # kept for visualisation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Project, then split C into (num_heads, head_dim): (B, T, C) -> (B, H, T, hd)
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.query(x))
        k = split_heads(self.key(x))
        v = split_heads(self.value(x))

        # Attention scores: dot product of every query with every key -> (B, H, T, T).
        # Divide by sqrt(head_dim) so scores don't grow with vector size
        # (large scores make softmax saturate and gradients vanish).
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        # Causal mask: future positions get -inf, which softmax turns into 0.
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))

        weights = F.softmax(scores, dim=-1)  # each row sums to 1
        self.last_attention = weights.detach()
        weights = self.dropout(weights)

        # Weighted sum of value vectors, then merge heads: (B, H, T, hd) -> (B, T, C)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    """Applied to each token independently: expand, non-linearity, compress."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        c = config.embedding_dim
        self.net = nn.Sequential(
            nn.Linear(c, 4 * c),
            nn.GELU(),
            nn.Linear(4 * c, c),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm block: LayerNorm -> sublayer -> add back (residual connection)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.embedding_dim)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))  # tokens exchange information
        x = x + self.feed_forward(self.norm2(x))  # each token "thinks" on its own
        return x


class MiniGPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids: (B, T) integers -> logits: (B, T, vocab_size)."""
        B, T = token_ids.shape
        if T > self.config.context_length:
            raise ValueError(f"Sequence length {T} exceeds context_length {self.config.context_length}")
        positions = torch.arange(T, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: MiniGPT, tokenizer: WordTokenizer, extra: dict | None = None) -> None:
    """Save weights + config + vocabulary in one file, and the vocabulary as JSON next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "vocab": tokenizer.id_to_token,
            "extra": extra or {},
        },
        path,
    )
    tokenizer.save(path.with_name(path.stem + "_vocab.json"))


def load_checkpoint(path: str | Path) -> tuple[MiniGPT, WordTokenizer]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = MiniGPT(ModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, WordTokenizer(checkpoint["vocab"])
