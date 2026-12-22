"""Example 7: A tiny decoder-only Transformer, with shapes printed at each step.

This is the same architecture as mini_llm/model.py, rewritten here with
print statements so you can watch a batch flow through it.

Run: python examples/07_transformer.py
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

VERBOSE = True


def show(label: str, t: torch.Tensor, indent: int = 0) -> None:
    if VERBOSE:
        print(f"{' ' * indent}{label:<44} {str(tuple(t.shape)):>14}")


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, context_length: int) -> None:
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)  # Q, K and V computed in one matrix multiply
        self.out_proj = nn.Linear(dim, dim)
        self.register_buffer("mask", torch.tril(torch.ones(context_length, context_length, dtype=torch.bool)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        show("Q, K, V (each)", q, 6)
        # Split into heads: (B, T, C) -> (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        show(f"split into {self.num_heads} heads", q, 6)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))  # hide the future
        weights = F.softmax(scores, dim=-1)
        show("attention weights (per head T x T)", weights, 6)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        show("weighted values, heads merged", out, 6)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.up, self.down = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.up(x))
        show("expand 4x + GELU", h, 6)
        return self.down(h)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, context_length: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = CausalSelfAttention(dim, num_heads, context_length)
        self.feed_forward = FeedForward(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if VERBOSE:
            print("    LayerNorm -> masked self-attention -> + residual")
        x = x + self.attention(self.norm1(x))  # residual: add the input back
        show("after attention + residual", x, 4)
        if VERBOSE:
            print("    LayerNorm -> feed-forward -> + residual")
        x = x + self.feed_forward(self.norm2(x))
        show("after feed-forward + residual", x, 4)
        return x


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 32, num_heads: int = 4, num_layers: int = 2, context_length: int = 32) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.position_embedding = nn.Embedding(context_length, dim)
        self.blocks = nn.ModuleList([TransformerBlock(dim, num_heads, context_length) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size)  # output projection: vector -> score per token

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        show("input token IDs", ids)
        tok = self.token_embedding(ids)
        show("token embeddings", tok)
        pos = self.position_embedding(torch.arange(T))
        show("position embeddings (broadcast over batch)", pos)
        x = tok + pos
        show("token + position", x)
        for i, block in enumerate(self.blocks):
            if VERBOSE:
                print(f"  Transformer block {i + 1}")
            x = block(x)
        x = self.final_norm(x)
        show("final LayerNorm", x)
        logits = self.lm_head(x)
        show("logits (one score per vocab token)", logits)
        return logits


vocab = ["<pad>", "<unk>", "<bos>", "<eos>", "Delhi", "India", "New", "The", "capital", "is", "of"]
token_to_id = {t: i for i, t in enumerate(vocab)}
model = TinyTransformer(len(vocab))

prompt = "The capital of India is"
ids = torch.tensor([[token_to_id[w] for w in prompt.split()]])  # batch of 1
print(f"Prompt: {prompt!r} -> IDs {ids.tolist()}\n")
print(f"{'step':<44} {'shape (B, T, ...)':>14}")
print("-" * 60)
logits = model(ids)

print("\nParameters per component:")
groups = {
    "token embedding": model.token_embedding,
    "position embedding": model.position_embedding,
    "transformer blocks": model.blocks,
    "final LayerNorm": model.final_norm,
    "output projection": model.lm_head,
}
for name, module in groups.items():
    print(f"  {name:20} {sum(p.numel() for p in module.parameters()):7,}")
print(f"  {'TOTAL':20} {sum(p.numel() for p in model.parameters()):7,}")

probs = F.softmax(logits[0, -1], dim=-1)  # the LAST position predicts the next token
top = torch.topk(probs, 3)
print(f"\nNext-token guess after {prompt!r} (untrained, so random):")
for p, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {vocab[i]:8} {p:.3f}")

print("""
What each part does:
  Token embedding     turns each token ID into a vector.
  Position embedding  adds 'where am I in the sentence'.
  Masked attention    lets each token gather information from earlier tokens.
  Feed-forward        processes each token's vector on its own (most parameters live here in big models).
  Residual (x + ...)  keeps the original signal and makes deep networks trainable.
  LayerNorm           rescales vectors to a stable range so training is smooth.
  Output projection   maps the final vector to one score (logit) per vocabulary token.""")
