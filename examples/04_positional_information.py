"""Example 4: Positional information, why word order matters.

"Dog bites man" and "Man bites dog" use the same three words. If a model
only looks at WHICH tokens are present, it cannot tell them apart. Adding a
position embedding to each token embedding fixes that.

Run: python examples/04_positional_information.py
"""

import torch
import torch.nn as nn

torch.manual_seed(42)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


vocab = ["dog", "bites", "man"]
token_to_id = {t: i for i, t in enumerate(vocab)}
embedding_dim = 4
token_embedding = nn.Embedding(len(vocab), embedding_dim)

sentence_a = "Dog bites man"
sentence_b = "Man bites dog"


def ids_of(sentence: str) -> torch.Tensor:
    return torch.tensor([token_to_id[w.lower()] for w in sentence.split()])


ids_a, ids_b = ids_of(sentence_a), ids_of(sentence_b)
print(f"{sentence_a!r} -> IDs {ids_a.tolist()}")
print(f"{sentence_b!r} -> IDs {ids_b.tolist()}")

# ---------------------------------------------------------------------------
section("1. Without position: an order-blind model sees identical inputs")
tok_a = token_embedding(ids_a)  # (3, 4): one row per token
tok_b = token_embedding(ids_b)
print("Sentence B's rows are just sentence A's rows in a different order.")


def order_blind_summary(x: torch.Tensor) -> torch.Tensor:
    """Process each token on its own (tanh), then add the results together.
    Addition does not care about order (a + b + c == c + b + a), so this is a
    simple stand-in for any order-blind computation. Self-attention without
    position information is also order-blind in this sense."""
    return torch.tanh(x).sum(dim=0)


summary_a, summary_b = order_blind_summary(tok_a), order_blind_summary(tok_b)
print(f"summary A: {summary_a.detach().numpy().round(3)}")
print(f"summary B: {summary_b.detach().numpy().round(3)}")
print(f"Identical? {torch.allclose(summary_a, summary_b)}  <- the model cannot tell who bit whom")

# ---------------------------------------------------------------------------
section("2. Learned positional embeddings")
context_length = 3
position_embedding = nn.Embedding(context_length, embedding_dim)  # one vector per position 0, 1, 2
positions = torch.arange(3)
print("Position vectors:")
for p in positions.tolist():
    print(f"  position {p}: {position_embedding.weight[p].detach().numpy().round(3)}")

# Combine by ADDING: each token vector now also encodes "where am I?"
x_a = tok_a + position_embedding(positions)
x_b = tok_b + position_embedding(positions)
print("\nInput to the Transformer = token embedding + position embedding")
for word, t, p, x in zip(sentence_a.split(), tok_a, position_embedding(positions), x_a):
    print(f"  {word:6} token {t.detach().numpy().round(2)} + pos {p.detach().numpy().round(2)} = {x.detach().numpy().round(2)}")

section("3. With position: the two sentences now differ")
summary_a, summary_b = order_blind_summary(x_a), order_blind_summary(x_b)
print(f"summary A: {summary_a.detach().numpy().round(3)}")
print(f"summary B: {summary_b.detach().numpy().round(3)}")
print(f"Identical? {torch.allclose(summary_a, summary_b)}  <- now the order changes the result")
print(f"'dog' as subject (pos 0): {x_a[0].detach().numpy().round(3)}")
print(f"'dog' as object  (pos 2): {x_b[2].detach().numpy().round(3)}")
print("Same word, different vector, because its position differs.")

# ---------------------------------------------------------------------------
section("4. How real LLMs do it")
print("""- Learned absolute position embeddings (as above): GPT-2 style.
- Sinusoidal encodings: fixed sine/cosine waves (original 2017 Transformer).
- RoPE (Rotary Position Embedding): rotates query and key vectors by an
  angle that depends on position, so attention scores depend on the
  RELATIVE distance between tokens. Used by many modern LLMs (e.g. Llama).
The goal is always the same: let the model know the order of tokens.""")
