"""Example 3: Embeddings, turning token IDs into vectors.

A token ID is just a label: 'India' = 8 says nothing about India. An
embedding layer is a lookup table that maps each ID to a vector of numbers
that training can adjust, so similar tokens can end up with similar vectors.

Run: python examples/03_embeddings.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

DIAGRAMS = Path(__file__).resolve().parent.parent / "diagrams"
torch.manual_seed(42)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


vocab = ["<pad>", "<unk>", "<bos>", "<eos>", "Delhi", "India", "New", "The", "capital", "is", "of"]
token_to_id = {t: i for i, t in enumerate(vocab)}
embedding_dim = 8  # real LLMs use thousands of dimensions (e.g. 4096)

# ---------------------------------------------------------------------------
section("1. Create an embedding layer")
embedding = nn.Embedding(num_embeddings=len(vocab), embedding_dim=embedding_dim)
print(f"nn.Embedding({len(vocab)}, {embedding_dim})")
print(f"Embedding matrix shape: {tuple(embedding.weight.shape)}  (vocab_size x embedding_dim)")
params = sum(p.numel() for p in embedding.parameters())
print(f"Trainable parameters  : {len(vocab)} x {embedding_dim} = {params}")

# ---------------------------------------------------------------------------
section("2. Look up one token")
token = "India"
token_id = torch.tensor([token_to_id[token]])
vector = embedding(token_id)
print(f"Token        : {token}")
print(f"Token ID     : {token_id.item()}")
print(f"Vector shape : {tuple(vector.shape)}")
print(f"Vector       : {vector.detach().numpy().round(3)}")
# The lookup is literally "take row number token_id of the matrix":
assert torch.equal(vector[0], embedding.weight[token_id.item()])
print(f"Same as row {token_id.item()} of the embedding matrix: True")

# ---------------------------------------------------------------------------
section("3. The full embedding matrix (one row per token)")
torch.set_printoptions(precision=3, sci_mode=False)
for i, tok in enumerate(vocab):
    print(f"  {i:2d} {tok:8} {embedding.weight[i].detach().numpy().round(2)}")

# ---------------------------------------------------------------------------
section("4. A whole sentence")
sentence = "The capital of India is New Delhi"
ids = torch.tensor([token_to_id[w] for w in sentence.split()])
vectors = embedding(ids)
print(f"Token IDs shape : {tuple(ids.shape)}        (7 tokens)")
print(f"Embedded shape  : {tuple(vectors.shape)}     (7 tokens x {embedding_dim} numbers each)")

# ---------------------------------------------------------------------------
section("5. Why IDs alone do not carry meaning")
print("IDs are arbitrary: 'India'=5 and 'New'=6 are numerically close,")
print("but that says nothing about their meaning. Sorting the vocabulary")
print("differently would change every ID without changing any word.")

section("6. Random embeddings have no learned meaning yet")


def similarity(a: str, b: str) -> float:
    # Cosine similarity: 1 = same direction, 0 = unrelated, -1 = opposite.
    va, vb = embedding.weight[token_to_id[a]], embedding.weight[token_to_id[b]]
    return F.cosine_similarity(va, vb, dim=0).item()


for a, b in [("India", "Delhi"), ("India", "of"), ("New", "Delhi"), ("capital", "is")]:
    print(f"  cosine_similarity({a!r}, {b!r}) = {similarity(a, b):+.3f}")
print("""
These numbers are RANDOM. 'India' is not closer to 'Delhi' than to 'of'
because nothing has been learned yet. During training, gradients nudge the
vectors so that tokens used in similar contexts get similar vectors.""")

# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6.5), dpi=150)
im = ax.imshow(embedding.weight.detach().numpy(), cmap="coolwarm", aspect="auto", vmin=-2.5, vmax=2.5)
ax.set_yticks(range(len(vocab)), [f"{i}: {t}" for i, t in enumerate(vocab)], fontsize=12)
ax.set_xticks(range(embedding_dim), [f"d{i}" for i in range(embedding_dim)], fontsize=12)
ax.set_title("Embedding matrix (random init): token ID -> row -> vector", fontsize=16)
ax.set_xlabel("embedding dimension", fontsize=13)
fig.colorbar(im, ax=ax)
fig.tight_layout()
out = DIAGRAMS / "03_embedding_matrix.png"
fig.savefig(out)
print(f"Saved chart: {out}")
