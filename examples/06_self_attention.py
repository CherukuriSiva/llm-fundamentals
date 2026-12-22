"""Example 6: Self-attention, how tokens gather context from each other.

Sentence: "The dog was hungry so it ate food"

To understand "it", a model needs information from other tokens ("dog").
Self-attention lets every token build a new vector as a weighted mix of
the other tokens' vectors. The weights are computed from the data.

IMPORTANT: the model below is RANDOMLY INITIALISED. Its attention pattern
is meaningless. It does NOT know that "it" refers to "dog". Only a trained
model can learn such patterns. Part 6 shows a hand-written ILLUSTRATIVE
pattern for comparison, clearly labelled as such.

Run: python examples/06_self_attention.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

DIAGRAMS = Path(__file__).resolve().parent.parent / "diagrams"
torch.manual_seed(42)
torch.set_printoptions(precision=2, sci_mode=False, linewidth=120)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def print_matrix(name: str, m: torch.Tensor, labels: list[str]) -> None:
    print(f"\n{name}  (row = token asking, column = token being looked at)")
    print("        " + "".join(f"{t:>8}" for t in labels))
    for label, row in zip(labels, m.tolist()):
        print(f"{label:>8}" + "".join(f"{v:8.2f}" if v != float("-inf") else "    -inf" for v in row))


tokens = "The dog was hungry so it ate food".split()
T, d = len(tokens), 8  # 8 tokens, 8-dimensional vectors (tiny on purpose)

# ---------------------------------------------------------------------------
section("1. Input: one vector per token (embedding + position, random here)")
x = torch.randn(T, d)  # stands in for token embeddings + positional embeddings
print(f"x shape: {tuple(x.shape)}  ({T} tokens x {d} dims)")

# ---------------------------------------------------------------------------
section("2. Query, Key, Value projections")
W_q = nn.Linear(d, d, bias=False)  # Query: what is this token looking for?
W_k = nn.Linear(d, d, bias=False)  # Key  : what does this token offer, as a label?
W_v = nn.Linear(d, d, bias=False)  # Value: what information does it pass along?
Q, K, V = W_q(x), W_k(x), W_v(x)
print(f"Q = x @ W_q -> {tuple(Q.shape)}")
print(f"K = x @ W_k -> {tuple(K.shape)}")
print(f"V = x @ W_v -> {tuple(V.shape)}")
print("Analogy: a library search. The query is your search, the keys are the")
print("book labels, the values are the books' contents.")

# ---------------------------------------------------------------------------
section("3. Attention scores = Q @ K^T, scaled by sqrt(d)")
scores = Q @ K.T  # (T, T): score[i, j] = dot(query_i, key_j)
scaled = scores / math.sqrt(d)  # keeps values in a range where softmax works well
print(f"scores shape: {tuple(scores.shape)}  (every token vs every token)")
print_matrix("Scaled scores", scaled.detach(), tokens)

# ---------------------------------------------------------------------------
section("4. Softmax turns each row into weights that sum to 1")
weights_full = F.softmax(scaled, dim=-1)
print_matrix("Attention weights (no mask)", weights_full.detach(), tokens)
print(f"\nRow sums: {weights_full.sum(dim=-1).detach()}")

# ---------------------------------------------------------------------------
section("5. Causal mask: a language model must not look at future tokens")
# When predicting the next word we cannot peek ahead, so token i may only
# attend to tokens 0..i. tril = lower triangle of ones.
mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
masked_scores = scaled.masked_fill(~mask, float("-inf"))  # -inf -> softmax gives exactly 0
print_matrix("Masked scores", masked_scores.detach(), tokens)
attention = F.softmax(masked_scores, dim=-1)
print_matrix("Causal attention weights", attention.detach(), tokens)

output = attention @ V  # weighted sum of value vectors
print(f"\nOutput = weights @ V -> {tuple(output.shape)}: each token now carries a mix of")
print("information from itself and the tokens before it.")
it = tokens.index("it")
print(f"'it' row: {', '.join(f'{t}={w:.2f}' for t, w in zip(tokens, attention[it].tolist()) if w > 0)}")
print("These weights come from RANDOM projections. They do not mean anything yet.")

# ---------------------------------------------------------------------------
section("Same result with PyTorch's built-in attention")
builtin = F.scaled_dot_product_attention(Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0), is_causal=True)[0]
print(f"F.scaled_dot_product_attention(..., is_causal=True) matches manual result: "
      f"{torch.allclose(builtin, output, atol=1e-6)}")
print("nn.MultiheadAttention wraps the same idea, running several 'heads' in")
print("parallel so different heads can learn to track different relationships.")

# ---------------------------------------------------------------------------
section("6. Illustrative vs computed attention")
# Hand-written numbers, NOT computed by any model. They show what a TRAINED
# model's head *might* learn for "it" (attending mostly to "dog").
illustrative = torch.zeros(T, T)
for i in range(T):
    illustrative[i, : i + 1] = 1.0 / (i + 1)  # default: spread evenly over the past
illustrative[it] = torch.tensor([0.03, 0.70, 0.03, 0.10, 0.04, 0.10, 0.0, 0.0])
print_matrix("ILLUSTRATIVE weights (hand-written)", illustrative, tokens)

fig, axes = plt.subplots(1, 2, figsize=(17, 7.5), dpi=150)
panels = [
    (attention.detach(), "COMPUTED: random untrained weights\n(no meaning yet)"),
    (illustrative, "ILLUSTRATIVE: hand-written example\n(what a trained head might learn)"),
]
for ax, (matrix, title) in zip(axes, panels):
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(T), tokens, rotation=45, fontsize=13)
    ax.set_yticks(range(T), tokens, fontsize=13)
    ax.set_xlabel("attends to (key)", fontsize=13)
    ax.set_title(title, fontsize=15)
    for i in range(T):
        for j in range(T):
            v = float(matrix[i, j])
            if j <= i:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10, color="white" if v > 0.5 else "black")
axes[0].set_ylabel("token (query)", fontsize=13)
fig.suptitle("Causal self-attention: 'The dog was hungry so it ate food'", fontsize=18)
fig.colorbar(im, ax=axes, shrink=0.8)
out = DIAGRAMS / "06_attention_heatmap.png"
fig.savefig(out, bbox_inches="tight")
print(f"\nSaved chart: {out}")
