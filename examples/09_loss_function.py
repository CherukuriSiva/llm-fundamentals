"""Example 9: Cross-entropy loss, measuring how wrong a prediction is.

    Loss = -log(probability the model gave to the CORRECT token)

Run: python examples/09_loss_function.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

DIAGRAMS = Path(__file__).resolve().parent.parent / "diagrams"


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


tokens = ["New", "Cairo", "Paris", "Tokyo"]

# ---------------------------------------------------------------------------
section("1. A wrong prediction: the model prefers Cairo, the answer is New")
logits = torch.tensor([1.0, 4.0, 0.5, 0.0])  # Cairo has the highest score
target = torch.tensor(tokens.index("New"))
probs = F.softmax(logits, dim=-1)
for t, l, p in zip(tokens, logits.tolist(), probs.tolist()):
    print(f"  {t:6} logit {l:+.1f}  probability {p:.3f}")
print(f"Model predicts: {tokens[int(probs.argmax())]!r}; correct token: 'New'")

manual = -torch.log(probs[target])
builtin = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))  # takes LOGITS, applies softmax itself
print(f"\nManual loss  = -log(p(New)) = -log({probs[target]:.3f}) = {manual:.4f}")
print(f"F.cross_entropy(logits, target)              = {builtin:.4f}")
assert torch.allclose(manual, builtin)

# ---------------------------------------------------------------------------
section("2. Higher probability on the correct token -> lower loss")
print(f"  {'p(correct)':>10}   {'loss = -ln(p)':>13}")
for p in (0.10, 0.50, 0.90, 0.99):
    print(f"  {p:10.0%}   {-math.log(p):13.4f}")
print("""
-log(p) is 0 when p = 1 (perfect) and grows towards infinity as p -> 0.
Confident wrong answers are punished hard: p = 0.01 gives loss 4.6.
Training minimises this loss, which pushes probability onto the correct
token. Only the correct token's probability enters the formula, but
because softmax probabilities sum to 1, raising it lowers the others.

A uniform guess over V tokens has loss ln(V). Over these 4 tokens that is
ln(4) = 1.386: a useful baseline for an untrained model.""")

# ---------------------------------------------------------------------------
ps = torch.linspace(0.005, 1.0, 400)
fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
ax.plot(ps, -torch.log(ps), color="#2a6fdb", linewidth=3)
for p in (0.10, 0.50, 0.90, 0.99):
    ax.scatter([p], [-math.log(p)], s=90, color="#d9534f", zorder=3)
    ax.annotate(f"p={p:.0%}\nloss={-math.log(p):.2f}", (p, -math.log(p)), xytext=(8, 12), textcoords="offset points", fontsize=13)
ax.set_title("Cross-entropy: loss = -log(p(correct token))", fontsize=17)
ax.set_xlabel("probability assigned to the correct token", fontsize=14)
ax.set_ylabel("loss", fontsize=14)
ax.set_ylim(0, 5.5)
ax.tick_params(labelsize=12)
ax.grid(alpha=0.3)
fig.tight_layout()
out = DIAGRAMS / "09_cross_entropy_loss.png"
fig.savefig(out)
print(f"\nSaved chart: {out}")
