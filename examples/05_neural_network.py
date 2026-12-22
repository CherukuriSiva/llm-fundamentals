"""Example 5: A tiny neural network that predicts the next token.

    token ID -> nn.Embedding -> nn.Linear -> ReLU -> nn.Linear -> scores for every token

Each nn.Linear computes  output = input @ weight.T + bias : the same
"weight * x + bias" from example 1, done for many numbers at once.

Run: python examples/05_neural_network.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
torch.set_printoptions(precision=3, sci_mode=False)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


vocab = ["<pad>", "<unk>", "<bos>", "<eos>", "Delhi", "India", "New", "The", "capital", "is", "of"]
token_to_id = {t: i for i, t in enumerate(vocab)}


class TinyNextTokenNet(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 4, hidden_dim: int = 6) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)  # ID -> vector
        self.hidden = nn.Linear(embedding_dim, hidden_dim)  # weights + biases
        self.output = nn.Linear(hidden_dim, vocab_size)  # one score per vocab token

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(token_ids)
        x = F.relu(self.hidden(x))  # activation: adds non-linearity
        return self.output(x)  # logits (raw scores)


model = TinyNextTokenNet(len(vocab))

# ---------------------------------------------------------------------------
section("1. Architecture and parameter count")
print(model)
total = 0
for name, p in model.named_parameters():
    print(f"  {name:16} shape {str(tuple(p.shape)):10} -> {p.numel():3d} parameters")
    total += p.numel()
print(f"  total: {total} trainable parameters")
print("""  embedding: 11 tokens x 4 dims              = 44
  hidden   : 4 inputs x 6 outputs + 6 biases  = 30
  output   : 6 inputs x 11 outputs + 11 biases = 77""")

# ---------------------------------------------------------------------------
section("2. Forward propagation, step by step (input token: 'is')")
token_id = torch.tensor([token_to_id["is"]])
print(f"Input token ID : {token_id.tolist()}   shape {tuple(token_id.shape)}")

x = model.embedding(token_id)
print(f"\n[Embedding]  shape {tuple(x.shape)}\n  {x.detach()}")

print(f"\n[Hidden layer weights] shape {tuple(model.hidden.weight.shape)}\n{model.hidden.weight.detach()}")
print(f"[Hidden layer biases]  shape {tuple(model.hidden.bias.shape)}\n  {model.hidden.bias.detach()}")
z = model.hidden(x)
manual_z = x @ model.hidden.weight.T + model.hidden.bias  # the actual maths
assert torch.allclose(z, manual_z)
print(f"\n[Linear: x @ W.T + b] shape {tuple(z.shape)}\n  {z.detach()}")

h = F.relu(z)
print(f"\n[ReLU: max(0, value)] shape {tuple(h.shape)}\n  {h.detach()}   <- negatives became 0")

logits = model.output(h)
print(f"\n[Output layer -> logits] shape {tuple(logits.shape)} (one score per vocabulary token)")
for tok, score in zip(vocab, logits[0].tolist()):
    print(f"  {tok:8} {score:+.3f}")

probs = F.softmax(logits, dim=-1)[0]
best = int(probs.argmax())
print(f"\nPrediction after 'is': {vocab[best]!r} (p = {probs[best]:.3f})")
print("The network is UNTRAINED, so this prediction is random. Training (examples")
print("9-12) adjusts the weights so the correct next token gets the highest score.")

# ---------------------------------------------------------------------------
section("3. Why activation functions?")
sample = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
print(f"input   : {sample}")
print(f"ReLU    : {F.relu(sample)}")
print(f"GELU    : {F.gelu(sample)}   (smooth ReLU used in GPT-style models)")
print(f"sigmoid : {torch.sigmoid(sample)}")
print("""Without an activation, Linear(Linear(x)) is still just one linear function,
so stacking layers would add no power. The non-linearity between layers is
what lets a network learn complex patterns.""")
