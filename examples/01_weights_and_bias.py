"""Example 1: Weights and bias, the smallest possible "model".

    fare = weight * distance + bias

Part 1 uses known values. Part 2 lets PyTorch LEARN weight and bias from
historical taxi rides using gradient descent.

Run: python examples/01_weights_and_bias.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import torch

DIAGRAMS = Path(__file__).resolve().parent.parent / "diagrams"
torch.manual_seed(42)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
section("Part 1: A linear function with known weight and bias")
weight = 2.0  # price per km: how strongly the input affects the output
bias = 5.0  # base fare: the output when the input is 0
distance = 10.0
fare = weight * distance + bias  # 2 * 10 + 5 = 25
print(f"weight = {weight}, bias = {bias}, distance = {distance}")
print(f"fare = weight * distance + bias = {weight} * {distance} + {bias} = {fare}")
assert fare == 25.0

# ---------------------------------------------------------------------------
section("Part 2: Learning weight and bias from historical data")
# Historical rides. The hidden "true" rule is fare = 2 * distance + 5,
# plus a little random noise, as real data never fits a rule perfectly.
distances = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
fares = 2.0 * distances + 5.0 + torch.randn(10) * 0.3
for d, f in zip(distances.tolist(), fares.tolist()):
    print(f"  ride: {d:4.1f} km -> fare {f:6.2f}")

# Start from wrong guesses. requires_grad=True tells PyTorch to track
# how the loss depends on these numbers so it can compute gradients.
w = torch.tensor(0.5, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
initial_w, initial_b = w.item(), b.item()
print(f"\nInitial guess: weight = {initial_w:.4f}, bias = {initial_b:.4f}")

optimizer = torch.optim.SGD([w, b], lr=0.02)
losses: list[float] = []
for epoch in range(1, 2001):
    predictions = w * distances + b  # forward pass for all rides at once
    # Mean squared error: average of (prediction - actual)^2.
    loss = ((predictions - fares) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()  # d(loss)/dw and d(loss)/db
    optimizer.step()  # w = w - lr * grad, b = b - lr * grad
    losses.append(loss.item())
    if epoch in (1, 10, 100, 500, 1000, 2000):
        print(f"  epoch {epoch:5d}: loss = {loss.item():8.4f}, weight = {w.item():.4f}, bias = {b.item():.4f}")

print(f"\nFinal learned:  weight = {w.item():.4f}, bias = {b.item():.4f}")
print("True rule:      weight = 2.0000, bias = 5.0000  (small difference = noise in data)")
print(f"Prediction for 10 km: {w.item() * 10 + b.item():.2f} (expected about 25)")

# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=150)
xs = torch.linspace(0, 11, 50)
ax1.scatter(distances, fares, s=70, color="#222", label="historical rides", zorder=3)
ax1.plot(xs, initial_w * xs + initial_b, "--", color="#d9534f", linewidth=2.5,
         label=f"initial guess: {initial_w:.1f}x + {initial_b:.1f}")
ax1.plot(xs, w.item() * xs + b.item(), color="#2a6fdb", linewidth=3,
         label=f"learned: {w.item():.2f}x + {b.item():.2f}")
ax1.set_title("fare = weight x distance + bias", fontsize=16)
ax1.set_xlabel("distance (km)", fontsize=13)
ax1.set_ylabel("fare", fontsize=13)
ax1.legend(fontsize=12)
ax1.grid(alpha=0.3)
ax2.plot(losses, color="#2a6fdb", linewidth=2.5)
ax2.set_yscale("log")
ax2.set_title("Loss during gradient descent", fontsize=16)
ax2.set_xlabel("epoch", fontsize=13)
ax2.set_ylabel("mean squared error (log scale)", fontsize=13)
ax2.grid(alpha=0.3)
fig.tight_layout()
out = DIAGRAMS / "01_weights_and_bias.png"
fig.savefig(out)
print(f"\nSaved chart: {out}")
