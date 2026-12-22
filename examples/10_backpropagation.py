"""Example 10: Backpropagation computes gradients. It does NOT change parameters.

Model: fare = weight * distance + bias
One ride: 10 km, real fare 25. Current (wrong) parameters: weight 1.5, bias 2.

Run: python examples/10_backpropagation.py
"""

import torch


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


distance, actual_fare = torch.tensor(10.0), torch.tensor(25.0)
weight = torch.tensor(1.5, requires_grad=True)  # track gradients for these
bias = torch.tensor(2.0, requires_grad=True)

# ---------------------------------------------------------------------------
section("1. Forward pass")
prediction = weight * distance + bias  # 1.5 * 10 + 2 = 17
loss = (prediction - actual_fare) ** 2  # squared error: (17 - 25)^2 = 64
print(f"prediction = {weight.item()} * {distance.item()} + {bias.item()} = {prediction.item()}")
print(f"loss = (prediction - actual)^2 = ({prediction.item()} - {actual_fare.item()})^2 = {loss.item()}")
print(f"Before backward: weight.grad = {weight.grad}, bias.grad = {bias.grad}")

# ---------------------------------------------------------------------------
section("2. loss.backward()")
loss.backward()  # walks the computation graph backwards, applying the chain rule
print(f"weight.grad = {weight.grad.item()}")
print(f"bias.grad   = {bias.grad.item()}")

print("""
By hand, using the chain rule:
  loss = (w*x + b - y)^2
  d(loss)/dw = 2 * (w*x + b - y) * x = 2 * (17 - 25) * 10 = -160
  d(loss)/db = 2 * (w*x + b - y) * 1 = 2 * (17 - 25)      = -16""")
assert weight.grad.item() == -160.0 and bias.grad.item() == -16.0

# ---------------------------------------------------------------------------
section("3. What a gradient means: sensitivity")
print("A gradient says how much the loss changes per unit change of a parameter.")
nudge = 0.001
with torch.no_grad():
    new_loss = ((weight + nudge) * distance + bias - actual_fare) ** 2
print(f"Increase weight by {nudge}: loss {loss.item():.4f} -> {new_loss.item():.4f} "
      f"(change {new_loss.item() - loss.item():+.4f}, predicted {weight.grad.item() * nudge:+.4f})")
print("""Negative gradient -> increasing the parameter DECREASES the loss.
|weight.grad| (160) is 10x |bias.grad| (16) because weight is multiplied by
distance = 10: the loss is 10x more sensitive to the weight.""")

# ---------------------------------------------------------------------------
section("4. backward() did not update anything")
print(f"weight is still {weight.item()}, bias is still {bias.item()}")
print("Backpropagation only COMPUTES gradients. An optimizer uses them to update")
print("parameters (see example 11). In an LLM, backward() computes one gradient")
print("for each of the model's millions or billions of parameters.")
