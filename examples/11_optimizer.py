"""Example 11: The optimizer uses gradients to update parameters.

    new_weight = old_weight - learning_rate * gradient   (plain SGD)

Same setup as example 10: 10 km ride, fare 25, weight 1.5, bias 2.

Run: python examples/11_optimizer.py
"""

import torch


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


distance, actual_fare = torch.tensor(10.0), torch.tensor(25.0)
learning_rate = 0.001


def compute_loss(w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (w * distance + b - actual_fare) ** 2


# ---------------------------------------------------------------------------
section("1. Manual SGD update")
w = torch.tensor(1.5, requires_grad=True)
b = torch.tensor(2.0, requires_grad=True)
loss = compute_loss(w, b)
loss.backward()
print(f"loss = {loss.item()}, w.grad = {w.grad.item()}, b.grad = {b.grad.item()}")
manual_w = w.item() - learning_rate * w.grad.item()
manual_b = b.item() - learning_rate * b.grad.item()
print(f"new_w = {w.item()} - {learning_rate} * ({w.grad.item()}) = {manual_w:.4f}")
print(f"new_b = {b.item()} - {learning_rate} * ({b.grad.item()}) = {manual_b:.4f}")
print("We move AGAINST the gradient (minus sign) because the gradient points uphill.")

# ---------------------------------------------------------------------------
section("2. The same update with optimizer.step()")
w = torch.tensor(1.5, requires_grad=True)
b = torch.tensor(2.0, requires_grad=True)
optimizer = torch.optim.SGD([w, b], lr=learning_rate)
optimizer.zero_grad()
loss = compute_loss(w, b)
loss.backward()
print(f"before step: w = {w.item():.4f}, b = {b.item():.4f}")
optimizer.step()
print(f"after  step: w = {w.item():.4f}, b = {b.item():.4f}")
assert abs(w.item() - manual_w) < 1e-6 and abs(b.item() - manual_b) < 1e-6
print(f"Matches the manual calculation: True")
print(f"New loss: {compute_loss(w, b).item():.4f} (was {loss.item():.4f})")

# ---------------------------------------------------------------------------
section("3. Why optimizer.zero_grad()?")
w = torch.tensor(1.5, requires_grad=True)
compute_loss(w, torch.tensor(2.0)).backward()
print(f"after 1st backward: w.grad = {w.grad.item()}")
compute_loss(w, torch.tensor(2.0)).backward()
print(f"after 2nd backward: w.grad = {w.grad.item()}   <- ADDED to the old gradient!")
w.grad = None  # this is what optimizer.zero_grad() does (sets grads to None by default)
compute_loss(w, torch.tensor(2.0)).backward()
print(f"after zero_grad + backward: w.grad = {w.grad.item()}")
print("PyTorch ACCUMULATES gradients across backward() calls (useful for some")
print("advanced tricks). In a normal loop, clear them every step or the updates")
print("use stale, growing gradients.")

# ---------------------------------------------------------------------------
section("4. Repeating the step: the loss keeps going down")
w = torch.tensor(1.5, requires_grad=True)
b = torch.tensor(2.0, requires_grad=True)
optimizer = torch.optim.SGD([w, b], lr=learning_rate)
for step in range(1, 11):
    optimizer.zero_grad()
    loss = compute_loss(w, b)
    loss.backward()
    optimizer.step()
    print(f"  step {step:2d}: loss before update {loss.item():8.4f} -> w = {w.item():.4f}, b = {b.item():.4f}")
print(f"Prediction for 10 km is now {(w * distance + b).item():.3f} (target 25).")
print("""With one data point, many (w, b) pairs fit perfectly; real training uses many
examples. Adam, used in the mini LLM, is a smarter optimizer: it adapts the
step size per parameter using running averages of past gradients.""")
