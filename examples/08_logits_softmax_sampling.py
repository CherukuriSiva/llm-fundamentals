"""Example 8: Logits, softmax, and choosing the next token.

The model's last layer outputs one raw score (logit) per vocabulary token.
Softmax converts logits into probabilities. A decoding strategy then picks
one token.

Run: python examples/08_logits_softmax_sampling.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

DIAGRAMS = Path(__file__).resolve().parent.parent / "diagrams"
torch.manual_seed(42)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# Prompt: "The capital of India is" -> next token candidates
logits_dict = {"New": 5.0, "Cairo": 2.0, "Paris": 1.0, "Tokyo": 0.0}
tokens = list(logits_dict)
logits = torch.tensor(list(logits_dict.values()))


def show(probs: torch.Tensor, label: str = "") -> None:
    print(f"  {label}" if label else "", end="")
    print("  ".join(f"{t}={p:.3f}" for t, p in zip(tokens, probs.tolist())))


# ---------------------------------------------------------------------------
section("1. Raw logits")
for t, v in logits_dict.items():
    print(f"  {t:6} {v:+.1f}")
print("Logits are unbounded scores. They are not probabilities and need not sum to 1.")

# ---------------------------------------------------------------------------
section("2. Softmax: probability_i = exp(logit_i) / sum_j exp(logit_j)")
exps = torch.exp(logits)
print("  exp(logits) :", "  ".join(f"{t}={e:.2f}" for t, e in zip(tokens, exps.tolist())))
print(f"  sum         : {exps.sum():.2f}")
probs = exps / exps.sum()
assert torch.allclose(probs, F.softmax(logits, dim=-1))
show(probs, "softmax     : ")
print(f"  sum of probabilities = {probs.sum():.3f}")
print("Note: 'New' is only the FIRST token of 'New Delhi'; 'Delhi' comes next step.")

# ---------------------------------------------------------------------------
section("3. Greedy decoding: always take the most likely token")
print(f"  argmax -> {tokens[int(torch.argmax(probs))]!r} (deterministic, same answer every time)")

# ---------------------------------------------------------------------------
section("4. Random sampling: draw according to the probabilities")
generator = torch.Generator().manual_seed(0)
draws = torch.multinomial(probs, num_samples=1000, replacement=True, generator=generator)
counts = torch.bincount(draws, minlength=len(tokens))
for t, c, p in zip(tokens, counts.tolist(), probs.tolist()):
    print(f"  {t:6} picked {c:4d}/1000 times  (expected about {p * 1000:.0f})")
print("Sampling adds variety, but sometimes picks an unlikely (wrong) token.")

# ---------------------------------------------------------------------------
section("5. Temperature: softmax(logits / T)")
temperatures = [0.5, 1.0, 2.0, 5.0]
temp_probs = {}
for temp in temperatures:
    temp_probs[temp] = F.softmax(logits / temp, dim=-1)
    show(temp_probs[temp], f"T={temp:<4}: ")
print("""  Low T  (<1): sharper distribution, more confident, more repetitive.
  High T (>1): flatter distribution, more random, more 'creative'.
  T -> 0 is the same as greedy decoding.""")

# ---------------------------------------------------------------------------
section("6. Top-K sampling: keep only the K most likely tokens")
k = 2
top = torch.topk(probs, k)
top_k_probs = torch.zeros_like(probs)
top_k_probs[top.indices] = top.values
top_k_probs /= top_k_probs.sum()  # renormalise so the kept probabilities sum to 1
print(f"  K={k}: keep {[tokens[i] for i in top.indices.tolist()]}")
show(top_k_probs, "renormalised: ")

# ---------------------------------------------------------------------------
section("7. Top-P (nucleus) sampling: keep the smallest set whose total probability >= P")
for p_threshold in (0.9, 0.99):
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=0)
    # Keep tokens until the running total first reaches P (always keep at least one).
    keep = cumulative - sorted_probs < p_threshold
    kept = sorted_idx[keep]
    nucleus = torch.zeros_like(probs)
    nucleus[kept] = probs[kept]
    nucleus /= nucleus.sum()
    print(f"  P={p_threshold}: cumulative {[round(c, 3) for c in cumulative.tolist()]} -> keep {[tokens[i] for i in kept.tolist()]}")
    show(nucleus, "    renormalised: ")
print("Top-P adapts: when the model is confident, few tokens are kept; when unsure, more.")

# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=150, gridspec_kw={"width_ratios": [1, 2]})
colors = ["#2a6fdb", "#9aa5b1", "#9aa5b1", "#9aa5b1"]
axes[0].bar(tokens, logits.tolist(), color=colors)
axes[0].set_title("Raw logits", fontsize=16)
axes[0].tick_params(labelsize=13)
axes[0].grid(axis="y", alpha=0.3)
width = 0.2
palette = ["#0b3d91", "#2a6fdb", "#7fb3ff", "#c8dcff"]
for i, temp in enumerate(temperatures):
    xs = [j + (i - 1.5) * width for j in range(len(tokens))]
    bars = axes[1].bar(xs, temp_probs[temp].tolist(), width, label=f"T = {temp}", color=palette[i], edgecolor="#333")
    axes[1].bar_label(bars, fmt="%.2f", fontsize=9)
axes[1].set_xticks(range(len(tokens)), tokens)
axes[1].set_title("Softmax probabilities at different temperatures", fontsize=16)
axes[1].set_ylabel("probability", fontsize=13)
axes[1].tick_params(labelsize=13)
axes[1].legend(fontsize=12)
axes[1].grid(axis="y", alpha=0.3)
fig.suptitle("Next token after 'The capital of India is'", fontsize=18)
fig.tight_layout()
out = DIAGRAMS / "08_logits_softmax_temperature.png"
fig.savefig(out)
print(f"\nSaved chart: {out}")
