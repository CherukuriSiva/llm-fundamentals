"""Example 13: Inference, using the trained model without changing it.

Loads the checkpoint saved by example 12.

Run: python examples/13_inference.py   (run examples/12_training.py first)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from mini_llm.inference import generate
from mini_llm.model import load_checkpoint

CHECKPOINT = ROOT / "checkpoints" / "capitals_model.pt"


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


if not CHECKPOINT.exists():
    sys.exit("Checkpoint not found. Run: python examples/12_training.py")

# ---------------------------------------------------------------------------
section("1. Load the checkpoint and vocabulary")
model, tokenizer = load_checkpoint(CHECKPOINT)
print(f"Loaded {CHECKPOINT.name}: {model.count_parameters():,} parameters, vocabulary of {tokenizer.vocab_size} tokens")

# Snapshot every parameter so we can prove inference does not change them.
snapshot = {name: p.detach().clone() for name, p in model.named_parameters()}

# ---------------------------------------------------------------------------
section("2. model.eval() and torch.no_grad()")
model.eval()  # switches off training-only behaviour such as dropout
prompt = "The capital of India is"
ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)])
print(f"Prompt    : {prompt!r}")
print(f"Token IDs : {ids.tolist()}")

with torch.no_grad():  # don't build a computation graph: faster, less memory, no gradients
    logits = model(ids)
print(f"logits shape: {tuple(logits.shape)}; requires_grad = {logits.requires_grad}")

probs = F.softmax(logits[0, -1], dim=-1)  # last position = prediction for the next token
top = torch.topk(probs, 5)
print("\nTop 5 next-token probabilities:")
for p, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {tokenizer.id_to_token[i]:10} {p:.4f}")

# ---------------------------------------------------------------------------
section("3. Generate the full answer")
result = generate(model, tokenizer, prompt, max_new_tokens=5)
print(f"{prompt} -> {result.completion}")
assert result.completion == "New Delhi", f"unexpected answer {result.completion!r}"
print("Answer verified: 'New Delhi'")

# ---------------------------------------------------------------------------
section("4. Parameters did not change")
unchanged = all(torch.equal(p, snapshot[name]) for name, p in model.named_parameters())
print(f"All {len(snapshot)} parameter tensors identical after inference: {unchanged}")
print(f"Any gradients stored? {any(p.grad is not None for p in model.parameters())}")
assert unchanged

print("""
Training vs inference
  Training : forward pass + loss + backward + optimizer.step(); parameters change.
  Inference: forward pass only, under torch.no_grad(); parameters are frozen.
  Training needs target answers; inference only needs a prompt.
  Training is done once (expensive); inference runs every time someone asks.""")
