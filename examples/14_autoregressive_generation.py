"""Example 14: Autoregressive generation, one token at a time.

The model only ever predicts ONE next token. To produce "New Delhi" we:
  1. predict a token, 2. append it to the input, 3. repeat
until the model outputs <eos> or we hit a maximum length.

Run: python examples/14_autoregressive_generation.py   (run 12 first)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from mini_llm.model import load_checkpoint

CHECKPOINT = ROOT / "checkpoints" / "capitals_model.pt"
if not CHECKPOINT.exists():
    sys.exit("Checkpoint not found. Run: python examples/12_training.py")
model, tokenizer = load_checkpoint(CHECKPOINT)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


@torch.no_grad()
def generate_verbose(prompt: str, max_new_tokens: int, temperature: float = 0.0, seed: int = 0) -> tuple[str, list]:
    generator = torch.Generator().manual_seed(seed)
    ids = tokenizer.encode(prompt, add_bos=True)
    prompt_len = len(ids)
    history = []  # (step, top-5 tokens, top-5 probabilities, chosen token) for the chart
    for step in range(1, max_new_tokens + 1):
        logits = model(torch.tensor([ids]))[0, -1]  # scores for the next token
        probs = F.softmax(logits, dim=-1)
        if temperature == 0:
            next_id = int(torch.argmax(probs))  # greedy
        else:
            next_id = int(torch.multinomial(F.softmax(logits / temperature, dim=-1), 1, generator=generator))
        next_token = tokenizer.id_to_token[next_id]
        print(f"Step {step}  Input: {tokenizer.decode(ids)!r:38} Next token: {next_token:8} (p={probs[next_id]:.3f})")
        top = torch.topk(probs, 5)
        history.append((step, [tokenizer.id_to_token[i] for i in top.indices.tolist()], top.values.tolist(), next_token))
        if next_id == tokenizer.eos_id:
            print("        <eos> generated -> stop.")
            break
        ids.append(next_id)  # the model's own output becomes part of the next input
    else:
        print(f"        Reached max_new_tokens={max_new_tokens} -> stop.")
    return tokenizer.decode(ids[prompt_len:]), history


# ---------------------------------------------------------------------------
section("1. Greedy generation")
answer, history = generate_verbose("The capital of India is", max_new_tokens=10)
print(f"Generated answer: {answer!r}")

section("2. Another prompt: a two-token answer")
generate_verbose("The capital of UAE is", max_new_tokens=10)

section("3. Maximum length cuts generation short")
answer_short, _ = generate_verbose("The capital of India is", max_new_tokens=1)
print(f"Generated answer: {answer_short!r}  <- incomplete, because the limit was 1 token")

section("4. Sampling with a high temperature (3.0), different seeds")
print("p= shows the model's normal (temperature 1) probability for the chosen token.")
for seed in range(4):
    print(f"-- seed {seed}")
    generate_verbose("The capital of India is", max_new_tokens=6, temperature=3.0, seed=seed)
print("""Greedy decoding is deterministic. This model is ~99.5% sure of 'New', so at
normal temperatures sampling almost always agrees with greedy. A high
temperature flattens the distribution, and low-probability (wrong) tokens
start to appear. That is a real source of errors in sampled LLM output.""")

# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, len(history), figsize=(6 * len(history), 5.5), dpi=150)
for ax, (step, toks, probs, chosen) in zip(axes, history):
    colors = ["#2a6fdb" if t == chosen else "#c3cad3" for t in toks]
    bars = ax.barh(toks[::-1], probs[::-1], color=colors[::-1])
    ax.bar_label(bars, fmt="%.3f", fontsize=11, padding=3)
    ax.set_xlim(0, 1.15)
    ax.set_title(f"Step {step}: picks {chosen!r}", fontsize=16)
    ax.tick_params(labelsize=13)
fig.suptitle("Autoregressive generation for 'The capital of India is' (actual model probabilities)", fontsize=17)
fig.tight_layout()
out = ROOT / "diagrams" / "14_autoregressive_steps.png"
fig.savefig(out)
print(f"\nSaved chart: {out}")
