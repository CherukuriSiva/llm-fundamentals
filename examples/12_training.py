"""Example 12: Training a tiny Transformer on eight sentences.

Uses the decoder-only Transformer from mini_llm/model.py.
Saves checkpoints/capitals_model.pt (+ capitals_model_vocab.json), which
examples 13, 14 and 15 load.

Run: python examples/12_training.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so "import mini_llm" works when running this file directly

import torch
import torch.nn.functional as F

from mini_llm.inference import generate
from mini_llm.model import MiniGPT, ModelConfig, save_checkpoint
from mini_llm.tokenizer import WordTokenizer
from mini_llm.train import IGNORE_INDEX, build_examples, save_loss_chart

torch.manual_seed(42)
CHECKPOINT = ROOT / "checkpoints" / "capitals_model.pt"


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


sentences = [
    "The capital of India is New Delhi",
    "The capital of Egypt is Cairo",
    "The capital of France is Paris",
    "The capital of Japan is Tokyo",
    "The capital of Australia is Canberra",
    "The capital of UAE is Abu Dhabi",
    "The capital of Italy is Rome",
    "The capital of Germany is Berlin",
]
countries = ["India", "Egypt", "France", "Japan", "Australia", "UAE", "Italy", "Germany"]
expected = ["New Delhi", "Cairo", "Paris", "Tokyo", "Canberra", "Abu Dhabi", "Rome", "Berlin"]

# ---------------------------------------------------------------------------
section("1. Vocabulary and next-token training examples")
tokenizer = WordTokenizer.from_texts(sentences)
print(f"Vocabulary ({tokenizer.vocab_size} tokens): {tokenizer.id_to_token}")
inputs, targets = build_examples(sentences, tokenizer)
print(f"inputs shape {tuple(inputs.shape)}, targets shape {tuple(targets.shape)}")
print("\nFirst sentence as (context -> next token) pairs:")
row_in, row_tgt = inputs[0].tolist(), targets[0].tolist()
for t in range(len(row_in)):
    if row_tgt[t] == IGNORE_INDEX:
        break
    context = " ".join(tokenizer.id_to_token[i] for i in row_in[: t + 1])
    print(f"  {context:42} -> {tokenizer.id_to_token[row_tgt[t]]}")
n_pairs = int((targets != IGNORE_INDEX).sum())
print(f"Total training pairs: {n_pairs} (from {len(sentences)} sentences)")

# ---------------------------------------------------------------------------
section("2. Model")
config = ModelConfig(vocab_size=tokenizer.vocab_size, embedding_dim=32, num_heads=4, num_layers=2, context_length=32)
model = MiniGPT(config)
print(config)
print(f"Trainable parameters: {model.count_parameters():,}")


def loss_function(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=IGNORE_INDEX)


def show_predictions(title: str) -> int:
    print(title)
    correct = 0
    for country, answer in zip(countries, expected):
        got = generate(model, tokenizer, f"The capital of {country} is", max_new_tokens=4).completion
        correct += got == answer
        print(f"  The capital of {country:9} is -> {got!r:28} {'OK' if got == answer else 'expected ' + repr(answer)}")
    print(f"  correct: {correct}/{len(countries)}")
    return correct


# ---------------------------------------------------------------------------
section("3. Before training")
show_predictions("Initial predictions (random weights):")
with torch.no_grad():
    initial_loss = loss_function(model(inputs), targets).item()
print(f"Initial loss: {initial_loss:.4f}  (random guessing over {tokenizer.vocab_size} tokens = ln({tokenizer.vocab_size}) "
      f"= {torch.log(torch.tensor(float(tokenizer.vocab_size))):.4f})")
india_id = tokenizer.token_to_id["India"]
before_embedding = model.token_embedding.weight[india_id].detach().clone()
before_params = {name: p.detach().clone() for name, p in model.named_parameters()}

# ---------------------------------------------------------------------------
section("4. Training loop")
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_history: list[float] = []
steps = 300
start_time = time.perf_counter()
model.train()
for step in range(1, steps + 1):
    optimizer.zero_grad()  # clear gradients from the previous step
    logits = model(inputs)  # forward pass: (8 sentences, T, vocab)
    loss = loss_function(logits, targets)  # how wrong are the predictions?
    loss.backward()  # backpropagation: gradient for every parameter
    optimizer.step()  # update every parameter a little
    loss_history.append(loss.item())
    if step == 1 or step % 25 == 0:
        print(f"  step {step:3d}/{steps}  loss {loss.item():.4f}")
model.eval()
print(f"Final loss: {loss_history[-1]:.4f}")
print(f"Training time: {time.perf_counter() - start_time:.1f} seconds on CPU (varies by machine)")
print("""
Why not 0? After 'The capital of', the next token could be any of the 8
countries. No model can know which one, so the best possible prediction
there is 1/8 each (loss ln 8 = 2.08 at that position). Averaged over all
positions this puts a floor of roughly 0.25 on the loss. The answer tokens
after 'is' CAN be predicted, and those are what we care about.""")

# ---------------------------------------------------------------------------
section("5. Parameter changes")
after_embedding = model.token_embedding.weight[india_id].detach()
print(f"Embedding of 'India' (first 6 of 32 values):")
print(f"  before: {before_embedding[:6].numpy().round(3)}")
print(f"  after : {after_embedding[:6].numpy().round(3)}")
print("\nAverage absolute change per parameter tensor (selected):")
for name, p in model.named_parameters():
    if name.endswith("weight") and ("embedding" in name or "lm_head" in name or "blocks.0.attention" in name):
        change = (p.detach() - before_params[name]).abs().mean().item()
        print(f"  {name:32} {change:.4f}")

# ---------------------------------------------------------------------------
section("6. After training")
correct = show_predictions("Final predictions (greedy decoding):")

save_checkpoint(CHECKPOINT, model, tokenizer, extra={"final_loss": loss_history[-1], "steps": steps})
chart = ROOT / "diagrams" / "12_training_loss.png"
save_loss_chart(loss_history, chart, "Training loss: 8 capital-city sentences")
print(f"\nSaved checkpoint : {CHECKPOINT}")
print(f"Saved vocabulary : {CHECKPOINT.with_name('capitals_model_vocab.json')}")
print(f"Saved chart      : {chart}")
if correct != len(countries):
    print("WARNING: the model did not learn every answer. Try more steps or a different seed.")
