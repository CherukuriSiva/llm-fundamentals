"""Train the mini LLM on data/capitals.txt and save a checkpoint.

Run from the project root:
    python -m mini_llm.train
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn

from mini_llm.model import MiniGPT, ModelConfig, save_checkpoint
from mini_llm.tokenizer import WordTokenizer

ROOT = Path(__file__).resolve().parent.parent
IGNORE_INDEX = -100  # cross_entropy skips targets with this value (used for padding)


def read_lines(path: str | Path) -> list[str]:
    """Non-empty lines that are not comments (#)."""
    lines = [line.strip() for line in Path(path).read_text().splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def build_examples(texts: list[str], tokenizer: WordTokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn sentences into next-token prediction pairs.

    "<bos> The capital of India is New Delhi <eos>" becomes
        inputs : <bos> The     capital of India is  New   Delhi
        targets: The   capital of      India is  New Delhi <eos>
    At every position the target is simply the following token.
    Shorter sentences are padded; padded targets are ignored by the loss.
    """
    sequences = [tokenizer.encode(text, add_bos=True, add_eos=True) for text in texts]
    max_len = max(len(s) for s in sequences) - 1
    inputs = torch.full((len(sequences), max_len), tokenizer.pad_id, dtype=torch.long)
    targets = torch.full((len(sequences), max_len), IGNORE_INDEX, dtype=torch.long)
    for row, seq in enumerate(sequences):
        inputs[row, : len(seq) - 1] = torch.tensor(seq[:-1])
        targets[row, : len(seq) - 1] = torch.tensor(seq[1:])
    return inputs, targets


def compute_loss(model: MiniGPT, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = model(inputs)  # (B, T, V)
    # cross_entropy wants (N, V) logits and (N,) targets, so flatten batch and time.
    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=IGNORE_INDEX
    )


def train_model(
    model: MiniGPT,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    steps: int = 500,
    learning_rate: float = 3e-3,
    log_every: int = 50,
    verbose: bool = True,
) -> list[float]:
    """Full-batch training loop. Returns the loss at every step."""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses: list[float] = []
    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad()  # 1. clear old gradients
        loss = compute_loss(model, inputs, targets)  # 2. forward pass + loss
        loss.backward()  # 3. backpropagation: compute gradients
        optimizer.step()  # 4. update parameters
        losses.append(loss.item())
        if verbose and (step == 1 or step % log_every == 0):
            print(f"  step {step:4d}/{steps}  loss {loss.item():.4f}")
    model.eval()
    return losses


def save_loss_chart(losses: list[float], path: str | Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
    ax.plot(range(1, len(losses) + 1), losses, color="#2a6fdb", linewidth=2.5)
    ax.set_title(title, fontsize=18, pad=12)
    ax.set_xlabel("Training step", fontsize=14)
    ax.set_ylabel("Cross-entropy loss", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(alpha=0.3)
    ax.annotate(f"start {losses[0]:.2f}", (1, losses[0]), xytext=(len(losses) * 0.08, losses[0] * 0.95), fontsize=13)
    ax.annotate(f"end {losses[-1]:.3f}", (len(losses), losses[-1]), xytext=(len(losses) * 0.75, losses[0] * 0.25), fontsize=13,
                arrowprops={"arrowstyle": "->"})
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def split_prompt_answer(text: str) -> tuple[str, str] | None:
    """Split a capitals sentence into (prompt, expected answer), e.g.
    'The capital of India is New Delhi' -> ('The capital of India is', 'New Delhi')."""
    if text.startswith("What is the capital of ") and "? " in text:
        prompt, answer = text.split("? ", 1)
        return prompt + "?", answer
    if text.startswith("The capital of ") and " is " in text:
        prompt, answer = text.rsplit(" is ", 1)
        return prompt + " is", answer
    if " is the capital of " in text:
        prompt, answer = text.split(" is the capital of ", 1)
        return prompt + " is the capital of", answer
    return None


def answer_accuracy(model: MiniGPT, tokenizer: WordTokenizer, texts: list[str]) -> tuple[int, int, list[str]]:
    """Greedy-generate the answer for every training sentence. Returns (correct, total, failures)."""
    from mini_llm.inference import generate

    correct, failures, pairs = 0, [], [p for p in map(split_prompt_answer, texts) if p]
    for prompt, expected in pairs:
        got = generate(model, tokenizer, prompt).completion
        if got == expected:
            correct += 1
        else:
            failures.append(f"{prompt!r}: expected {expected!r}, got {got!r}")
    return correct, len(pairs), failures


def main() -> None:
    from mini_llm.inference import generate

    parser = argparse.ArgumentParser(description="Train the mini LLM")
    parser.add_argument("--data", default=str(ROOT / "data" / "capitals.txt"))
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "mini_llm.pt"))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    texts = read_lines(args.data)
    tokenizer = WordTokenizer.from_texts(texts)
    inputs, targets = build_examples(texts, tokenizer)

    config = ModelConfig(vocab_size=tokenizer.vocab_size, embedding_dim=32, num_heads=4, num_layers=2, context_length=32)
    model = MiniGPT(config)
    print(f"Training sentences : {len(texts)}")
    print(f"Vocabulary size    : {tokenizer.vocab_size}")
    print(f"Training tensor    : inputs {tuple(inputs.shape)}, targets {tuple(targets.shape)}")
    print(f"Model config       : {config}")
    print(f"Trainable params   : {model.count_parameters():,}")

    start_time = time.perf_counter()
    losses = train_model(model, inputs, targets, steps=args.steps, learning_rate=args.lr)
    print(f"Initial loss {losses[0]:.4f} -> final loss {losses[-1]:.4f}")
    print(f"Training time      : {time.perf_counter() - start_time:.1f} seconds on CPU (varies by machine)")

    save_checkpoint(args.checkpoint, model, tokenizer, extra={"final_loss": losses[-1], "steps": args.steps})
    chart = ROOT / "diagrams" / "mini_llm_training_loss.png"
    save_loss_chart(losses, chart, "Mini LLM training loss (data/capitals.txt)")
    print(f"Saved checkpoint   : {args.checkpoint}")
    print(f"Saved loss chart   : {chart}")

    correct, total, failures = answer_accuracy(model, tokenizer, texts)
    print(f"Answer accuracy on training sentences: {correct}/{total}")
    for failure in failures:
        print(f"  MISS {failure}")

    print("\nQuick check (greedy decoding):")
    for prompt in ["What is the capital of India?", "The capital of India is", "The capital of Japan is", "Rome is the capital of"]:
        print(f"  {prompt!r:36} -> {generate(model, tokenizer, prompt).completion!r}")


if __name__ == "__main__":
    main()
