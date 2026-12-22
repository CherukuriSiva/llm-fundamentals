"""Load a checkpoint and generate text one token at a time.

Run from the project root:
    python -m mini_llm.inference "What is the capital of India?"
    python -m mini_llm.inference "The capital of Japan is" --temperature 0.8 --seed 1
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from mini_llm.model import MiniGPT, load_checkpoint
from mini_llm.tokenizer import WordTokenizer, split_words

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "mini_llm.pt"


@dataclass
class GenerationStep:
    context: str  # text the model saw at this step
    token: str  # token it picked
    probability: float  # probability the model gave that token


@dataclass
class GenerationResult:
    prompt: str
    completion: str
    steps: list[GenerationStep] = field(default_factory=list)
    stopped_by: str = "max_new_tokens"  # or "eos"


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Pick one token ID from a 1-D tensor of logits.

    temperature == 0 -> greedy (always the most likely token).
    temperature  > 0 -> divide logits by temperature, softmax, then sample.
    """
    if temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / temperature
    if top_k is not None:
        # Keep the k largest logits, push the rest to -inf (probability 0).
        kth_value = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth_value, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator))


@torch.no_grad()
def generate(
    model: MiniGPT,
    tokenizer: WordTokenizer,
    prompt: str,
    max_new_tokens: int = 10,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int | None = None,
) -> GenerationResult:
    """Autoregressive generation: predict a token, append it, repeat."""
    model.eval()
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    ids = tokenizer.encode(prompt, add_bos=True)
    prompt_length = len(ids)
    result = GenerationResult(prompt=prompt, completion="")

    for _ in range(max_new_tokens):
        context = ids[-model.config.context_length :]  # never feed more than the context window
        logits = model(torch.tensor([context]))[0, -1]  # logits for the NEXT token only
        next_id = sample_next_token(logits, temperature, top_k, generator)
        probability = float(F.softmax(logits, dim=-1)[next_id])
        result.steps.append(GenerationStep(tokenizer.decode(ids), tokenizer.id_to_token[next_id], probability))
        if next_id == tokenizer.eos_id:
            result.stopped_by = "eos"
            break
        ids.append(next_id)

    result.completion = tokenizer.decode(ids[prompt_length:])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with the mini LLM")
    parser.add_argument("prompt", nargs="?", default="What is the capital of India?")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if not Path(args.checkpoint).exists():
        raise SystemExit(f"No checkpoint at {args.checkpoint}. Train first: python -m mini_llm.train")

    model, tokenizer = load_checkpoint(args.checkpoint)
    unknown = [w for w in split_words(args.prompt) if w not in tokenizer.token_to_id]
    if unknown:
        print(f"Warning: not in the vocabulary, replaced by <unk>: {unknown}")

    result = generate(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_k, args.seed)
    print(f"Prompt : {result.prompt}")
    for i, step in enumerate(result.steps, 1):
        print(f"  step {i}: {step.context!r:55} -> {step.token!r:12} (p={step.probability:.3f})")
    print(f"Answer : {result.completion}   [stopped by {result.stopped_by}]")


if __name__ == "__main__":
    main()
