"""Example 15: What happens when the model doesn't know the answer?

Loads the model from example 12, trained on only 8 sentences. Nothing here
is hardcoded: every answer below is real model output, decided by greedy
decoding.

Run: python examples/15_hallucinations.py   (run 12 first)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from mini_llm.inference import generate
from mini_llm.model import load_checkpoint
from mini_llm.tokenizer import split_words

CHECKPOINT = ROOT / "checkpoints" / "capitals_model.pt"
if not CHECKPOINT.exists():
    sys.exit("Checkpoint not found. Run: python examples/12_training.py")
model, tokenizer = load_checkpoint(CHECKPOINT)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


@torch.no_grad()
def ask(prompt: str) -> None:
    unknown = [w for w in split_words(prompt) if w not in tokenizer.token_to_id]
    ids = tokenizer.encode(prompt, add_bos=True)
    first_token_probs = F.softmax(model(torch.tensor([ids]))[0, -1], dim=-1)
    result = generate(model, tokenizer, prompt, max_new_tokens=6)
    first = result.steps[0]
    print(f"Prompt : {prompt}")
    print(f"Model sees: {tokenizer.decode(ids, skip_special=False)}")
    if unknown:
        print(f"Unknown words -> <unk>: {unknown}")
    entropy = -(first_token_probs * first_token_probs.clamp_min(1e-12).log()).sum().item()
    print(f"First token: {first.token!r} with probability {first.probability:.2f} (entropy {entropy:.2f})")
    print(f"Answer : {result.completion!r}\n")


# ---------------------------------------------------------------------------
section("1. Known inputs (in the training data)")
for country in ["India", "Japan", "UAE"]:
    ask(f"The capital of {country} is")

# ---------------------------------------------------------------------------
section("2. Unseen countries: the words are not even in the vocabulary")
for country in ["Brazil", "Spain", "Kenya"]:
    ask(f"The capital of {country} is")
print("""All three unknown countries become the SAME input ('The capital of <unk> is'),
so the model must give the same answer for all of them. The model never saw
<unk> during training, but it still gives one capital a high probability.
It was never trained to say 'I don't know', so that answer is not available
to it. A high token probability is not the same as factual confidence.""")

# ---------------------------------------------------------------------------
section("3. Known words, nonsensical combination")
ask("The capital of Delhi is")
ask("The capital of Paris is")
print("Every word is in the vocabulary, but the question makes no sense. The model")
print("still completes the pattern 'The capital of X is <city>'.")

# ---------------------------------------------------------------------------
section("4. Different phrasing than the training data")
ask("What is the capital of India?")
print("""The model was trained ONLY on 'The capital of X is Y' sentences. 'What',
'the' and '?' are unknown, and the word order is new. Whatever it outputs here
(even an immediate <eos>, i.e. an empty answer) comes from a pattern it never
learned, even though it knows India's capital. Models need examples of a
format to learn it:
the full mini LLM (python -m mini_llm.train) includes question-answer lines
in data/capitals.txt for exactly this reason.""")

# ---------------------------------------------------------------------------
section("Why this happens")
print("""- A language model is trained to produce LIKELY next tokens, not TRUE ones.
- It always outputs a probability distribution over its vocabulary, so it
  always produces SOME token, even when it has no relevant knowledge.
- Correct answers on training sentences can be memorisation, not
  understanding: this model learned 8 facts, not the concept of a capital.
- Fluent output is not evidence of correct output: a plausible-looking
  capital city fits the pattern perfectly.
- Unknown words (<unk>) erase information completely in this toy model.
  That is a limitation of our simple tokenizer. Real LLMs use subword
  tokens, so every word is represented, yet they still hallucinate: when a
  fact was rare or missing in training, and sometimes even when the correct
  fact did appear in the training data.
- Mitigations used in practice: more and better data, retrieval (RAG) to
  give the model the facts at inference time, training the model to say
  'I don't know', and checking answers against trusted sources.""")
