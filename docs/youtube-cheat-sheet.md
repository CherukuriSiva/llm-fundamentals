# Cheat sheet — video 1 (keep beside the camera)

**One idea:** a GPT-style LLM predicts ONE next token, adds it, and repeats. Training learns the parameters that produce good scores.

| # | Time | Scene | Say (key points) | Numbers / command |
|---|------|-------|------------------|-------------------|
| 1 | 00:00 | Camera | Welcome. "Capital of India?" → New Delhi. How? Where is it stored? What are parameters? Why is AI wrong sometimes? Tiny model, my laptop, no APIs. | — |
| 2 | 01:30 | Slides `what_is_llm` | **Large**: billions of learned numbers (ours: 30,461). **Language**: tokens ("New Delhi" = 2 in *our* tokenizer). **Model**: math function → next-token probabilities. GPT-style = predict, add, repeat. Other designs exist. | 4 × NEXT |
| 3 | 02:30 | Slides → Code → Terminal | Weight = 2 per km. Bias = 5 starting charge. 2×10+5 = 25. Learn them from receipts. **2 params → 30,461 → ~7 billion.** | `python examples/01_weights_and_bias.py` → 0.5/0 becomes **2.0077 / 5.0154**, 10 km → **25.09**. Lines 29–32, 48–49 |
| 4 | 04:30 | Slides → Code → Terminal | Computers need numbers. Split into tokens → IDs from a vocabulary. Unknown → `<unk>`, information lost. Teaching tokenizer; real LLMs use sub-words. Tokens ≠ always words. | `python examples/02_tokenization.py` → **[7, 8, 10, 5, 9, 6, 4]**, Brazil → `<unk>`. Lines 31, 49–50 |
| 5 | 06:30 | Slides → Terminal | An ID is just a label. Embedding = vector per token, learnable. **Random now: similarities mean nothing.** | `python examples/03_embeddings.py` → **(11, 8) = 88**, India–Delhi **−0.09**, India–of **−0.51** |
| 6 | 08:00 | Slides `positional_information` | Dog bites man / Man bites dog. Same words, different meaning. Add a position vector. Modern models: RoPE, same goal. | 3 × NEXT |
| 7 | 09:00 | Slides `transformer_architecture` | Blocks: attention (share info) + feed-forward (each token alone). Residual + LayerNorm keep it stable. 2 blocks. Output = score for every **token in the vocabulary** = logits. | 3 × NEXT |
| 8 | 10:30 | Slides `attention_it_dog` | "it" looks back, 70% from "dog". **ILLUSTRATIVE, hand-written, not measured.** Random attention shows no learned relationships. Causal mask: no peeking at future tokens. | 3 × NEXT |
| 9 | 12:00 | Code → Terminal → Slides | Example logits New 5 / Cairo 2 / Paris 1 / Tokyo 0 (written into the script). Softmax → probabilities. Greedy vs sampling. Temperature is a *common* setting. | `python examples/08_logits_softmax_sampling.py` → **93% / 4.6% / 1.7% / 0.6%**, Cairo **45/1000**, T 0.5 → **99.7%**, T 5 → **42%** |
| 10 | 14:30 | Slides → Code → Terminal → Slides | 8 sentences → **58** practice pairs. 5 steps: zero_grad, forward, loss, backward, step. Before: **0/8**. Loss **3.44 → 0.29**, about half a second. After: **8/8**. Only the numbers changed. Floor: 8 possible countries. **Memorised, not smart.** | `python examples/12_training.py`. Lines 33–42, 104–108 |
| 11 | 17:30 | Slides → Code → Terminal | Training vs inference flows. `model.eval()`, `torch.no_grad()`. Same calculations, no learning. **Standard** inference doesn't update weights. | `python examples/13_inference.py` → New **0.9946**, **New Delhi**, **38 tensors identical: True**. Lines 32, 40, 46–47 |
| 12 | 19:00 | Slides → Terminal | One token per step: New → Delhi → end token. Chatbots typically generate **token by token**. The mini model learned the question format. | `python examples/14_autoregressive_generation.py` → **0.995 / 0.995 / 0.998**; `python -m mini_llm.inference "What is the capital of India?"` → **New Delhi** |
| 13 | 20:30 | Terminal | Brazil/Spain/Kenya → all `<unk>` → all **Abu Dhabi** (toy tokenizer limit). Brazil → **Moscow, token p = 0.61, not factual confidence**. Delhi → **Oslo**, every word known. Likely ≠ true. Not trained to say "I don't know". Real LLMs hallucinate even with known tokens, even when the fact was in training. | `python examples/15_hallucinations.py`; `python -m mini_llm.inference "What is the capital of Brazil?"`; `… "What is the capital of Delhi?"` |
| 14 | 22:00 | Slides → Camera | Recap with `llm_workflow`: tokens → vectors → Transformer → scores → softmax → pick → repeat. 30,000 parameters vs hundreds of thousands to millions of times bigger. Same ideas. Code link. Next: learning, attention. Like and subscribe. | 4 × NEXT |

## Never say
- "the model knows / understands"
- "word by word"
- "61% confident"
- "inference never changes weights"
- "random attention means nothing"
- "8/8 means it's smart"
- "every AI app has temperature"

## If something goes wrong on camera
- `ModuleNotFoundError`: run `source .venv/bin/activate`.
- `Checkpoint not found`: run `python examples/12_training.py` (or `python -m mini_llm.train` for the mini LLM).
- Different numbers: say the numbers on screen; the shape of the story stays the same.
