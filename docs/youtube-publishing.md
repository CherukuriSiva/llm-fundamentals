# Publishing kit — video 1

## Title

**How LLMs Actually Work — I Built a Mini GPT From Scratch Using Python**

Alternatives:
- How ChatGPT-style Models Work: I Built a Tiny LLM on My Laptop
- What Happens Inside an LLM? Tokens, Attention and Training in Python
- LLMs Explained for Developers: Build a Mini GPT in PyTorch (No API Keys)

## Thumbnail text
Pick one; use three to five words, large and high-contrast.

- **I BUILT A MINI GPT**
- **HOW LLMs REALLY WORK**
- **0/8 → 8/8 IN 1 SECOND**: real result; training took about half a second on the reference laptop.

Visual idea: your face on the left, the `training_loop` or `llm_workflow` diagram on the right, and a big "New Delhi?" speech bubble.

## Description

Paste this as it is. The repository link is already filled in.

```text
How do large language models like ChatGPT actually produce an answer? In this video I build a tiny GPT-style language model in Python and PyTorch, train it on my laptop, and trace one question through it: "What is the capital of India?" → "New Delhi".

No API keys. No GPU. About 30,000 parameters. Every concept is shown with real, runnable code.

You'll learn:
• What "Large", "Language" and "Model" mean
• What parameters, weights and biases are (with a taxi-fare example)
• Tokenization, embeddings and positional information
• The Transformer and self-attention, explained simply
• Logits, softmax, greedy decoding, sampling and temperature
• How training works: loss, backpropagation and the optimizer
• Inference: why standard inference doesn't change the model
• Autoregressive generation: one token at a time
• Why language models hallucinate

Code (free, runs on a laptop): https://github.com/CherukuriSiva/llm-fundamentals

This is an educational mini model, not a production LLM. Real LLMs use the same core ideas at a vastly larger scale, plus many more techniques.

Chapters
00:00 Introduction
01:30 What is an LLM?
02:30 Parameters: weights and bias
04:30 Tokenization
06:30 Embeddings
08:00 Word order and positional information
09:00 Transformer architecture
10:30 Self-attention
12:00 Logits, softmax and sampling
14:30 Training a model live
17:30 Inference
19:00 Autoregressive generation
20:30 Hallucinations
22:00 Summary

#LLM #MachineLearning #PyTorch
```

**Chapters:** the timestamps above are the planned ones. After editing in iMovie, replace them with the real times. YouTube requires the first chapter to start at 00:00, at least three chapters, and each chapter to be at least 10 seconds long.

## Hashtags
YouTube shows the first three above the title. Use **#LLM #MachineLearning #PyTorch**. Extra ones for the description: #AI #GenerativeAI #Python #Transformers #DeepLearning #ChatGPT #AIForDevelopers #BeyondThePrompt

## Tags (YouTube Studio)
how llms work, large language model explained, build gpt from scratch, mini gpt python, pytorch tutorial, transformer explained, self attention explained, tokenization, embeddings, softmax temperature, how chatgpt works, llm for beginners, llm for developers, ai hallucinations, beyond the prompt

## Pinned comment
```text
Thanks for watching! Which topic should video 2 cover?
1) How neural networks learn (gradients, step by step)
2) Attention explained with real numbers
3) Building the Transformer block by block
Code: https://github.com/CherukuriSiva/llm-fundamentals
```

## Before you publish
- [ ] The repository is public and the link works. Check that it contains no secrets; `.venv/` and `checkpoints/` are git-ignored.
- [ ] Chapter times match the edited video.
- [ ] The thumbnail text is readable at mobile size (about 160 px wide).
- [ ] Captions: upload the transcript (`docs/youtube-transcript.md`, without the stage directions) as a subtitle source, or review YouTube's automatic captions for technical terms (PyTorch, softmax, logits, RoPE).
