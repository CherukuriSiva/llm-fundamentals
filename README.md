# llm-fundamentals

A hands-on project for learning how large language models work inside, using small PyTorch examples you can run on a laptop. One running example ties everything together:

> **Input:** What is the capital of India?  **Output:** New Delhi

There are 15 small scripts. Each one explains a single idea, from `y = weight * x + bias` up to a decoder-only Transformer that you train yourself. The scripts are followed by a complete mini language model (`mini_llm/`) that trains in a few seconds on CPU. You need no API keys, no paid services and no GPU.

> This is an educational model with about 30,000 parameters, not a production LLM. Real LLMs work on the same principles at a scale billions of times larger.

## Requirements

- macOS on Apple Silicon (any OS with Python should work)
- Python 3.11 or newer (verified with Python 3.14.8 and PyTorch 2.16.0)
- About 1 GB of disk space for PyTorch

## Installation

```bash
cd llm-fundamentals
python3 -m venv .venv            # create the virtual environment (once)
source .venv/bin/activate        # activate it (every new terminal)
pip install -r requirements.txt  # torch, matplotlib, pytest
```

Your prompt shows `(.venv)` while the environment is active. Type `deactivate` to leave it.

Everything runs on the CPU on purpose. The models are so small that CPU is fast enough (a few seconds to train), and results are reproducible.

## Run the examples

Run all commands from the project root, with the venv active:

| # | Command | Concept | Output |
|---|---------|---------|--------|
| 1 | `python examples/01_weights_and_bias.py` | `y = w*x + b`; learning w and b with gradient descent | `diagrams/01_weights_and_bias.png` |
| 2 | `python examples/02_tokenization.py` | vocabulary, encode, decode, `<unk>` | |
| 3 | `python examples/03_embeddings.py` | `nn.Embedding`, ID -> vector | `diagrams/03_embedding_matrix.png` |
| 4 | `python examples/04_positional_information.py` | why word order needs position embeddings | |
| 5 | `python examples/05_neural_network.py` | Embedding + Linear + ReLU, forward pass, parameter count | |
| 6 | `python examples/06_self_attention.py` | Q, K, V, scaled dot-product, causal mask | `diagrams/06_attention_heatmap.png` |
| 7 | `python examples/07_transformer.py` | decoder-only Transformer with shapes printed | |
| 8 | `python examples/08_logits_softmax_sampling.py` | softmax, greedy, temperature, top-k, top-p | `diagrams/08_logits_softmax_temperature.png` |
| 9 | `python examples/09_loss_function.py` | cross-entropy `= -log p(correct)` | `diagrams/09_cross_entropy_loss.png` |
| 10 | `python examples/10_backpropagation.py` | `loss.backward()` and gradients | |
| 11 | `python examples/11_optimizer.py` | SGD by hand vs `optimizer.step()`, `zero_grad()` | |
| 12 | `python examples/12_training.py` | full training loop on 8 sentences, saves a checkpoint | `diagrams/12_training_loss.png`, `checkpoints/capitals_model.pt` |
| 13 | `python examples/13_inference.py` | load checkpoint, `eval()`, `no_grad()`, frozen weights | |
| 14 | `python examples/14_autoregressive_generation.py` | token-by-token generation loop with `<eos>` | `diagrams/14_autoregressive_steps.png` |
| 15 | `python examples/15_hallucinations.py` | real model behaviour on unseen inputs | |

**Run example 12 before 13, 14 and 15**, because they load its checkpoint.

Run them all at once:

```bash
for f in examples/[0-9]*.py; do python "$f"; done
```

## Train the mini language model

```bash
python -m mini_llm.train
```

This trains on `data/capitals.txt`: 22 countries, each in 3 phrasings (66 lines). One phrasing is a question ("What is the capital of India? New Delhi"), so the model also learns to answer questions. Training saves `checkpoints/mini_llm.pt`, `checkpoints/mini_llm_vocab.json` and `diagrams/mini_llm_training_loss.png`, then tests every training sentence.

Verified output on this machine (seed 42):

```text
Vocabulary size    : 61
Trainable params   : 30,461
Initial loss 4.2957 -> final loss 0.5289
Answer accuracy on training sentences: 66/66
  'What is the capital of India?'      -> 'New Delhi'
  'The capital of India is'            -> 'New Delhi'
  'The capital of Japan is'            -> 'Tokyo'
  'Rome is the capital of'             -> 'Italy'
```

Options: `--steps 600 --lr 0.003 --seed 42 --data <file> --checkpoint <file>`.

## Run inference

```bash
python -m mini_llm.inference "What is the capital of India?"
python -m mini_llm.inference "The capital of Japan is" --temperature 0.8 --seed 1
python -m mini_llm.inference "What is the capital of Brazil?"   # not in training data
```

Expected output:

```text
Prompt : What is the capital of India?
  step 1: 'What is the capital of India?'            -> 'New'    (p=0.997)
  step 2: 'What is the capital of India? New'        -> 'Delhi'  (p=0.998)
  step 3: 'What is the capital of India? New Delhi'  -> '<eos>'  (p=0.999)
Answer : New Delhi   [stopped by eos]
```

For Brazil, which is not in the vocabulary, the model answers **Moscow**, giving that token a probability of 0.61. This is real model output, not a hardcoded mistake. Part of it comes from the toy tokenizer, which turns Brazil into `<unk>`. Even with every word known, "What is the capital of Delhi?" gets the answer **Oslo**. Example 15 explains why.

## Run the tests

```bash
pytest            # 33 tests: tokenizer, model, causal mask, training, checkpoints, all 15 examples, diagrams
```

## Diagrams

```bash
python diagrams/generate_diagrams.py   # regenerate the concept diagrams
```

| Topic | File |
|-------|------|
| Complete LLM workflow | `diagrams/llm_workflow.png`, interactive: `diagrams/interactive/llm-workflow.html` |
| Tokenization and embeddings | `diagrams/tokenization_embeddings.png`, `diagrams/03_embedding_matrix.png` |
| Weights and biases | `diagrams/01_weights_and_bias.png` |
| Neural network architecture | `diagrams/neural_network.png` |
| Self-attention | `diagrams/self_attention.png`, `diagrams/06_attention_heatmap.png` |
| Transformer architecture | `diagrams/transformer_architecture.png` |
| Training loop | `diagrams/training_loop.png` |
| Training loss | `diagrams/12_training_loss.png`, `diagrams/mini_llm_training_loss.png` |
| Logits and softmax | `diagrams/08_logits_softmax_temperature.png`, `diagrams/09_cross_entropy_loss.png` |
| Training vs inference | `diagrams/training_vs_inference.png` |
| What is an LLM? | `diagrams/what_is_llm.png` |
| Parameters (taxi fare) | `diagrams/parameters_taxi.png` |
| Positional information | `diagrams/positional_information.png` |
| Self-attention ("it" -> "dog", illustrative) | `diagrams/attention_it_dog.png` |
| Autoregressive generation | `diagrams/autoregressive_generation.png`, `diagrams/14_autoregressive_steps.png` (real probabilities) |

Concept diagrams are 1920×1080 and keep the bottom-right corner (480×288 px) empty for an OBS face camera. The generator measures every element and fails if anything enters that corner. For every concept diagram it also writes:
- **step-by-step frames** in `diagrams/builds/`, for revealing a diagram progressively in OBS;
- **an editable Excalidraw file** in `diagrams/excalidraw/` (import it at <https://excalidraw.com>).

Charts made by the examples are also placed on face-cam-safe 1920×1080 frames in `diagrams/video/`. `python diagrams/check_facecam_zone.py` reports which corners of every image are free. Run the examples before `generate_diagrams.py` so the chart frames are up to date. Editable Mermaid sources are in `diagrams/mermaid/`; open them at <https://mermaid.live> or in any Mermaid-aware Markdown viewer. The interactive workflow is a standalone HTML file made with Archify; its source is `diagrams/interactive/llm-workflow.workflow.json`.

## Project structure

```text
llm-fundamentals/
├── README.md
├── requirements.txt          torch, matplotlib, pytest
├── pytest.ini
├── examples/                 15 standalone lessons, one concept each
├── mini_llm/
│   ├── tokenizer.py          word-level tokenizer with <pad> <unk> <bos> <eos>
│   ├── model.py              decoder-only Transformer (MiniGPT) + checkpoint save/load
│   ├── train.py              next-token dataset, Adam training loop, accuracy check
│   └── inference.py          greedy / temperature / top-k autoregressive generation
├── data/capitals.txt         training data for the mini LLM
├── checkpoints/              saved models (created by training; git-ignored)
├── diagrams/                 charts, concept diagrams, Mermaid sources, interactive HTML
├── tests/                    pytest suite
└── docs/
    ├── concepts.md           every concept in plain English
    ├── youtube-demo-guide.md recording plan: scenes, files, commands, lines, outputs
    ├── youtube-transcript.md word-for-word script for video 1
    ├── youtube-cheat-sheet.md short speaking notes
    └── youtube-publishing.md title, description, chapters, hashtags, thumbnail
```

## Known limitations

- **Word-level tokenizer.** Any word not seen in training becomes `<unk>`, so the model cannot tell Brazil from Kenya. Real LLMs use subword tokenizers.
- **Memorisation, not knowledge.** The model reproduces its 66 training facts. Correct answers and low loss on training data show memorisation, not generalisation. It was never trained to say "I don't know".
- **Tiny data, no validation set.** We measure accuracy on the training data, which is fine for a demo but not a test of generalisation.
- **Loss never reaches 0.** After "The capital of", the country cannot be predicted from the context, so the loss has a floor (about 0.29 for example 12, about 0.53 for the mini LLM). This is expected.
- **Fixed context of 32 tokens** with learned absolute positions (no RoPE, no KV cache).
- **Determinism.** Seeds make runs reproducible on this machine. Other PyTorch versions or CPUs may give slightly different numbers.
