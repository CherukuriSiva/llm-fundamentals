# Recording guide — Beyond the Prompt, video 1

**Title:** How LLMs Actually Work — I Built a Mini GPT From Scratch Using Python
**Audience:** software developers and AI beginners
**Length:** about 23 minutes
**Running example:** "What is the capital of India?" → "New Delhi"

Companion files:
- [youtube-transcript.md](youtube-transcript.md): word-for-word script
- [youtube-cheat-sheet.md](youtube-cheat-sheet.md): short notes to keep beside the camera
- [youtube-publishing.md](youtube-publishing.md): title, description, chapters, thumbnail

Every number in these documents was checked on 22 Dec 2026 (MacBook Pro M5 Max, Python 3.14.8, PyTorch 2.16.0, CPU only). The models are seeded, so the outputs should match on your machine. Training *times* will vary from machine to machine.

---

## 1. One-time setup

### Terminal (run before every recording session)
```bash
cd llm-fundamentals
source .venv/bin/activate
python -m mini_llm.train > /dev/null            # mini LLM checkpoint (used in sections 12–13)
python examples/12_training.py > /dev/null      # 8-sentence checkpoint (in case you skip the live run)
for f in examples/[0-9]*.py; do python "$f" > /dev/null; done
python diagrams/generate_diagrams.py            # diagrams, step frames, chart frames, face-cam check
pytest -q                                       # expect: 33 passed
clear
```

### VS Code
- Font size 18–20 (`Cmd+=`), a light theme, Zen Mode (`Cmd+K Z`) for code shots.
- Open the files you'll show as tabs, in this order: `01_weights_and_bias.py`, `02_tokenization.py`, `03_embeddings.py`, `08_logits_softmax_sampling.py`, `12_training.py`, `13_inference.py`, `14_autoregressive_generation.py`, `15_hallucinations.py`.
- To highlight lines: `Ctrl+G` → line number, then `Shift+↓` to select the range. A selection is easy to see on camera.
- Use the integrated terminal (`Ctrl+``). Keep it wide; most output lines are under 100 characters, so the right side stays mostly empty under the face camera.

### OBS scenes
Create these once. The face camera goes in the **bottom-right corner, 480×288 px or smaller**. Every concept diagram and chart frame in this project leaves that corner empty; `python diagrams/check_facecam_zone.py` shows which corners are free.

| Scene | Contents |
|-------|----------|
| **Camera** | full-screen face camera (intro and outro) |
| **Slides** | Image Slide Show source + face camera bottom-right |
| **Code** | VS Code window capture + face camera bottom-right |
| **Terminal** | same window, terminal panel maximised (`Cmd+J`, then maximise) + face camera bottom-right |

**Progressive diagrams:** for each diagram, add an *Image Slide Show* source containing its step frames, `diagrams/builds/<name>_step1.png … stepN.png`. Set "Slide Mode: Manual" and assign hotkeys for Next/Previous (for example `→`/`←`). Each press reveals the next part of the diagram. For charts, use the files in `diagrams/video/` (1920×1080, face-cam-safe), not the raw chart PNGs.

**Editable versions:** every concept diagram also exists as `diagrams/excalidraw/<name>.excalidraw`. Open <https://excalidraw.com> → *Open* → choose the file. Each reveal step is a separate group, so you can redraw it live or change the wording. I generated these files programmatically and checked their structure, but I couldn't open them in Excalidraw. Open each one once before recording.

**iMovie:** record each section as its own clip, so a mistake only means re-recording one section. Add the chapter titles from `youtube-publishing.md` as title cards when you edit.

---

## 2. Running order

| # | Time | Section | Scene | Show | Run |
|---|------|---------|-------|------|-----|
| 1 | 00:00 | Introduction and hook | Camera | — | — |
| 2 | 01:30 | What is an LLM? | Slides | `what_is_llm` (4 steps) | — |
| 3 | 02:30 | Parameters: weights and bias | Slides → Code → Terminal | `parameters_taxi` (4 steps), `01_weights_and_bias.py` | `python examples/01_weights_and_bias.py` |
| 4 | 04:30 | Tokenization | Slides → Code → Terminal | `tokenization_embeddings` steps 1–2, `02_tokenization.py` | `python examples/02_tokenization.py` |
| 5 | 06:30 | Embeddings | Slides → Terminal | `tokenization_embeddings` steps 3–4, `video/03_embedding_matrix.png` | `python examples/03_embeddings.py` |
| 6 | 08:00 | Positional information | Slides | `positional_information` (3 steps) | — |
| 7 | 09:00 | Transformer architecture | Slides | `transformer_architecture` (3 steps) | — |
| 8 | 10:30 | Self-attention | Slides | `attention_it_dog` (3 steps) | — |
| 9 | 12:00 | Logits, softmax and sampling | Code → Terminal → Slides | `08_logits_softmax_sampling.py`, `video/08_logits_softmax_temperature.png` | `python examples/08_logits_softmax_sampling.py` |
| 10 | 14:30 | Training | Slides → Code → Terminal → Slides | `training_loop` (5 steps), `12_training.py`, `video/12_training_loss.png` | `python examples/12_training.py` |
| 11 | 17:30 | Inference | Slides → Code → Terminal | `training_vs_inference` (3 steps), `13_inference.py` | `python examples/13_inference.py` |
| 12 | 19:00 | Autoregressive generation | Slides → Terminal | `autoregressive_generation` (3 steps) | `python examples/14_autoregressive_generation.py`, `python -m mini_llm.inference "What is the capital of India?"` |
| 13 | 20:30 | Hallucinations | Terminal | `15_hallucinations.py` | `python examples/15_hallucinations.py`, two `mini_llm.inference` commands |
| 14 | 22:00 | Summary and conclusion | Slides → Camera | `llm_workflow` (4 steps) | — |

Timestamps are targets for the edited video. Use them to pace yourself, not as hard limits.

---

## 3. Section by section

The **Say** text is in [youtube-transcript.md](youtube-transcript.md) under the same section number. Below is everything else you need.

### 1 · Introduction and hook — 00:00–01:30
- **Scene:** Camera.
- **Show:** nothing; talk to the lens.
- **Key point:** create curiosity. Ask where the answer "New Delhi" comes from, what "billions of parameters" means, and why AI is sometimes wrong.
- **Transition:** "First, let's understand what the three letters L, L, M mean." → switch to **Slides**.

### 2 · What is an LLM? — 01:30–02:30
- **Scene:** Slides.
- **Diagram:** `diagrams/builds/what_is_llm_step1–4.png`. Press Next once per card (Large, Language, Model), then once for the green banner.
- **Accuracy notes:**
  - Say "GPT-style" LLMs predict the next token. Mention in one sentence that other designs exist (encoder models such as BERT, encoder-decoder models such as T5).
  - "New Delhi = 2 tokens" is true *in our tokenizer*. Other tokenizers may split it differently.
- **Pause** after the banner appears, before the next section.

### 3 · Parameters: weights and bias — 02:30–04:30
- **Scene:** Slides → Code → Terminal.
- **Diagram:** `diagrams/builds/parameters_taxi_step1–4.png`:
  1. distance
  2. × weight
  3. + bias = AED 25
  4. parameter-count comparison
- **File:** `examples/01_weights_and_bias.py`
  - Highlight **lines 29–32**: `weight = 2.0`, `bias = 5.0`, `fare = weight * distance + bias`.
  - Then **lines 48–49**: the starting guesses, with `requires_grad=True`.
- **Run:** `python examples/01_weights_and_bias.py`
- **Explain these output values:**
  - `fare = … = 25.0`
  - `Initial guess: weight = 0.5000, bias = 0.0000`
  - `Final learned: weight = 2.0077, bias = 5.0154`
  - `Prediction for 10 km: 25.09`
- **Optional chart:** `diagrams/video/01_weights_and_bias.png`.
- **Key line:** "This model has 2 parameters. Our mini LLM has 30,461. A 7-billion-parameter model has about seven billion."
- **Transition:** "But an LLM works with text, not distances. So how does text become numbers?"

### 4 · Tokenization — 04:30–06:30
- **Scene:** Slides → Code → Terminal.
- **Diagram:** `diagrams/builds/tokenization_embeddings_step1.png` (tokens), then `_step2.png` (IDs). The IDs in the diagram come from the mini LLM's 61-token vocabulary (The = 51, capital = 57, …). The script uses its own 11-token vocabulary, so its IDs differ. Say: "Each tokenizer has its own numbering."
- **File:** `examples/02_tokenization.py`
  - Highlight **line 31** (vocabulary)
  - **lines 49–50** (`encode`)
  - **line 54** (`ids = encode(sentence)`)
- **Run:** `python examples/02_tokenization.py`
- **Explain:**
  - `Token IDs : [7, 8, 10, 5, 9, 6, 4]`
  - section 4: `The capital of <unk> is <unk>`
  - section 5: 7 words → 7 tokens with *this* tokenizer
- **Accuracy notes:**
  - Ours is a teaching tokenizer that works on whole words. Real LLMs use sub-word tokenizers.
  - Models generate tokens, not necessarily whole words.
- **Transition:** "Token IDs are just labels. The model needs something richer."

### 5 · Embeddings — 06:30–08:00
- **Scene:** Slides → Terminal.
- **Diagram:**
  - `tokenization_embeddings_step3.png` (vectors)
  - `_step4.png` (sub-word note)
  - optional: `diagrams/video/03_embedding_matrix.png`
- **Run:** `python examples/03_embeddings.py` and scroll to sections 1 and 6.
- **Explain:**
  - `Embedding matrix shape: (11, 8)`
  - `Trainable parameters : 11 x 8 = 88`
  - `cosine_similarity('India', 'Delhi') = -0.094`
  - `cosine_similarity('India', 'of') = -0.509`
- **Accuracy note:** these vectors are **random**. The similarities mean nothing yet; training is what makes similar tokens get similar vectors.
- **Transition:** "Now we have vectors. But one important thing is still missing: the order of the words."

### 6 · Positional information — 08:00–09:00
- **Scene:** Slides.
- **Diagram:** `diagrams/builds/positional_information_step1–3.png`.
- **Optional run:** `python examples/04_positional_information.py`. Point out `Identical? True` (without positions) and `Identical? False` (with positions).
- **Note:** the diagram counts positions from 1 for readability. The code counts from 0, as Python does.
- **Mention briefly:** many modern LLMs use a technique called RoPE. Same goal, different method.

### 7 · Transformer architecture — 09:00–10:30
- **Scene:** Slides.
- **Diagram:** `diagrams/builds/transformer_architecture_step1–3.png`:
  1. input
  2. the repeated block
  3. output
- **Key values:** embedding size 32, 4 attention heads, 2 blocks, context of 32 tokens, 30,461 parameters in the mini LLM.
- **Accuracy note:** "the model scores every *token in its vocabulary*", not "every word".
- **Optional run:** `python examples/07_transformer.py`, which prints the tensor shapes (B, T, 32) → … → (1, 5, 11).

### 8 · Self-attention — 10:30–12:00
- **Scene:** Slides.
- **Diagram:** `diagrams/builds/attention_it_dog_step1–3.png`:
  1. the sentence
  2. arrows from "it", with weights
  3. hidden future tokens and the summary line
- **Accuracy notes:**
  - Say clearly that **these weights are illustrative, written by hand**. They are not measured from a model.
  - Random, untrained attention does not show learned relationships.
  - The causal mask means "it" cannot look at "ate" or "food".
- **Optional:** `diagrams/video/06_attention_heatmap.png` shows a real computed (random) pattern next to the illustration. Its two titles say which is which.
- **No Q/K/V maths** in this video.

### 9 · Logits, softmax and sampling — 12:00–14:30
- **Scene:** Code → Terminal → Slides.
- **File:** `examples/08_logits_softmax_sampling.py`
  - Highlight **line 28** (`logits_dict`)
  - **line 49** (softmax)
  - **line 73** (temperature)
- **Run:** `python examples/08_logits_softmax_sampling.py`
- **Explain:**
  - `softmax : New=0.930  Cairo=0.046  Paris=0.017  Tokyo=0.006`
  - greedy: `argmax -> 'New'`
  - sampling: `New picked 920/1000`, `Cairo picked 45/1000`
  - `T=0.5: New=0.997` vs `T=5.0: New=0.423`
- **Chart:** `diagrams/video/08_logits_softmax_temperature.png`.
- **Accuracy notes:**
  - "Temperature is a common generation setting", not "in every AI app".
  - These logits are example numbers written into the script; they don't come from the trained model.
- **Skip on camera:** top-k and top-p. Mention them in one sentence as future-video topics.

### 10 · Training — 14:30–17:30 (the centrepiece)
- **Scene:** Slides → Code → Terminal → Slides.
- **Diagram:** `diagrams/builds/training_loop_step1–5.png`, one press per step while you name it.
- **File:** `examples/12_training.py`
  - Highlight **lines 33–42** (the 8 training sentences)
  - then **lines 104–108** (the five-line loop)
- **Run:** `python examples/12_training.py`
- **Explain these output values:**
  - `Total training pairs: 58 (from 8 sentences)`
  - `Trainable parameters: 28,186`. This model is smaller than the mini LLM because it has a smaller vocabulary.
  - Before training: every country → `'<unk> Delhi The UAE'`, `correct: 0/8`
  - `Initial loss: 3.4411` (close to random guessing: `ln(26) = 3.2581`)
  - `Final loss: 0.2895`
  - `Training time: 0.5 seconds` on the reference machine. Say "about half a second on my laptop".
  - After training: `correct: 8/8`
- **Chart:** `diagrams/video/12_training_loss.png`.
- **Accuracy notes:**
  - Training learns *parameters*; the parameters are then used to calculate logits.
  - Why the loss doesn't reach 0: after "The capital of", any of 8 countries can follow.
  - 8/8 on the training sentences shows **memorisation, not general knowledge**.

### 11 · Inference — 17:30–19:00
- **Scene:** Slides → Code → Terminal.
- **Diagram:** `diagrams/builds/training_vs_inference_step1–3.png`.
- **File:** `examples/13_inference.py`
  - Highlight **line 32** (`load_checkpoint`)
  - **line 40** (`model.eval()`)
  - **lines 46–47** (`with torch.no_grad(): logits = model(ids)`)
  - **line 65** (parameter check)
- **Run:** `python examples/13_inference.py`
- **Explain:**
  - top next token `New 0.9946`
  - `The capital of India is -> New Delhi`
  - `All 38 parameter tensors identical after inference: True`
  - `Any gradients stored? False`
- **Accuracy note:** "*Standard* inference does not update the parameters."

### 12 · Autoregressive generation — 19:00–20:30
- **Scene:** Slides → Terminal.
- **Diagram:** `diagrams/builds/autoregressive_generation_step1–3.png`.
- **Run:** `python examples/14_autoregressive_generation.py` and stop scrolling at section 1:
  ```
  Step 1  Input: 'The capital of India is'            Next token: New    (p=0.995)
  Step 2  Input: 'The capital of India is New'        Next token: Delhi  (p=0.995)
  Step 3  Input: 'The capital of India is New Delhi'  Next token: <eos>  (p=0.998)
  ```
  Optionally show section 3: with `max_new_tokens=1`, the answer is just `'New'`.
- **Then run:** `python -m mini_llm.inference "What is the capital of India?"`. The mini LLM was trained on question-and-answer lines, so it answers the original question: `New (0.997) → Delhi (0.998) → <eos>`, giving `Answer : New Delhi`.
- **Accuracy note:** "chatbots typically generate token by token", not "word by word".

### 13 · Hallucinations — 20:30–22:00
- **Scene:** Terminal.
- **Run:**
  ```bash
  python examples/15_hallucinations.py
  python -m mini_llm.inference "What is the capital of Brazil?"
  python -m mini_llm.inference "What is the capital of Delhi?"
  ```
- **Explain:**
  - Section 2 of example 15: Brazil, Spain and Kenya all become `<unk>`, so all three get `'Abu Dhabi'` with a first-token probability of 0.97.
  - Mini LLM, Brazil → `Moscow` (p = 0.605).
  - Mini LLM, Delhi → `Oslo` (p = 0.547). Every word is known, the question makes no sense, and the model still names a capital.
- **Accuracy notes:**
  1. `<unk>` is a limitation of **our toy tokenizer**.
  2. A token probability is **not** factual confidence.
  3. Our model was never trained to say "I don't know".
  4. Real LLMs can hallucinate even when they recognise every token, and even when the correct fact appeared in their training data.

### 14 · Summary and conclusion — 22:00–23:00
- **Scene:** Slides → Camera.
- **Diagram:** `diagrams/builds/llm_workflow_step1–4.png`. Step through it once quickly as the recap, then cut to **Camera** for the closing lines.

---

## 4. Statements to avoid

| Don't say | Say instead |
|-----------|-------------|
| "An LLM is a next-token predictor." | "A GPT-style LLM predicts the next token." |
| "It never writes New Delhi in one go." | "In our tokenizer, New Delhi is two tokens, so it takes two generation steps." |
| "The Transformer scores every word." | "The model gives a score to every token in its vocabulary." |
| "Chatbots stream word by word." | "Chatbots typically generate token by token." |
| "Temperature is in every AI app." | "Temperature is a common generation setting." |
| "Moscow with 61% confidence." | "The model gave the token Moscow a probability of 61%." |
| "The model has no way to say I don't know." | "Our toy model was not trained to say I don't know." |
| "Inference never changes weights." | "Standard inference does not update the model's weights." |
| "Training learns the scores." | "Training learns parameters, and the parameters are used to calculate the scores." |
| "Random attention means nothing." | "Random attention does not show learned relationships." |
| "The model knows / understands the capital." | "The model gives a high probability to 'New' after this text." |
| "8 out of 8 — it's smart now." | "It memorised these 8 training sentences." |
| "Hallucinations happen because of unknown words." | "Unknown words are a limit of our toy tokenizer. Real LLMs hallucinate for other reasons too." |

## 5. Before you publish

- [ ] Every command in section 2 ran without errors on the recording day.
- [ ] The numbers on screen match the transcript. If anything differs, use what's on *your* screen.
- [ ] The face camera doesn't cover any terminal text you talk about.
- [ ] The repository link in the description works.
