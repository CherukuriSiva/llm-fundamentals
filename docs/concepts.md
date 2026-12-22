# LLM concepts in plain English

Every concept follows one running example: **"What is the capital of India?" → "New Delhi"**.
Each section points to the script that demonstrates it. The expected output shown is what the script actually printed on Apple Silicon with Python 3.14 and PyTorch 2.16.

Contents:
1. Weights and bias
2. Tokenization
3. Embeddings
4. Positional information
5. Neural network
6. Self-attention
7. Transformer
8. Logits, softmax and sampling
9. Loss function
10. Backpropagation
11. Optimizer
12. Training
13. Inference
14. Autoregressive generation
15. Hallucinations

---

## 1. Weights and bias — `examples/01_weights_and_bias.py`

**What is it?** The simplest model: `output = weight × input + bias`. The weight says how strongly the input matters. The bias is the starting value when the input is zero.

**Why is it needed?** Every layer of every neural network, including an LLM, is built from this operation repeated millions of times. "Training a model" means finding good weights and biases.

**Real-world example.** A taxi fare is a base fare of 5 plus 2 per km. A 10 km ride costs 2 × 10 + 5 = 25.

**Python implementation.**
```python
w = torch.tensor(0.5, requires_grad=True)   # wrong starting guess
b = torch.tensor(0.0, requires_grad=True)
loss = ((w * distances + b - fares) ** 2).mean()
loss.backward(); optimizer.step()           # repeated 2000 times
```

**Expected output.**
```text
fare = weight * distance + bias = 2.0 * 10.0 + 5.0 = 25.0
Initial guess: weight = 0.5000, bias = 0.0000
Final learned:  weight = 2.0077, bias = 5.0154
```
The model recovered the hidden rule (2 and 5) from ten noisy rides.

**How it relates to real LLMs.** GPT-style models have billions of these numbers, which together are called *parameters*. Our mini LLM has 30,461.

---

## 2. Tokenization — `examples/02_tokenization.py`

**What is it?** Splitting text into pieces (tokens) and giving each piece an integer ID.

**Why is it needed?** Neural networks only process numbers.

**Real-world example.** It works like an index at the back of a book: every word gets a number.

**Python implementation.**
```python
vocab = ["<pad>", "<unk>", "<bos>", "<eos>"] + sorted(set(words))
token_to_id = {t: i for i, t in enumerate(vocab)}
ids = [token_to_id.get(w, token_to_id["<unk>"]) for w in words]
```

**Expected output.**
```text
Tokens    : ['The', 'capital', 'of', 'India', 'is', 'New', 'Delhi']
Token IDs : [7, 8, 10, 5, 9, 6, 4]
"The capital of Brazil is Brasilia" -> The capital of <unk> is <unk>
```

**How it relates to real LLMs.** Our tokenizer works on whole words, which is only suitable for teaching. Real LLMs use subword algorithms (BPE, WordPiece, SentencePiece) with vocabularies of 30k to 200k+ pieces. They can spell any word from smaller pieces, so they never lose a word entirely the way `<unk>` does. "New Delhi" is two tokens, so the model has to produce it in two steps.

---

## 3. Embeddings — `examples/03_embeddings.py`

**What is it?** A lookup table (`nn.Embedding`) that turns each token ID into a vector of numbers that can be learned.

**Why is it needed?** An ID is only a label. "India" = 5 and "New" = 6 being close numbers means nothing. Vectors can encode similarity: tokens used in similar ways end up with similar vectors after training.

**Real-world example.** Describing a city by many measurements (size, climate, location) instead of by its row number in a spreadsheet.

**Python implementation.**
```python
embedding = nn.Embedding(num_embeddings=11, embedding_dim=8)
vector = embedding(torch.tensor([5]))     # row 5 of the matrix
```

**Expected output.**
```text
Embedding matrix shape: (11, 8)
Trainable parameters  : 11 x 8 = 88
cosine_similarity('India', 'Delhi') = -0.094
cosine_similarity('India', 'of')    = -0.509
```
These similarities are **random**. Before training, the vectors contain no meaning.

**How it relates to real LLMs.** Real models use thousands of dimensions per token. Embedding tables are among the largest single weight matrices in a model.

---

## 4. Positional information — `examples/04_positional_information.py`

**What is it?** Extra information added to each token's vector that says where the token sits in the sequence.

**Why is it needed?** "Dog bites man" and "Man bites dog" contain the same tokens. Attention on its own is order-blind, so without positions both sentences look identical.

**Real-world example.** Seat numbers at a theatre: the same people in different seats make a different arrangement.

**Python implementation.**
```python
position_embedding = nn.Embedding(context_length, embedding_dim)
x = token_embedding(ids) + position_embedding(torch.arange(len(ids)))
```

**Expected output.**
```text
Without position: Identical? True   <- the model cannot tell who bit whom
With position:    Identical? False  <- now the order changes the result
```

**How it relates to real LLMs.** GPT-2 used learned positions like ours. The original Transformer used fixed sine waves. Many modern LLMs (for example Llama) use **RoPE**, which rotates query and key vectors by an angle that depends on position, so attention responds to the *relative* distance between tokens.

---

## 5. Neural network — `examples/05_neural_network.py`

**What is it?** Layers of weights and biases with activation functions between them. Data flows forwards through the layers (*forward propagation*) and becomes a prediction.

**Why is it needed?** A single `w*x + b` can only draw straight lines. Stacking layers with non-linear activations (ReLU, GELU) lets the network represent complex patterns.

**Real-world example.** An assembly line where each station transforms the product a little.

**Python implementation.**
```python
x = embedding(token_id)          # (1, 4)
x = F.relu(hidden(x))            # (1, 6)  = max(0, x W^T + b)
logits = output(x)               # (1, 11) one score per vocabulary token
```

**Expected output.**
```text
embedding: 11 x 4 = 44 | hidden: 4x6 + 6 = 30 | output: 6x11 + 11 = 77 | total 151
Prediction after 'is': '<pad>' (p = 0.204)   <- untrained, so random
```

**How it relates to real LLMs.** The "feed-forward" part of every Transformer block is exactly this: Linear, then activation, then Linear.

---

## 6. Self-attention — `examples/06_self_attention.py`

**What is it?** A way for each token to build a new vector from a weighted mix of the other tokens' vectors. Each token creates:
- a **Query**: what am I looking for?
- a **Key**: what do I contain?
- a **Value**: what do I pass on?

The weights are `softmax(Q·Kᵀ / √d)`.

**Why is it needed?** To understand "it" in "The dog was hungry so it ate food", the model needs information from "dog". Attention is the mechanism that moves information between positions.

**Real-world example.** A library search. Your query is matched against book labels (keys), and you read the matching books' contents (values).

**Python implementation.**
```python
scores = Q @ K.T / math.sqrt(d)                   # every token vs every token
scores = scores.masked_fill(~causal_mask, -inf)   # cannot look at the future
weights = F.softmax(scores, dim=-1)               # each row sums to 1
output = weights @ V                              # weighted sum of values
```

**Expected output.** A lower-triangular 8×8 attention matrix (`diagrams/06_attention_heatmap.png`). The manual result matches `F.scaled_dot_product_attention(..., is_causal=True)`.

**Important.** The computed weights come from *random, untrained* projections and mean nothing. The heatmap puts them next to a clearly labelled *hand-written illustration* of what a trained head *might* learn ("it" → "dog"). Only training creates such patterns.

**How it relates to real LLMs.** Real models run many attention heads in parallel in every layer. A **causal mask** is what makes a model a next-token predictor. Dividing by √d keeps the softmax from saturating.

---

## 7. Transformer — `examples/07_transformer.py`, `mini_llm/model.py`

**What is it?** The architecture of GPT-style LLMs:
1. token + position embeddings
2. N blocks of [LayerNorm → masked self-attention → add residual → LayerNorm → feed-forward → add residual]
3. final LayerNorm
4. output projection to one score per vocabulary token

**Why is it needed?** Attention mixes information *between* tokens, and the feed-forward network processes *each* token. Residual connections and LayerNorm keep training stable as layers stack up.

**Real-world example.** A meeting, repeated a few times: everyone first listens to the others (attention), then thinks alone (feed-forward).

**Expected output (shapes for "The capital of India is").**
```text
input token IDs            (1, 5)
token + position           (1, 5, 32)
split into 4 heads         (1, 4, 5, 8)
attention weights          (1, 4, 5, 5)
expand 4x + GELU           (1, 5, 128)
logits                     (1, 5, 11)
TOTAL parameters           27,211
```

**How it relates to real LLMs.** Ours has 2 layers, 32 dimensions and 4 heads. Large models have about 100 layers, more than 10,000 dimensions and dozens of heads, but the blocks are the same idea.

---

## 8. Logits, softmax and sampling — `examples/08_logits_softmax_sampling.py`

**What is it?**
- **Logits:** the model's raw scores for every token.
- **Softmax:** turns logits into probabilities, `exp(logit) / sum(exp(logits))`.
- **Decoding strategy:** picks one token from those probabilities.

**Why is it needed?** The model outputs a distribution, but we need one token.

**Real-world example.** A weather forecast says 93% sun. You still decide whether to bring an umbrella.

**Expected output.**
```text
softmax : New=0.930  Cairo=0.046  Paris=0.017  Tokyo=0.006
T=0.5   : New=0.997 ...         (sharper)
T=5.0   : New=0.423  Cairo=0.232  Paris=0.190  Tokyo=0.155   (flatter)
Top-K=2 : keep ['New', 'Cairo']
Top-P=0.9: keep ['New']
```

- **Greedy:** always the top token, so the output is deterministic.
- **Sampling:** draws at random from the distribution.
- **Temperature:** divides the logits by T before softmax. Low T is safer; high T is more varied and more error-prone.
- **Top-K:** keeps only the K most likely tokens.
- **Top-P:** keeps the smallest set of tokens whose probabilities add up to at least P.

**How it relates to real LLMs.** These are the "temperature" and "top_p" settings exposed by LLM APIs.

---

## 9. Loss function — `examples/09_loss_function.py`

**What is it?** One number that measures how wrong a prediction was. For next-token prediction this is **cross-entropy**: `loss = -log(probability given to the correct token)`.

**Why is it needed?** Training needs something to minimise.

**Real-world example.** A quiz that also scores your confidence: being confidently wrong costs the most.

**Expected output.**
```text
Model predicts 'Cairo' (p=0.91), correct is 'New' (p=0.045) -> loss 3.0938
p(correct) 10% -> 2.3026 | 50% -> 0.6931 | 90% -> 0.1054 | 99% -> 0.0101
```

**How it relates to real LLMs.** LLM pre-training minimises exactly this loss, averaged over trillions of tokens. A random guess over V tokens scores ln(V). Our 26-token model started at 3.44, close to ln 26 = 3.26.

---

## 10. Backpropagation — `examples/10_backpropagation.py`

**What is it?** `loss.backward()` uses the chain rule to compute, for every parameter, how much the loss would change if that parameter changed. That quantity is the **gradient**.

**Why is it needed?** Gradients tell us which direction to move each parameter.

**Real-world example.** Tasting a soup and working out how much each ingredient is responsible for it being too salty.

**Expected output.**
```text
prediction 17, actual 25, loss 64
weight.grad = -160.0   (= 2 * (17-25) * 10)
bias.grad   = -16.0
Increase weight by 0.001: loss change -0.1599, predicted -0.1600
weight is still 1.5, bias is still 2.0
```

**Key point.** Backpropagation **only computes gradients. It does not change any parameter.**

**How it relates to real LLMs.** The same call computes one gradient for each of billions of parameters.

---

## 11. Optimizer — `examples/11_optimizer.py`

**What is it?** The rule that uses gradients to update parameters. Plain SGD: `new = old - learning_rate × gradient`.

**Why is it needed?** It is the step that actually learns.

**Real-world example.** Walking downhill in fog: feel the slope (the gradient), then take a small step (the learning rate) downhill.

**Expected output.**
```text
new_w = 1.5 - 0.001 * (-160.0) = 1.6600   (manual)
after optimizer.step(): w = 1.6600        (matches)
after 2nd backward without zero_grad: w.grad = -320.0  <- accumulated!
```

**Why `zero_grad()`?** PyTorch *adds* new gradients to old ones. If you don't clear them every step, updates use stale, growing gradients.

**How it relates to real LLMs.** LLMs use **Adam/AdamW**, which adapt the step size for each parameter. The mini LLM uses Adam.

---

## 12. Training — `examples/12_training.py`, `mini_llm/train.py`

**What is it?** Repeating forward → loss → backward → step over the data until predictions improve.

**How sentences become training examples.** Every position predicts the next token:
```text
<bos> The capital of India is        -> New
<bos> The capital of India is New    -> Delhi
<bos> The capital of India is New Delhi -> <eos>
```
Eight sentences give 58 training pairs.

**Python implementation.**
```python
optimizer.zero_grad()
logits = model(inputs)
loss = loss_function(logits, targets)
loss.backward()
optimizer.step()
```

**Expected output.**
```text
Initial predictions: every country -> '<unk> Delhi The UAE'   correct: 0/8
Initial loss 3.4411
Final loss 0.2895
Final predictions: correct: 8/8   (India -> New Delhi, UAE -> Abu Dhabi, ...)
```

**Why doesn't the loss reach 0?** After "The capital of", any of 8 countries can follow, and nothing in the context says which. That position has an irreducible loss of ln 8 ≈ 2.08. The answer tokens after "is" *are* predictable, and the model gets them right.

**How it relates to real LLMs.** Pre-training is this loop over trillions of tokens on thousands of GPUs. Instruction tuning then trains on question → answer examples, which is why our mini LLM includes "What is the capital of X? Y" lines.

---

## 13. Inference — `examples/13_inference.py`, `mini_llm/inference.py`

**What is it?** Using a trained model to make predictions without changing it.

**Python implementation.**
```python
model.eval()                 # turn off training-only behaviour (dropout)
with torch.no_grad():        # no gradient bookkeeping: faster, less memory
    logits = model(ids)
```

**Expected output.**
```text
Top next token after 'The capital of India is': New 0.9946
The capital of India is -> New Delhi
All 38 parameter tensors identical after inference: True
```

**How it relates to real LLMs.** Every chat message you send runs inference. Standard inference does **not** update the model's weights.

---

## 14. Autoregressive generation — `examples/14_autoregressive_generation.py`

**What is it?** Generating text one token at a time. Each new token is appended to the input, and the model is run again.

**Why is it needed?** The model only predicts the *next* token. Longer answers come from a loop.

**Expected output (real model probabilities).**
```text
Step 1  Input: 'The capital of India is'           Next token: New    (p=0.995)
Step 2  Input: 'The capital of India is New'       Next token: Delhi  (p=0.995)
Step 3  Input: 'The capital of India is New Delhi' Next token: <eos>  (p=0.998)
```
Generation stops at `<eos>` or at `max_new_tokens`. With `max_new_tokens=1` the answer is just "New". At temperature 3.0, sampling produced "New Italy" and "New Berlin Dhabi": one unlucky early token derails the rest.

**How it relates to real LLMs.** This is why chatbots stream their answers word by word. Real systems cache past keys and values (a "KV cache") so they don't recompute the whole prompt each step.

---

## 15. Hallucinations — `examples/15_hallucinations.py`

**What is it?** Fluent, plausible output that is wrong.

**Why does it happen?** A language model is trained to produce *likely* tokens, not *true* ones. It always outputs a probability distribution, so it always produces *something*, even with no relevant knowledge.

**Real-world example.** A student who never studied a topic, guessing a confident-sounding answer on an exam.

**Expected output (actual model behaviour, nothing hardcoded).**
```text
The capital of India is   -> 'New Delhi'   (p=0.99)
The capital of Brazil is  -> 'Abu Dhabi'   (p=0.97)   Brazil -> <unk>
The capital of Spain is   -> 'Abu Dhabi'   (p=0.97)   same <unk> input, same answer
The capital of Paris is   -> 'New Delhi'   (p=0.94)   nonsense question, confident answer
What is the capital of India?  -> ''  (immediate <eos>: format never seen)
```
With the full mini LLM:
- `What is the capital of Brazil?` → **Moscow**. The model gives that token a probability of 0.61, which is not the same as being 61% sure of a fact. Brazil is `<unk>` here, which is a limitation of the toy tokenizer.
- `What is the capital of Delhi?` → **Oslo** (p = 0.55). Every word is known, but the question doesn't make sense, and the model still produces a capital.

**How it relates to real LLMs.** The `<unk>` problem belongs to our toy tokenizer; real LLMs represent every word with subword tokens. They still hallucinate: when a fact was rare or missing in training, and sometimes even when the correct fact did appear in the training data. Also, correct answers on training data can mean memorisation rather than generalisation. Common mitigations: retrieval (RAG), training the model to say "I don't know", and checking answers against trusted sources.
