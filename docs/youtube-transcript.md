# Transcript — How LLMs Actually Work (Beyond the Prompt, video 1)

How to read this:
- **[SCENE: …]** = switch OBS scene.
- **[NEXT]** = press the slide-show hotkey to reveal the next diagram step.
- **[RUN]** = run the command shown.
- **[PAUSE]** = stop for about two seconds; it gives you a clean cut point for iMovie.

The numbers come from verified runs (see [youtube-demo-guide.md](youtube-demo-guide.md)). If your screen shows a different number, say the number on your screen.

Spoken length: about 2,650 words. That is roughly 20 minutes at a relaxed 130 words per minute; the demos and pauses bring it to about 23.

---

## 1 · Introduction and hook (00:00–01:30)

**[SCENE: Camera]**

Hi everyone! Welcome to Beyond the Prompt.

My name is Siva, and I'm a software engineer.

We use AI applications like ChatGPT almost every day. But have you ever wondered what actually happens behind the scenes?

For example, when I ask, "What is the capital of India?", the answer is "New Delhi".

But how does the model produce that answer?

Where is this information stored?

What are these "billions of parameters" that everyone talks about?

And why do AI models sometimes give wrong answers?

To understand this, I built a tiny language model using Python and PyTorch.

We are going to train it on my laptop, and watch it learn to answer our question.

No external AI APIs. No GPU. Just my laptop.

By the end of this video, you will understand the basic ideas behind modern large language models.

Let's get started!

**[PAUSE]**

---

## 2 · What is an LLM? (01:30–02:30)

**[SCENE: Slides — what_is_llm]**

First, what does LLM mean? It stands for Large Language Model. Let's take the three words one by one.

**[NEXT]** *(Large)*

"Large" means the model has a huge number of learned numbers. We call these numbers parameters. Big models have billions of them. The mini model we build today has 30,461.

**[NEXT]** *(Language)*

"Language" means it works with text. But it doesn't read text the way we do. It splits text into small pieces called tokens. In our simple tokenizer, "New Delhi" is two tokens: "New" and "Delhi".

**[NEXT]** *(Model)*

And "Model" means a mathematical function. Text goes in. Numbers come out. Those numbers say how likely each possible next token is.

**[NEXT]** *(banner)*

Models like GPT work in a very specific way. They predict one next token. They add it to the text. And then they repeat. We call these GPT-style, or autoregressive, language models. There are other designs too, but today we focus on this one, because it's the design behind popular chat assistants like ChatGPT.

**[PAUSE]**

---

## 3 · Parameters: weights and bias (02:30–04:30)

So what exactly is a parameter? Let's start with something simple. A taxi fare.

**[SCENE: Slides — parameters_taxi]**

**[NEXT]** *(distance)*

Imagine a taxi ride of 10 kilometres.

**[NEXT]** *(weight)*

The taxi charges 2 dirhams per kilometre. This number is called the **weight**. It tells us how much the input matters.

**[NEXT]** *(bias and fare)*

There is also a starting charge of 5 dirhams. This number is called the **bias**. So the fare is 2 times 10, plus 5. That's 25 dirhams.

**[SCENE: Code — 01_weights_and_bias.py, highlight lines 29–32]**

Here is the same thing in Python. Weight is 2. Bias is 5. Fare equals weight times distance, plus bias.

But here is the interesting part. What if we don't know the weight and the bias? What if we only have old taxi receipts?

**[highlight lines 48–49]**

We start with wrong guesses. Weight 0.5, bias 0. Then we let PyTorch learn the right values from the data.

**[SCENE: Terminal]** **[RUN]** `python examples/01_weights_and_bias.py`

Look at the result. It started at 0.5 and 0. After training, the weight is 2.0077, and the bias is 5.0154. Very close to 2 and 5! The small difference comes from noise in the data. And the prediction for 10 kilometres is 25.09.

**[SCENE: Slides — parameters_taxi]** **[NEXT]** *(comparison)*

So this tiny taxi model has two parameters: one weight and one bias. Our mini language model has 30,461 parameters. And a "7B" model has about seven billion. The maths is more complex, but the basic idea is the same. Training means finding good values for these numbers.

**[PAUSE]**

---

## 4 · Tokenization (04:30–06:30)

But a language model works with text, not kilometres. And computers only understand numbers. So how do we turn text into numbers?

**[SCENE: Slides — tokenization_embeddings, step 1]**

The first step is called tokenization. We split the sentence into tokens. Here, "The capital of India is New Delhi" becomes seven tokens.

**[NEXT]** *(IDs)*

Then every token gets an ID number from a list called the vocabulary. Think of it like an index at the back of a book.

**[SCENE: Code — 02_tokenization.py, highlight line 31, then lines 49–50]**

In the code, the vocabulary is just a list of words. And encode looks up each word and returns its number. If a word is not in the list, we use a special token called "unk", which means unknown.

**[SCENE: Terminal]** **[RUN]** `python examples/02_tokenization.py`

Here is our sentence as numbers: 7, 8, 10, 5, 9, 6, 4. *(The IDs on the slide are different, because each tokenizer has its own numbering.)*

And look at this part. "The capital of Brazil is Brasilia". Brazil and Brasilia are not in our small vocabulary. So both become "unk". The information is simply lost. Remember this. We will come back to it at the end.

One important point. This is a teaching tokenizer: one word becomes one token. Real LLMs use sub-word tokenizers. A long word can be split into several smaller pieces. So models generate tokens, and a token is not always a full word.

**[PAUSE]**

---

## 5 · Embeddings (06:30–08:00)

Now we have numbers. But is the number 5 enough to describe "India"? Not really. It's just a label. If I sorted the vocabulary differently, India could be number 50.

**[SCENE: Slides — tokenization_embeddings, step 3]**

So the model turns every ID into a list of numbers, called a vector. This step is called an embedding.

**[SCENE: Terminal]** **[RUN]** `python examples/03_embeddings.py`

Here the embedding table has 11 rows, one for each token, and 8 columns. So 11 times 8 is 88 numbers. And all of them can be learned.

Now look at this. The similarity between "India" and "Delhi" is minus 0.09. The similarity between "India" and "of" is minus 0.51. Does that mean anything? No! These vectors are random. The model hasn't learned anything yet. During training, these numbers slowly change, so that tokens used in similar ways get similar vectors.

**[SCENE: Slides]** **[NEXT]** *(sub-word note)*

Again: our tokenizer uses whole words. Real LLMs use sub-word pieces.

**[PAUSE]**

---

## 6 · Positional information (08:00–09:00)

**[SCENE: Slides — positional_information]**

Now, a quick but important problem.

**[NEXT]** *(Dog bites man)*

"Dog bites man."

**[NEXT]** *(Man bites dog)*

"Man bites dog."

Same three words. But a very different story! The order changes the meaning.

Embeddings describe each token. But they don't say where the token is in the sentence. So the model also needs positional information.

**[NEXT]** *(formula)*

In our model, we simply add a position vector to each token vector. Now "dog" at the start and "dog" at the end look different to the model. Many modern LLMs use a different method called RoPE, but the goal is the same: let the model know the order of the tokens.

**[PAUSE]**

---

## 7 · Transformer architecture (09:00–10:30)

So now we have vectors that know what each token is and where it is. What happens next?

**[SCENE: Slides — transformer_architecture, step 1]**

The vectors go into a Transformer. That's the "T" in GPT.

**[NEXT]** *(the block)*

A Transformer is a stack of blocks. Each block does two main jobs. First, attention: the tokens share information with each other. We'll look at that in a minute. Second, a feed-forward network: each token is processed on its own.

There are also two helpers. Residual connections add the input back, so useful information isn't lost. And layer normalisation keeps the numbers in a stable range. Our model has two of these blocks.

**[NEXT]** *(output)*

At the end, the model gives a score to every token in its vocabulary. These scores are called logits. And the scores at the last position are the scores for the next token.

**[PAUSE]**

---

## 8 · Self-attention (10:30–12:00)

**[SCENE: Slides — attention_it_dog, step 1]**

Let's look at attention with a simple sentence. "The dog was hungry, so it ate food."

What does "it" refer to? For us, it's easy. The dog! But how can a model know that?

**[NEXT]** *(arrows and weights)*

Self-attention lets the word "it" look back at the earlier words, and decide how much information to take from each one. Here, "it" takes 70% from "dog", and only a little from the others.

But please note: **these numbers are an illustration. I wrote them by hand.** They are not measured from a real model. A random, untrained model does not show this kind of relationship. A model has to learn it during training.

**[NEXT]** *(hidden future tokens)*

Also notice that "it" cannot look at "ate" or "food". Those words come later. When a GPT-style model predicts the next token, it is not allowed to look into the future. This is called the causal mask.

So the new vector for "it" carries information about the dog. That's how the model can use context instead of looking at every word alone.

**[PAUSE]**

---

## 9 · Logits, softmax and sampling (12:00–14:30)

So the model produces scores. How do we turn scores into an answer?

**[SCENE: Code — 08_logits_softmax_sampling.py, highlight line 28]**

Imagine the model has just read "The capital of India is". Here are some example scores: New 5, Cairo 2, Paris 1, Tokyo 0. I wrote these numbers in the script for the demo.

These raw scores are called logits. They are not probabilities yet.

**[highlight line 49]**

A function called softmax turns them into probabilities that add up to one.

**[SCENE: Terminal]** **[RUN]** `python examples/08_logits_softmax_sampling.py`

After softmax: New is 93%. Cairo is 4.6%. Paris 1.7%. Tokyo 0.6%.

Now we must choose one token. The simplest way is greedy decoding: always take the highest one. That gives "New", every time.

Another way is sampling. It's like rolling a weighted dice. We sampled 1,000 times: "New" came up 920 times. But "Cairo" still came up 45 times! So sampling gives variety, but it can also pick a wrong token.

**[SCENE: Slides — video/08_logits_softmax_temperature.png]**

And here is temperature, a common generation setting. With a low temperature, 0.5, "New" goes up to 99.7%. The model becomes more predictable. With a high temperature, 5, "New" drops to 42%. The choice becomes much more random.

There are other methods too, called top-k and top-p. We'll cover those in a future video.

**[PAUSE]**

---

## 10 · Training (14:30–17:30)

Now the most important question. Where do good scores come from? The answer is training.

**[SCENE: Code — 12_training.py, highlight lines 33–42]**

Here is our training data. Just eight sentences. "The capital of India is New Delhi". "The capital of Egypt is Cairo". And so on.

From these sentences, we make practice questions. For example: after "The capital of India is", the next token should be "New". After "New", it should be "Delhi". Eight sentences give us 58 of these practice examples.

**[SCENE: Slides — training_loop]**

Training is a loop with five steps.

**[NEXT]** Step one: clear the old gradients. I'll explain gradients in a second.
**[NEXT]** Step two: the forward pass. The model makes its predictions.
**[NEXT]** Step three: calculate the loss. The loss is one number that says how wrong the predictions are. If the model gives a low probability to the correct token, the loss is high.
**[NEXT]** Step four: backpropagation. For every parameter, it calculates a gradient. A gradient tells us which direction to change that parameter to reduce the loss.
**[NEXT]** Step five: the optimizer updates the parameters a little bit. And then we repeat.

**[SCENE: Code — highlight lines 104–108]**

And here are those five steps in code. Just five lines. This loop is the heart of training, even for very large models.

**[SCENE: Terminal]** **[RUN]** `python examples/12_training.py`

Look at the predictions before training. For every country, the model says the same thing: "unknown, Delhi, The, UAE". Zero out of eight. Complete nonsense, because the parameters are random.

The starting loss is 3.44. That's close to random guessing.

Now watch the loss go down... And done! On my laptop, that took about half a second. The final loss is 0.29.

And now the predictions. India: New Delhi. Egypt: Cairo. UAE: Abu Dhabi. Eight out of eight!

**[SCENE: Slides — video/12_training_loss.png]**

Here is the loss going down. And here's something important. The code didn't change. The architecture didn't change. Only the numbers inside the model changed. Training learned the parameters, and the parameters are used to calculate the scores.

Two honest notes. First, why didn't the loss reach zero? After "The capital of", the next word could be any of the eight countries. No model can guess which one. So there's always some uncertainty left.

Second, eight out of eight on the training sentences does not mean the model is smart. It memorised these eight facts. Memorising is not the same as understanding.

**[PAUSE]**

---

## 11 · Inference (17:30–19:00)

We trained the model and saved it to a file. Now, what happens when someone asks a question?

**[SCENE: Slides — training_vs_inference]**

**[NEXT]** Training: we have training data, we predict and calculate the loss, we update the parameters, and we save the model.

**[NEXT]** Inference: a user asks a question, we load the trained model, we calculate predictions, and we generate an answer.

**[SCENE: Code — 13_inference.py, highlight line 32, then 40, then 46–47]**

Here we load the saved model. Then two important lines. `model.eval()` switches the model into evaluation mode. And `torch.no_grad()` tells PyTorch not to track gradients, because we are not going to learn anything.

**[SCENE: Terminal]** **[RUN]** `python examples/13_inference.py`

The top prediction after "The capital of India is" is "New", with a probability of 99.5%. The full answer is "New Delhi".

And look at this line: "All 38 parameter tensors identical after inference: True." The model did all the calculations again, but it did not change any parameter.

**[SCENE: Slides]** **[NEXT]**

So standard inference does not update the model's weights. When you chat with an AI assistant, the model is not re-training itself on your message while it answers.

**[PAUSE]**

---

## 12 · Autoregressive generation (19:00–20:30)

But wait. "New Delhi" is two tokens. And the model only predicts one token at a time. So how do we get the full answer?

**[SCENE: Slides — autoregressive_generation]**

**[NEXT]** Step one. Input: "The capital of India is". The model predicts "New".
**[NEXT]** Step two. We add "New" to the input, and run the model again. Now it predicts "Delhi".
**[NEXT]** Step three. We add "Delhi", and run it again. Now it predicts a special token called "end of sequence". That means: stop.

**[SCENE: Terminal]** **[RUN]** `python examples/14_autoregressive_generation.py`

And here it is, really happening. Step one: "New", probability 0.995. Step two: "Delhi", 0.995. Step three: end of sequence, 0.998. This step-by-step process is called autoregressive generation. It's also why chat assistants show their answer a little at a time. They typically generate it token by token.

Now, our original question was "What is the capital of India?" That model never saw a question. So I trained a second mini model that also has question-and-answer examples.

**[RUN]** `python -m mini_llm.inference "What is the capital of India?"`

"New", then "Delhi", then stop. The answer is New Delhi. A model learns the formats it is trained on.

**[PAUSE]**

---

## 13 · Hallucinations (20:30–22:00)

So far, everything looks great. But what happens when we ask something the model has never seen?

**[SCENE: Terminal]** **[RUN]** `python examples/15_hallucinations.py`

India, Japan, UAE: all correct. Those were in the training data.

Now Brazil, Spain and Kenya. The model answers "Abu Dhabi" for all three! Why? Because those words are not in our small vocabulary. All three become the same "unknown" token. So the model sees exactly the same input three times.

**[RUN]** `python -m mini_llm.inference "What is the capital of Brazil?"`

The bigger mini model says "Moscow". It gave that token a probability of 61%. But please remember: a probability for a token is not the same as being 61% sure about a fact.

**[RUN]** `python -m mini_llm.inference "What is the capital of Delhi?"`

And here, every word is known. But the question makes no sense. Delhi is not a country. The model still answers "Oslo". I did not program these mistakes. This is the real output of the model.

So why does this happen? A language model is trained to produce a likely next token, not a true one. It always produces some token. And our toy model was never trained to say "I don't know".

Now, an important difference. The "unknown word" problem comes from our simple tokenizer. Real LLMs don't have that exact problem. But they can still hallucinate: when a fact was rare or missing in their training data, and sometimes even when the correct fact was there. That's why techniques like retrieval, and checking answers against trusted sources, are so important.

**[PAUSE]**

---

## 14 · Summary and conclusion (22:00–23:00)

**[SCENE: Slides — llm_workflow]**

Let's put it all together.

**[NEXT]** Our question is split into tokens, and every token gets an ID.
**[NEXT]** The IDs become vectors, with position information, and go through the Transformer blocks.
**[NEXT]** The model gives a score to every token in its vocabulary. Softmax turns the scores into probabilities. And we pick a token: "New".
**[NEXT]** Then we add it, and repeat. "New", "Delhi", stop. "New Delhi".

**[SCENE: Camera]**

And training is how the model learns its parameters. The same five-line loop, repeated again and again.

Today, we built a tiny GPT-style model with just 30,000 parameters. Real models are hundreds of thousands to millions of times bigger, and they use much more data and many more techniques. But the basic ideas are the same ones you saw today.

All the code is free, and the link is in the description. You can run every example on your own laptop. No API keys needed.

In the next videos, we'll go deeper. How does a neural network really learn? And how does attention actually work?

If this video helped you understand LLMs a little better, please like, subscribe, and tell me in the comments which topic you want next.

Thank you for watching Beyond the Prompt. See you in the next video!
