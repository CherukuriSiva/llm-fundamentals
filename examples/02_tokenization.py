"""Example 2: Tokenization, turning text into numbers.

Neural networks only process numbers. A tokenizer splits text into pieces
(tokens) and gives each piece an integer ID.

NOTE: This is an EDUCATIONAL word-level tokenizer. Real LLMs use subword
algorithms such as Byte-Pair Encoding (BPE), WordPiece or SentencePiece, so
they can represent any word, even ones never seen in training.

Run: python examples/02_tokenization.py
"""

import re


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def split_words(text: str) -> list[str]:
    # \w+ = a run of letters/digits; [^\w\s] = a single punctuation character
    return re.findall(r"\w+|[^\w\s]", text)


sentence = "The capital of India is New Delhi"

# ---------------------------------------------------------------------------
section("1. Build a vocabulary")
special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
words = sorted(set(split_words(sentence)))
vocab = special_tokens + words  # position in this list = token ID
token_to_id = {token: i for i, token in enumerate(vocab)}
id_to_token = {i: token for token, i in token_to_id.items()}
print("Vocabulary (token -> ID):")
for token, i in token_to_id.items():
    print(f"  {i:2d}: {token}")
print("""
Special tokens:
  <pad> fills empty slots so sentences in a batch have the same length
  <unk> stands in for any word that is not in the vocabulary
  <bos> marks the beginning of a sequence
  <eos> marks the end; the model learns to output it when it is done""")


# ---------------------------------------------------------------------------
section("2. Encoding: text -> token IDs")


def encode(text: str) -> list[int]:
    return [token_to_id.get(word, token_to_id["<unk>"]) for word in split_words(text)]


tokens = split_words(sentence)
ids = encode(sentence)
print(f"Text      : {sentence}")
print(f"Tokens    : {tokens}")
print(f"Token IDs : {ids}")
for token, i in zip(tokens, ids):
    print(f"  {token:8} -> {i}")


# ---------------------------------------------------------------------------
section("3. Decoding: token IDs -> text")


def decode(token_ids: list[int]) -> str:
    return " ".join(id_to_token[i] for i in token_ids)


print(f"IDs     : {ids}")
print(f"Decoded : {decode(ids)}")
assert decode(ids) == sentence

# ---------------------------------------------------------------------------
section("4. Unknown words")
other = "The capital of Brazil is Brasilia"
print(f"Text      : {other}")
print(f"Token IDs : {encode(other)}")
print(f"Decoded   : {decode(encode(other))}")
print("'Brazil' and 'Brasilia' are not in the vocabulary, so both become <unk>.")
print("The information is lost; a subword tokenizer avoids this by splitting")
print("unknown words into smaller known pieces.")

# ---------------------------------------------------------------------------
section("5. Words vs tokens")
print(f"Characters : {len(sentence)}")
print(f"Words      : {len(sentence.split())}")
print(f"Tokens     : {len(ids)} (with this word tokenizer, 1 word = 1 token)")
print("""
'New Delhi' is ONE place but TWO tokens: 'New' and 'Delhi'. The model must
predict them one after the other.

With a subword tokenizer, a token is often only part of a word. An
ILLUSTRATIVE split (real splits depend on the trained tokenizer):
  'unbelievable' -> ['un', 'believ', 'able']
  'tokenization' -> ['token', 'ization']
A rough rule of thumb for English with modern LLM tokenizers is about
3/4 of a word per token. Punctuation and spaces count too.""")
