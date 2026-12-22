"""A tiny word-level tokenizer.

EDUCATIONAL ONLY. Real LLMs use subword tokenizers (BPE, WordPiece,
SentencePiece) with vocabularies of 30k-200k+ pieces, so they can spell out
any word, even ones they have never seen. This tokenizer just splits text
into words and punctuation marks, and maps anything unknown to <unk>.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PAD = "<pad>"  # fills empty slots so sequences in a batch have equal length
UNK = "<unk>"  # replaces any word that is not in the vocabulary
BOS = "<bos>"  # "beginning of sequence"
EOS = "<eos>"  # "end of sequence": the model learns to emit this to stop
SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]

# A "word" is a run of letters/digits; every punctuation mark is its own token.
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def split_words(text: str) -> list[str]:
    """'What is the capital of India?' -> ['What', 'is', ..., 'India', '?']"""
    return _TOKEN_PATTERN.findall(text)


class WordTokenizer:
    def __init__(self, vocab: list[str]) -> None:
        self.id_to_token: list[str] = list(vocab)
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(vocab)}

    @classmethod
    def from_texts(cls, texts: list[str]) -> "WordTokenizer":
        """Build a vocabulary from every distinct word in the training texts."""
        words = sorted({word for text in texts for word in split_words(text)})
        return cls(SPECIAL_TOKENS + words)

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.token_to_id.get(word, self.unk_id) for word in split_words(text)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        tokens = [self.id_to_token[i] for i in ids]
        if skip_special:
            # <unk> is kept on purpose: hiding it would hide that information was lost.
            tokens = [t for t in tokens if t not in (PAD, BOS, EOS)]
        text = " ".join(tokens)
        # Glue punctuation back onto the previous word: "India ?" -> "India?"
        return re.sub(r" ([^\w\s<>])", r"\1", text)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.id_to_token}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        return cls(json.loads(Path(path).read_text())["vocab"])
