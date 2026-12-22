"""Unit tests for the mini_llm package. Run: pytest"""

from pathlib import Path

import pytest
import torch

from mini_llm.inference import generate, sample_next_token
from mini_llm.model import MiniGPT, ModelConfig, load_checkpoint, save_checkpoint
from mini_llm.tokenizer import WordTokenizer
from mini_llm.train import answer_accuracy, build_examples, compute_loss, split_prompt_answer, train_model

SENTENCES = [
    "The capital of India is New Delhi",
    "The capital of Egypt is Cairo",
    "The capital of France is Paris",
    "What is the capital of India? New Delhi",
]


@pytest.fixture
def tokenizer() -> WordTokenizer:
    return WordTokenizer.from_texts(SENTENCES)


# --- tokenizer --------------------------------------------------------------
def test_encode_decode_roundtrip(tokenizer: WordTokenizer) -> None:
    for text in SENTENCES:
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_tokens_and_unknown_words(tokenizer: WordTokenizer) -> None:
    assert tokenizer.id_to_token[:4] == ["<pad>", "<unk>", "<bos>", "<eos>"]
    ids = tokenizer.encode("The capital of Brazil is", add_bos=True, add_eos=True)
    assert ids[0] == tokenizer.bos_id and ids[-1] == tokenizer.eos_id
    assert tokenizer.unk_id in ids


def test_tokenizer_save_load(tmp_path: Path, tokenizer: WordTokenizer) -> None:
    tokenizer.save(tmp_path / "vocab.json")
    assert WordTokenizer.load(tmp_path / "vocab.json").id_to_token == tokenizer.id_to_token


# --- training data ----------------------------------------------------------
def test_build_examples_shifts_targets_by_one(tokenizer: WordTokenizer) -> None:
    inputs, targets = build_examples(SENTENCES[:1], tokenizer)
    seq = tokenizer.encode(SENTENCES[0], add_bos=True, add_eos=True)
    assert inputs[0].tolist() == seq[:-1]
    assert targets[0].tolist() == seq[1:]


def test_split_prompt_answer() -> None:
    assert split_prompt_answer("The capital of India is New Delhi") == ("The capital of India is", "New Delhi")
    assert split_prompt_answer("What is the capital of India? New Delhi") == ("What is the capital of India?", "New Delhi")
    assert split_prompt_answer("Rome is the capital of Italy") == ("Rome is the capital of", "Italy")


# --- model ------------------------------------------------------------------
def test_output_shape_and_parameter_count() -> None:
    model = MiniGPT(ModelConfig(vocab_size=20))
    logits = model(torch.randint(0, 20, (3, 7)))
    assert logits.shape == (3, 7, 20)
    assert model.count_parameters() == sum(p.numel() for p in model.parameters())


def test_causal_mask_future_tokens_do_not_change_past_outputs() -> None:
    torch.manual_seed(0)
    model = MiniGPT(ModelConfig(vocab_size=20)).eval()
    a = torch.tensor([[1, 2, 3, 4, 5]])
    b = torch.tensor([[1, 2, 3, 9, 9]])  # same first 3 tokens, different future
    with torch.no_grad():
        assert torch.allclose(model(a)[0, :3], model(b)[0, :3], atol=1e-6)


def test_attention_rows_sum_to_one_and_are_causal() -> None:
    model = MiniGPT(ModelConfig(vocab_size=20)).eval()
    with torch.no_grad():
        model(torch.randint(0, 20, (1, 6)))
    weights = model.blocks[0].attention.last_attention[0]  # (heads, T, T)
    assert torch.allclose(weights.sum(-1), torch.ones(weights.shape[:-1]))
    assert torch.all(weights.triu(diagonal=1) == 0)


def test_rejects_sequences_longer_than_context() -> None:
    model = MiniGPT(ModelConfig(vocab_size=10, context_length=4))
    with pytest.raises(ValueError):
        model(torch.zeros(1, 5, dtype=torch.long))


# --- training + inference ---------------------------------------------------
def test_training_learns_all_answers(tokenizer: WordTokenizer) -> None:
    torch.manual_seed(42)
    model = MiniGPT(ModelConfig(vocab_size=tokenizer.vocab_size))
    inputs, targets = build_examples(SENTENCES, tokenizer)
    losses = train_model(model, inputs, targets, steps=200, verbose=False)
    assert losses[-1] < losses[0] / 3
    correct, total, failures = answer_accuracy(model, tokenizer, SENTENCES)
    assert correct == total, failures


def test_checkpoint_roundtrip(tmp_path: Path, tokenizer: WordTokenizer) -> None:
    torch.manual_seed(1)
    model = MiniGPT(ModelConfig(vocab_size=tokenizer.vocab_size)).eval()
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, tokenizer)
    assert path.with_name("m_vocab.json").exists()
    loaded, loaded_tok = load_checkpoint(path)
    ids = torch.tensor([tokenizer.encode("The capital of India is", add_bos=True)])
    with torch.no_grad():
        assert torch.equal(model(ids), loaded(ids))
    assert loaded_tok.id_to_token == tokenizer.id_to_token
    assert not loaded.training


def test_generate_respects_max_new_tokens(tokenizer: WordTokenizer) -> None:
    torch.manual_seed(3)
    model = MiniGPT(ModelConfig(vocab_size=tokenizer.vocab_size))
    result = generate(model, tokenizer, "The capital of", max_new_tokens=2)
    assert len(result.steps) <= 2


def test_greedy_and_top_k_sampling() -> None:
    logits = torch.tensor([5.0, 2.0, 1.0, 0.0])
    assert sample_next_token(logits, temperature=0) == 0
    gen = torch.Generator().manual_seed(0)
    picks = {sample_next_token(logits, temperature=2.0, top_k=2, generator=gen) for _ in range(200)}
    assert picks <= {0, 1}
