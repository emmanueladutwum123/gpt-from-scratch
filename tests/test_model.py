import pytest
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import GPT, GPTConfig, CharTokenizer


@pytest.fixture
def small_config():
    return GPTConfig(vocab_size=65, block_size=32, d_model=64, n_heads=4, n_layers=2, dropout=0.0)


def test_gpt_forward_shape(small_config):
    model = GPT(small_config)
    model.eval()
    B, T = 2, 16
    x = torch.randint(0, small_config.vocab_size, (B, T))
    with torch.no_grad():
        logits, loss = model(x)
    assert logits.shape == (B, T, small_config.vocab_size)
    assert loss is None


def test_gpt_loss_computation(small_config):
    model = GPT(small_config)
    model.train()
    B, T = 2, 16
    x = torch.randint(0, small_config.vocab_size, (B, T))
    y = torch.randint(0, small_config.vocab_size, (B, T))
    logits, loss = model(x, y)
    assert loss is not None
    assert loss.item() > 0
    assert not torch.isnan(loss)


def test_gpt_backward(small_config):
    model = GPT(small_config)
    x = torch.randint(0, small_config.vocab_size, (2, 16))
    y = torch.randint(0, small_config.vocab_size, (2, 16))
    _, loss = model(x, y)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"No gradient for {name}"


def test_gpt_generate(small_config):
    model = GPT(small_config)
    model.eval()
    x = torch.randint(0, small_config.vocab_size, (1, 5))
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=10, temperature=1.0)
    assert out.shape == (1, 15)


def test_weight_tying(small_config):
    model = GPT(small_config)
    # Token embedding and LM head should share weights
    assert model.tok_embed.weight.data_ptr() == model.lm_head.weight.data_ptr()


def test_tokenizer_roundtrip():
    text = "Hello, World! 1234 abcdefghijklmnopqrstuvwxyz"
    tok  = CharTokenizer(text)
    ids  = tok.encode(text)
    assert tok.decode(ids) == text


def test_tokenizer_save_load(tmp_path):
    text = "abcdefg 12345"
    tok  = CharTokenizer(text)
    path = str(tmp_path / "tok.json")
    tok.save(path)
    tok2 = CharTokenizer.load(path)
    assert tok.encode("abc") == tok2.encode("abc")
    assert tok2.vocab_size == tok.vocab_size
