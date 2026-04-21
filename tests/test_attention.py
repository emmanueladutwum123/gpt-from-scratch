import pytest
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model.attention import MultiHeadSelfAttention, TransformerBlock


def test_attention_output_shape():
    B, T, C = 2, 16, 64
    attn = MultiHeadSelfAttention(d_model=C, n_heads=4)
    x = torch.randn(B, T, C)
    out = attn(x)
    assert out.shape == (B, T, C)


def test_attention_causal_mask():
    # With causal masking, modifying future tokens should not change present token output
    B, T, C = 1, 8, 64
    attn = MultiHeadSelfAttention(d_model=C, n_heads=4, dropout=0.0)
    attn.eval()
    x = torch.randn(B, T, C)
    x_modified = x.clone()
    x_modified[:, 4:, :] += 100.0  # large perturbation to future tokens

    with torch.no_grad():
        out1 = attn(x)
        out2 = attn(x_modified)

    # First 4 positions should be identical (causal)
    assert torch.allclose(out1[:, :4, :], out2[:, :4, :], atol=1e-5), \
        "Causal mask violated: future tokens influenced past outputs"


def test_transformer_block_residual():
    B, T, C = 2, 10, 128
    block = TransformerBlock(d_model=C, n_heads=4, dropout=0.0)
    block.eval()
    x = torch.randn(B, T, C)
    with torch.no_grad():
        out = block(x)
    assert out.shape == (B, T, C)


def test_attention_gradient_flow():
    B, T, C = 2, 8, 64
    attn = MultiHeadSelfAttention(d_model=C, n_heads=4)
    x = torch.randn(B, T, C, requires_grad=True)
    out = attn(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()
