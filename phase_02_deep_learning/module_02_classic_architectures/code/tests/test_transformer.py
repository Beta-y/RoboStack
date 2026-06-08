"""Tests for Transformer Encoder components.

Run: pytest phase_02_deep_learning/module_02_classic_architectures/code/tests/test_transformer.py -v
"""

import math
import torch
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from transformer import (
    ScaledDotAttention,
    MultiHeadAttention,
    PositionalEncoding,
    TransformerEncoderLayer,
    TransformerEncoder,
)


class TestScaledDotAttention:
    def test_output_shape(self):
        attn = ScaledDotAttention(d_k=64)
        q = torch.randn(2, 10, 64)
        k = torch.randn(2, 10, 64)
        v = torch.randn(2, 10, 32)
        out, weights = attn(q, k, v)
        assert out.shape == (2, 10, 32)
        assert weights.shape == (2, 10, 10)

    def test_attention_weights_sum_to_one(self):
        attn = ScaledDotAttention(d_k=64)
        q = torch.randn(1, 5, 64)
        k = torch.randn(1, 5, 64)
        v = torch.randn(1, 5, 64)
        _, weights = attn(q, k, v)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 5), atol=1e-6)

    def test_mask_prevents_attention(self):
        attn = ScaledDotAttention(d_k=64)
        q = torch.randn(1, 3, 64)
        k = torch.randn(1, 3, 64)
        v = torch.randn(1, 3, 64)
        # Causal mask: token i can only attend to j ≤ i
        mask = torch.tril(torch.ones(3, 3)).unsqueeze(0)  # (1, 3, 3)
        _, weights = attn(q, k, v, mask)
        # Upper triangular attention weights should be ~0
        assert weights[0, 0, 1:].sum() < 1e-6  # token 0 attends only to 0
        assert weights[0, 1, 2] < 1e-6  # token 1 cannot attend to token 2


class TestMultiHeadAttention:
    def test_output_shape(self):
        mha = MultiHeadAttention(d_model=512, num_heads=8)
        x = torch.randn(2, 20, 512)
        out, weights = mha(x)
        assert out.shape == (2, 20, 512)
        assert weights.shape == (2, 8, 20, 20)  # (batch, heads, seq, seq)

    def test_num_parameters(self):
        mha = MultiHeadAttention(d_model=512, num_heads=8)
        n = sum(p.numel() for p in mha.parameters())
        # W_qkv: 512 × (3×512) + W_o: 512 × 512 = 4 × 512² = 1,048,576
        expected = 512 * 3 * 512 + 512 * 512  # no bias
        assert n == expected, f"Expected {expected:,}, got {n:,}"


class TestPositionalEncoding:
    def test_output_shape(self):
        pe = PositionalEncoding(d_model=512)
        x = torch.randn(4, 100, 512)
        out = pe(x)
        assert out.shape == x.shape

    def test_different_positions_have_different_encodings(self):
        pe = PositionalEncoding(d_model=512, max_len=100)
        x = torch.zeros(1, 100, 512)
        out = pe(x)[0]
        # Cosine similarity between position 0 and position 1 should not be 1
        cos_sim = torch.nn.functional.cosine_similarity(
            out[0], out[1], dim=0
        )
        assert cos_sim < 0.999, f"Positions too similar: {cos_sim:.6f}"


class TestTransformerEncoderLayer:
    def test_output_shape(self):
        layer = TransformerEncoderLayer(d_model=256, num_heads=4, d_ff=1024)
        x = torch.randn(2, 50, 256)
        out, weights = layer(x)
        assert out.shape == (2, 50, 256)

    def test_residual_preserves_magnitude(self):
        """LayerNorm + residual should not collapse output to zero."""
        layer = TransformerEncoderLayer(d_model=128, num_heads=2, d_ff=512)
        x = torch.randn(2, 10, 128)
        out, _ = layer(x)
        assert out.abs().sum() > 0
        assert out.isnan().sum() == 0


class TestTransformerEncoder:
    def test_full_encoder_output_shape(self):
        encoder = TransformerEncoder(
            num_layers=3, d_model=256, num_heads=4, d_ff=1024
        )
        x = torch.randn(2, 30, 256)
        out = encoder(x)
        assert out.shape == (2, 30, 256)

    def test_gradient_flow(self):
        encoder = TransformerEncoder(
            num_layers=2, d_model=128, num_heads=2, d_ff=512
        )
        x = torch.randn(2, 10, 128, requires_grad=True)
        out = encoder(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.abs().sum() > 0
