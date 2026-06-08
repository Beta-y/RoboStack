"""Transformer Encoder reference implementation.

Implements scaled dot-product attention, multi-head attention, and a full
Transformer encoder stack. Designed as a building block for ViT (vision
transformer), VLA action heads, and multimodal fusion modules.

Reference: Vaswani et al. "Attention Is All You Need" (NeurIPS 2017)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotAttention(nn.Module):
    """Scaled dot-product attention: softmax(QK^T / sqrt(d_k)) V.

    Args:
        d_k: Dimension of keys/queries (scaling factor).
        dropout: Attention dropout probability.
    """

    def __init__(self, d_k: int, dropout: float = 0.1):
        super().__init__()
        self.d_k = d_k
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,  # (..., L_q, d_k)
        k: torch.Tensor,  # (..., L_kv, d_k)
        v: torch.Tensor,  # (..., L_kv, d_v)
        mask: torch.Tensor | None = None,  # (..., L_q, L_kv)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Attention scores
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        output = torch.matmul(attn_weights, v)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-head attention: parallel attention heads + output projection.

    Splits embedding into h heads, each attending over d_k = d_model // h dims.

    Args:
        d_model: Total embedding dimension (must be divisible by num_heads).
        num_heads: Number of parallel attention heads.
        dropout: Attention dropout.
    """

    def __init__(self, d_model: int = 512, num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Q, K, V projections as a single combined linear layer
        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotAttention(self.d_k, dropout)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Split d_model into (num_heads × d_k), transpose for attention."""
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (batch, num_heads, seq_len, d_k)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reverse of _split_heads."""
        batch, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, self.d_model)

    def forward(
        self,
        x: torch.Tensor,  # (batch, seq_len, d_model)
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, d_model = x.shape

        # Combined QKV projection → split into Q, K, V
        qkv = self.W_qkv(x)  # (batch, seq_len, 3*d_model)
        q, k, v = qkv.chunk(3, dim=-1)

        # Split heads
        q = self._split_heads(q)  # (batch, h, seq, d_k)
        k = self._split_heads(k)
        v = self._split_heads(v)

        # Expand mask for heads
        if mask is not None:
            mask = mask.unsqueeze(1)  # (batch, 1, seq, seq)

        # Attention
        attn_out, attn_weights = self.attention(q, k, v, mask)

        # Combine heads → project
        out = self._combine_heads(attn_out)
        out = self.W_o(out)
        out = self.dropout(out)

        return out, attn_weights


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (non-learnable).

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Args:
        d_model: Embedding dimension.
        max_len: Maximum sequence length to precompute.
        dropout: Dropout after adding positional encoding.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings."""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerEncoderLayer(nn.Module):
    """Single Transformer encoder layer: MHA + FFN with residual + LayerNorm.

    Architecture:
        x → LayerNorm → MultiHeadAttention → +x (residual)
          → LayerNorm → FFN → +x (residual)

    Args:
        d_model: Hidden dimension.
        num_heads: Attention heads.
        d_ff: Feed-forward inner dimension (default: 4× d_model).
        dropout: Dropout rate.
    """

    def __init__(self, d_model: int = 512, num_heads: int = 8,
                 d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Self-attention with pre-norm residual
        attn_out, attn_weights = self.self_attn(self.norm1(x), mask)
        x = x + attn_out

        # FFN with pre-norm residual
        x = x + self.ffn(self.norm2(x))

        return x, attn_weights


class TransformerEncoder(nn.Module):
    """Stack of Transformer encoder layers.

    Args:
        num_layers: Number of encoder layers.
        d_model: Hidden dimension.
        num_heads: Attention heads.
        d_ff: Feed-forward inner dimension.
        dropout: Dropout rate.
        max_len: Maximum sequence length for positional encoding.
    """

    def __init__(self, num_layers: int = 6, d_model: int = 512,
                 num_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1,
                 max_len: int = 5000):
        super().__init__()
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.pos_encoding(x)
        for layer in self.layers:
            x, _ = layer(x, mask)
        x = self.norm(x)
        return x
