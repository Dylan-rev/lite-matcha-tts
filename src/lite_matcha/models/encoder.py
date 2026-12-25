"""Lightweight text encoder with rotary positional embeddings."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lite_matcha.models.alignment import sequence_mask


class LayerNorm1d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-4):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        return y * self.gamma.view(1, -1, 1) + self.beta.view(1, -1, 1)


class ConvPrenet(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, n_layers: int = 3, p_dropout: float = 0.5):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2) for _ in range(n_layers)]
        )
        self.norms = nn.ModuleList([LayerNorm1d(channels) for _ in range(n_layers)])
        self.proj = nn.Conv1d(channels, channels, 1)
        self.drop = nn.Dropout(p_dropout)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        residual = x
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x * x_mask)
            x = norm(x)
            x = F.relu(x)
            x = self.drop(x)
        return (residual + self.proj(x)) * x_mask


class DurationPredictor(nn.Module):
    def __init__(self, in_channels: int, filter_channels: int, kernel_size: int = 3, p_dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=padding)
        self.norm1 = LayerNorm1d(filter_channels)
        self.norm2 = LayerNorm1d(filter_channels)
        self.drop = nn.Dropout(p_dropout)
        self.proj = nn.Conv1d(filter_channels, 1, 1)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x * x_mask)
        x = F.relu(x)
        x = self.norm1(x)
        x = self.drop(x)
        x = self.conv2(x * x_mask)
        x = F.relu(x)
        x = self.norm2(x)
        x = self.drop(x)
        return self.proj(x * x_mask) * x_mask


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("t,d->td", t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype)[None, None, :, :]
        sin = emb.sin().to(dtype)[None, None, :, :]
        return cos, sin


class MultiHeadAttention(nn.Module):
    def __init__(self, channels: int, n_heads: int, p_dropout: float = 0.0):
        super().__init__()
        assert channels % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = channels // n_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj = nn.Conv1d(channels, channels, 1)
        self.drop = nn.Dropout(p_dropout)
        if self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even attention head dimension")
        self.rope = RotaryEmbedding(self.head_dim)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, D]
        cos, sin = self.rope(x.size(2), x.device, x.dtype)
        return x * cos + rotate_half(x) * sin

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)
        q = q.view(b, self.n_heads, self.head_dim, t).transpose(2, 3)
        k = k.view(b, self.n_heads, self.head_dim, t).transpose(2, 3)
        v = v.view(b, self.n_heads, self.head_dim, t).transpose(2, 3)
        q = self._apply_rope(q)
        k = self._apply_rope(k)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(attn_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1)
        weights = self.drop(weights)
        out = torch.matmul(weights, v)
        out = out.transpose(2, 3).contiguous().view(b, c, t)
        return self.proj(out)


class FFN(nn.Module):
    def __init__(self, channels: int, filter_channels: int, kernel_size: int = 3, p_dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, filter_channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(filter_channels, channels, kernel_size, padding=padding)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x * x_mask)
        x = F.relu(x)
        x = self.drop(x)
        x = self.conv2(x * x_mask)
        return x * x_mask


class Encoder(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "attn": MultiHeadAttention(hidden_channels, n_heads, p_dropout),
                        "norm1": LayerNorm1d(hidden_channels),
                        "ffn": FFN(hidden_channels, filter_channels, kernel_size, p_dropout),
                        "norm2": LayerNorm1d(hidden_channels),
                        "drop": nn.Dropout(p_dropout),
                    }
                )
            )

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        for layer in self.layers:
            x = x * x_mask
            y = layer["attn"](x, attn_mask)
            y = layer["drop"](y)
            x = layer["norm1"](x + y)
            y = layer["ffn"](x, x_mask)
            y = layer["drop"](y)
            x = layer["norm2"](x + y)
        return x * x_mask


class TextEncoder(nn.Module):
    def __init__(
        self,
        n_vocab: int,
        n_feats: int = 100,
        hidden_channels: int = 192,
        filter_channels: int = 768,
        n_heads: int = 2,
        n_layers: int = 4,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
        prenet: bool = True,
        dp_filter_channels: int = 256,
        dp_kernel_size: int = 3,
        dp_dropout: float = 0.1,
    ):
        super().__init__()
        self.n_feats = n_feats
        self.hidden_channels = hidden_channels
        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels**-0.5)
        self.prenet = ConvPrenet(hidden_channels) if prenet else None
        self.encoder = Encoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout)
        self.proj_m = nn.Conv1d(hidden_channels, n_feats, 1)
        self.duration_predictor = DurationPredictor(
            hidden_channels, dp_filter_channels, dp_kernel_size, dp_dropout
        )

    def forward(self, x: torch.Tensor, x_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.emb(x) * math.sqrt(self.hidden_channels)
        x = x.transpose(1, 2)
        x_mask = sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        if self.prenet is not None:
            x = self.prenet(x, x_mask)
        x = self.encoder(x, x_mask)
        mu = self.proj_m(x) * x_mask
        logw = self.duration_predictor(x.detach(), x_mask)
        return mu, logw, x_mask
