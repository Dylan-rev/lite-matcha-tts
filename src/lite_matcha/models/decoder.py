"""Lightweight 1D U-Net flow decoder with ConvNeXt and Transformer blocks."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SnakeBeta(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.exp()
        beta = self.beta.exp()
        return x + torch.sin(x * alpha).pow(2) / (beta + 1e-8)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.unsqueeze(0)
        if t.ndim > 1:
            t = t.reshape(t.shape[0])
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32) * -(math.log(10000) / max(half - 1, 1))
        )
        args = t.float().unsqueeze(1) * 1000.0 * freqs.unsqueeze(0)
        emb = torch.cat((args.sin(), args.cos()), dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(dtype=t.dtype if t.is_floating_point() else torch.float32)


class TimeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim: int, expansion: int = 2, kernel_size: int = 7):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, dim * expansion)
        self.pw2 = nn.Linear(dim * expansion, dim)
        self.gamma = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.dw(x * mask)
        y = y.transpose(1, 2)
        y = self.norm(y)
        y = self.pw1(y)
        y = F.gelu(y)
        y = self.pw2(y)
        y = y * self.gamma
        y = y.transpose(1, 2)
        return (residual + y) * mask


class TransformerBlock1D(nn.Module):
    def __init__(self, dim: int, n_heads: int = 2, dropout: float = 0.05, expansion: int = 2):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * expansion, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], mask: [B, 1, T]
        h = x.transpose(1, 2)
        b, t, c = h.shape
        n = self.norm1(h)
        qkv = self.qkv(n).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        key_mask = mask.squeeze(1).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
        scores = scores.masked_fill(key_mask == 0, -1e4)
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, c)
        h = h + self.drop(self.proj(y))
        h = h + self.drop(self.ff(self.norm2(h)))
        out = h.transpose(1, 2)
        return out * mask


class ResnetBlock1D(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, time_dim: int, groups: int = 8):
        super().__init__()
        groups = math.gcd(groups, dim_out) or 1
        self.block1 = nn.Sequential(
            nn.Conv1d(dim_in, dim_out, 3, padding=1),
            nn.GroupNorm(groups, dim_out),
            nn.Mish(),
        )
        self.time_proj = nn.Sequential(nn.Mish(), nn.Linear(time_dim, dim_out))
        self.block2 = nn.Sequential(
            nn.Conv1d(dim_out, dim_out, 3, padding=1),
            nn.GroupNorm(groups, dim_out),
            nn.Mish(),
        )
        self.skip = nn.Conv1d(dim_in, dim_out, 1) if dim_in != dim_out else nn.Identity()

    def forward(self, x: torch.Tensor, mask: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x * mask)
        h = h + self.time_proj(time_emb).unsqueeze(-1)
        h = self.block2(h * mask)
        return (h + self.skip(x * mask)) * mask


class Downsample1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class FlowDecoder(nn.Module):
    """U-Net estimator v(x_t, t | mu) used by OT-CFM."""

    def __init__(
        self,
        n_feats: int = 100,
        channels: tuple[int, int] = (160, 256),
        n_heads: int = 2,
        dropout: float = 0.05,
        n_convnext: int = 1,
        n_transformer: int = 1,
        num_mid_blocks: int = 2,
    ):
        super().__init__()
        self.n_feats = n_feats
        in_channels = n_feats * 2
        channels = tuple(channels)
        time_dim = channels[0] * 4
        self.time_embed = SinusoidalPosEmb(channels[0])
        self.time_mlp = TimeMLP(channels[0], time_dim)

        self.down_blocks = nn.ModuleList()
        self.mid_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        prev = in_channels
        for i, ch in enumerate(channels):
            is_last = i == len(channels) - 1
            res = ResnetBlock1D(prev, ch, time_dim)
            convs = nn.ModuleList([ConvNeXtBlock1D(ch) for _ in range(n_convnext)])
            trans = nn.ModuleList(
                [TransformerBlock1D(ch, n_heads=n_heads, dropout=dropout) for _ in range(n_transformer)]
            )
            down = Downsample1D(ch) if not is_last else nn.Conv1d(ch, ch, 3, padding=1)
            self.down_blocks.append(nn.ModuleList([res, convs, trans, down]))
            prev = ch

        mid_ch = channels[-1]
        for _ in range(num_mid_blocks):
            res = ResnetBlock1D(mid_ch, mid_ch, time_dim)
            convs = nn.ModuleList([ConvNeXtBlock1D(mid_ch) for _ in range(n_convnext)])
            trans = nn.ModuleList(
                [TransformerBlock1D(mid_ch, n_heads=n_heads, dropout=dropout) for _ in range(n_transformer)]
            )
            self.mid_blocks.append(nn.ModuleList([res, convs, trans]))

        rev = list(reversed(channels))
        for i, ch in enumerate(rev):
            is_last = i == len(rev) - 1
            skip_ch = rev[i]
            out_ch = rev[i + 1] if not is_last else channels[0]
            res = ResnetBlock1D(ch + skip_ch, out_ch, time_dim)
            convs = nn.ModuleList([ConvNeXtBlock1D(out_ch) for _ in range(n_convnext)])
            trans = nn.ModuleList(
                [TransformerBlock1D(out_ch, n_heads=n_heads, dropout=dropout) for _ in range(n_transformer)]
            )
            up = Upsample1D(out_ch) if not is_last else nn.Conv1d(out_ch, out_ch, 3, padding=1)
            self.up_blocks.append(nn.ModuleList([res, convs, trans, up]))

        self.final = nn.Sequential(
            nn.Conv1d(channels[0], channels[0], 3, padding=1),
            SnakeBeta(channels[0]),
            nn.Conv1d(channels[0], n_feats, 1),
        )

    def _run_mix(self, x, mask, convs, trans):
        for block in convs:
            x = block(x, mask)
        xt = x
        for block in trans:
            xt = block(xt, mask)
        return xt

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_mlp(self.time_embed(t).to(dtype=x.dtype))
        h = torch.cat([x * mask, mu * mask], dim=1)

        skips = []
        masks = [mask]
        for res, convs, trans, down in self.down_blocks:
            cur_mask = masks[-1]
            h = res(h, cur_mask, t_emb)
            h = self._run_mix(h, cur_mask, convs, trans)
            skips.append(h)
            h = down(h * cur_mask)
            if isinstance(down, Downsample1D):
                masks.append(cur_mask[:, :, ::2])
            else:
                masks.append(cur_mask)

        mid_mask = masks[-1]
        for res, convs, trans in self.mid_blocks:
            h = res(h, mid_mask, t_emb)
            h = self._run_mix(h, mid_mask, convs, trans)

        # Drop the extra mask appended by the last (non-strided) down block.
        masks = masks[:-1]
        for res, convs, trans, up in self.up_blocks:
            cur_mask = masks.pop()
            skip = skips.pop()
            # Keep skip/residual lengths aligned for both even and odd traces.
            h = F.interpolate(h, size=skip.shape[-1], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            h = res(h, cur_mask, t_emb)
            h = self._run_mix(h, cur_mask, convs, trans)
            h = up(h * cur_mask)

        h = F.interpolate(h, size=mask.shape[-1], mode="nearest")
        out = self.final[0](h * mask)
        out = self.final[1](out)
        out = self.final[2](out * mask)
        return out * mask
