"""End-to-end lightweight Matcha-TTS model."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from lite_matcha.models.alignment import (
    duration_loss,
    fix_len_compatibility,
    generate_path,
    maximum_path,
    sequence_mask,
)
from lite_matcha.models.cfm import ConditionalFlowMatcher
from lite_matcha.models.decoder import FlowDecoder
from lite_matcha.models.encoder import TextEncoder
from lite_matcha.symbols import VOCAB_SIZE


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    params = module.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


class LiteMatchaTTS(nn.Module):
    def __init__(
        self,
        n_vocab: int = VOCAB_SIZE,
        n_feats: int = 100,
        encoder: dict[str, Any] | None = None,
        decoder: dict[str, Any] | None = None,
        cfm: dict[str, Any] | None = None,
        mel_mean: float | list[float] = 0.0,
        mel_std: float | list[float] = 1.0,
        prior_loss: bool = True,
    ):
        super().__init__()
        encoder = dict(encoder or {})
        decoder = dict(decoder or {})
        cfm = dict(cfm or {})
        self.n_vocab = n_vocab
        self.n_feats = n_feats
        self.prior_loss_enabled = prior_loss
        self.n_downsamplings = 1  # one stride-2 stage in the default 2-level U-Net

        self.encoder = TextEncoder(n_vocab=n_vocab, n_feats=n_feats, **encoder)
        channels = decoder.pop("channels", (160, 256))
        if isinstance(channels, list):
            channels = tuple(channels)
        self.decoder = ConditionalFlowMatcher(
            estimator=FlowDecoder(n_feats=n_feats, channels=channels, **decoder),
            sigma_min=float(cfm.get("sigma_min", 1e-4)),
            solver=str(cfm.get("solver", "euler")),
        )
        self.register_buffer("mel_mean", torch.as_tensor(mel_mean, dtype=torch.float32))
        self.register_buffer("mel_std", torch.as_tensor(mel_std, dtype=torch.float32))

    def set_mel_stats(self, mean: float | torch.Tensor, std: float | torch.Tensor) -> None:
        self.mel_mean = torch.as_tensor(mean, dtype=torch.float32, device=self.mel_mean.device)
        self.mel_std = torch.as_tensor(std, dtype=torch.float32, device=self.mel_std.device)

    def normalize_mel(self, mel: torch.Tensor) -> torch.Tensor:
        mean = self.mel_mean.to(device=mel.device, dtype=mel.dtype)
        std = self.mel_std.to(device=mel.device, dtype=mel.dtype).clamp_min(1e-5)
        if mean.ndim == 1:
            mean = mean.view(1, -1, 1)
            std = std.view(1, -1, 1)
        return (mel - mean) / std

    def denormalize_mel(self, mel: torch.Tensor) -> torch.Tensor:
        mean = self.mel_mean.to(device=mel.device, dtype=mel.dtype)
        std = self.mel_std.to(device=mel.device, dtype=mel.dtype)
        if mean.ndim == 1:
            mean = mean.view(1, -1, 1)
            std = std.view(1, -1, 1)
        return mel * std + mean

    def _align(self, mu_x, y, x_mask, y_mask):
        attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
        with torch.no_grad():
            const = -0.5 * math.log(2 * math.pi) * self.n_feats
            factor = -0.5 * torch.ones_like(mu_x)
            y_sq = torch.matmul(factor.transpose(1, 2), y**2)
            y_mu = torch.matmul(2.0 * (factor * mu_x).transpose(1, 2), y)
            mu_sq = torch.sum(factor * (mu_x**2), dim=1, keepdim=False).unsqueeze(-1)
            log_prior = y_sq - y_mu + mu_sq + const
            attn = maximum_path(log_prior, attn_mask.squeeze(1)).detach()
        return attn

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        y: torch.Tensor,
        y_lengths: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        mu_x, logw, x_mask = self.encoder(x, x_lengths)
        y_mask = sequence_mask(y_lengths, y.size(-1)).unsqueeze(1).to(x_mask.dtype)
        attn = self._align(mu_x, y, x_mask, y_mask)

        logw_target = torch.log(1e-8 + attn.sum(dim=-1, keepdim=False)).unsqueeze(1) * x_mask
        dur_loss = duration_loss(logw, logw_target, x_lengths)

        mu_y = torch.matmul(attn.transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
        cfm_loss, _ = self.decoder.compute_loss(x1=y, mask=y_mask, mu=mu_y)

        if self.prior_loss_enabled:
            prior = torch.sum(0.5 * ((y - mu_y) ** 2 + math.log(2 * math.pi)) * y_mask)
            prior = prior / (y_mask.sum() * self.n_feats).clamp_min(1.0)
        else:
            prior = y.new_zeros(())

        total = dur_loss + prior + cfm_loss
        return {
            "loss": total,
            "dur_loss": dur_loss,
            "prior_loss": prior,
            "cfm_loss": cfm_loss,
            "attn": attn,
            "mu_y": mu_y,
            "logw": logw,
        }

    @torch.inference_mode()
    def synthesise(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        n_timesteps: int = 6,
        temperature: float = 0.667,
        length_scale: float = 1.0,
        solver: str = "euler",
    ) -> dict[str, torch.Tensor]:
        mu_x, logw, x_mask = self.encoder(x, x_lengths)
        w = torch.exp(logw) * x_mask
        w_ceil = torch.clamp(torch.ceil(w * length_scale), min=1.0) * x_mask
        y_lengths = torch.clamp_min(w_ceil.sum(dim=(1, 2)), 1).long()
        y_max = fix_len_compatibility(int(y_lengths.max().item()), num_downsamplings=1)
        y_mask = sequence_mask(y_lengths, y_max).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
        attn = generate_path(w_ceil.squeeze(1), attn_mask.squeeze(1))
        mu_y = torch.matmul(attn.transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
        mel_norm = self.decoder(mu_y, y_mask, n_timesteps=n_timesteps, temperature=temperature, solver=solver)
        mel = self.denormalize_mel(mel_norm)
        max_len = int(y_lengths.max().item())
        return {
            "mel": mel[:, :, :max_len],
            "mel_norm": mel_norm[:, :, :max_len],
            "mu": mu_y[:, :, :max_len],
            "attn": attn[:, :, :max_len],
            "mel_lengths": y_lengths,
            "logw": logw,
        }


def build_model(cfg: dict[str, Any] | None = None) -> LiteMatchaTTS:
    cfg = dict(cfg or {})
    model_cfg = dict(cfg.get("model", cfg))
    stats = cfg.get("data_statistics", {})
    return LiteMatchaTTS(
        n_vocab=int(model_cfg.get("n_vocab", VOCAB_SIZE)),
        n_feats=int(model_cfg.get("n_feats", 100)),
        encoder=model_cfg.get("encoder"),
        decoder=model_cfg.get("decoder"),
        cfm=model_cfg.get("cfm"),
        mel_mean=stats.get("mel_mean", model_cfg.get("mel_mean", 0.0)),
        mel_std=stats.get("mel_std", model_cfg.get("mel_std", 1.0)),
        prior_loss=bool(model_cfg.get("prior_loss", True)),
    )
