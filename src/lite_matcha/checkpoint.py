"""Checkpoint loading shared by inference and export."""

from __future__ import annotations

import torch

from lite_matcha.models.matcha import LiteMatchaTTS, build_model
from lite_matcha.symbols import VOCAB_SIZE
from lite_matcha.utils.training import load_checkpoint


def load_model_from_ckpt(
    path: str,
    device: torch.device,
    use_ema: bool = True,
) -> tuple[LiteMatchaTTS, dict]:
    payload = load_checkpoint(path, map_location=device)
    cfg = payload.get("config", {}) or {}
    stats = payload.get("stats", {}) or {}
    cfg.setdefault("data_statistics", {})
    if stats:
        cfg["data_statistics"]["mel_mean"] = stats.get("mel_mean", 0.0)
        cfg["data_statistics"]["mel_std"] = stats.get("mel_std", 1.0)
    cfg.setdefault("model", {})
    cfg["model"]["n_vocab"] = VOCAB_SIZE
    model = build_model(cfg)
    state = payload["ema"] if use_ema and "ema" in payload else payload["model"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, cfg
