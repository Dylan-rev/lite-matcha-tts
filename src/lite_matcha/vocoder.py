"""Vocos loader with an offline Griffin-Lim fallback."""

from __future__ import annotations

from typing import Any

import torch

from lite_matcha.audio.mel import VOCOS_24KHZ, MelConfig, griffin_lim_from_logmel

VOCOS_REPO = "charactr/vocos-mel-24khz"


class Vocoder:
    def __init__(self, backend: str = "auto", device: str | torch.device = "cpu", config: MelConfig | None = None):
        self.device = torch.device(device)
        self.config = config or VOCOS_24KHZ
        self.backend = "griffinlim"
        self.model: Any = None
        if backend in {"auto", "vocos"}:
            try:
                from vocos import Vocos

                self.model = Vocos.from_pretrained(VOCOS_REPO).to(self.device).eval()
                self.backend = "vocos"
            except Exception as exc:
                if backend == "vocos":
                    raise RuntimeError(
                        "Failed to load Vocos. Install `vocos` and allow Hugging Face download of "
                        f"{VOCOS_REPO}, or pass --vocoder griffinlim.\nOriginal error: {exc}"
                    ) from exc
                print(
                    "[lite-matcha] Vocos is unavailable "
                    f"({exc}). Falling back to Griffin-Lim. "
                    "For high-quality audio: pip install vocos && ensure network access to Hugging Face."
                )

    @torch.inference_mode()
    def decode(self, logmel: torch.Tensor) -> torch.Tensor:
        if logmel.dim() == 2:
            logmel = logmel.unsqueeze(0)
        logmel = logmel.to(self.device)
        if self.backend == "vocos":
            wav = self.model.decode(logmel)
            return wav.squeeze(0).cpu()
        wavs = [griffin_lim_from_logmel(item, self.config) for item in logmel]
        return wavs[0].cpu() if len(wavs) == 1 else torch.stack(wavs).cpu()
