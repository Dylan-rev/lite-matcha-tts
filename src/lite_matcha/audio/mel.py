"""Log-mel extraction matching ``charactr/vocos-mel-24khz``.

Verified against the public Vocos checkpoint config and
``vocos.feature_extractors.MelSpectrogramFeatures``:

* sample_rate = 24000
* n_fft = 1024
* hop_length = 256
* win_length = 1024 (torchaudio default = n_fft)
* n_mels = 100
* fmin = 0.0, fmax = 12000 (sample_rate // 2)
* power = 1 (magnitude, not power spectrogram)
* center = True, pad_mode = reflect, hann window
* mel_scale = htk, norm = None
* log = ``torch.log(clamp(mel, min=1e-7))``  (Vocos ``safe_log``)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torchaudio


def safe_log(x: torch.Tensor, clip_val: float = 1e-7) -> torch.Tensor:
    return torch.log(torch.clamp(x, min=clip_val))


@dataclass(frozen=True)
class MelConfig:
    sample_rate: int = 24000
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 100
    fmin: float = 0.0
    fmax: float = 12000.0
    power: float = 1.0
    center: bool = True
    pad_mode: str = "reflect"
    mel_scale: str = "htk"
    log_clip: float = 1e-7
    vocoder_id: str = "charactr/vocos-mel-24khz"

    def to_dict(self) -> dict:
        return asdict(self)


VOCOS_24KHZ = MelConfig()


class MelExtractor(nn.Module):
    def __init__(self, config: MelConfig | None = None):
        super().__init__()
        self.config = config or VOCOS_24KHZ
        cfg = self.config
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            f_min=cfg.fmin,
            f_max=cfg.fmax,
            n_mels=cfg.n_mels,
            power=cfg.power,
            center=cfg.center,
            pad_mode=cfg.pad_mode,
            mel_scale=cfg.mel_scale,
            norm=None,
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Args:
            wav: ``[T]`` or ``[B, T]`` waveform at ``config.sample_rate``.
        Returns:
            log-mel of shape ``[n_mels, frames]`` or ``[B, n_mels, frames]``.
        """
        squeeze = wav.dim() == 1
        if squeeze:
            wav = wav.unsqueeze(0)
        mel = self.mel(wav)
        logmel = safe_log(mel, self.config.log_clip)
        return logmel.squeeze(0) if squeeze else logmel


_EXTRACTOR: MelExtractor | None = None


def get_extractor(config: MelConfig | None = None) -> MelExtractor:
    global _EXTRACTOR
    if config is not None:
        return MelExtractor(config)
    if _EXTRACTOR is None:
        _EXTRACTOR = MelExtractor()
    return _EXTRACTOR


def log_mel_spectrogram(wav: torch.Tensor, config: MelConfig | None = None) -> torch.Tensor:
    extractor = get_extractor(config)
    device = wav.device
    extractor = extractor.to(device)
    return extractor(wav)


def griffin_lim_from_logmel(
    logmel: torch.Tensor,
    config: MelConfig | None = None,
    n_iter: int = 32,
) -> torch.Tensor:
    """Offline fallback vocoder used when Vocos weights are unavailable."""
    cfg = config or VOCOS_24KHZ
    if logmel.dim() == 3:
        logmel = logmel.squeeze(0)
    mel = torch.exp(logmel).cpu()
    inverse = torchaudio.transforms.InverseMelScale(
        n_stft=cfg.n_fft // 2 + 1,
        n_mels=cfg.n_mels,
        sample_rate=cfg.sample_rate,
        f_min=cfg.fmin,
        f_max=cfg.fmax,
        mel_scale=cfg.mel_scale,
        norm=None,
    )
    spec = inverse(mel).clamp_min(1e-7)
    gl = torchaudio.transforms.GriffinLim(
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        power=cfg.power,
        n_iter=n_iter,
    )
    return gl(spec)
