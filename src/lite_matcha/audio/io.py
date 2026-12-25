"""WAV I/O helpers that do not depend on torchaudio backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


def load_wav(path: str | Path, target_sr: int | None = None) -> tuple[torch.Tensor, int]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
    wav = torch.from_numpy(audio.T.copy())  # [C, T]
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if target_sr is not None and sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    return wav.squeeze(0), sr


def save_wav(path: str | Path, wav: torch.Tensor | np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().cpu().float().numpy()
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    peak = np.max(np.abs(wav)) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    sf.write(str(path), wav, sample_rate)
