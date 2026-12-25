"""LJSpeech-style cached dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TTSDataset(Dataset):
    def __init__(self, processed_dir: str | Path, split: str = "train"):
        self.root = Path(processed_dir)
        self.split = split
        filelist = self.root / f"{split}.txt"
        if not filelist.exists():
            raise FileNotFoundError(f"Missing filelist: {filelist}")
        self.ids = [line.strip() for line in filelist.read_text(encoding="utf-8").splitlines() if line.strip()]
        stats_path = self.root / "stats.json"
        self.stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        utt_id = self.ids[index]
        mel = np.load(self.root / "mels" / f"{utt_id}.npy")
        phonemes = np.load(self.root / "phonemes" / f"{utt_id}.npy")
        return {
            "utt_id": utt_id,
            "mel": torch.from_numpy(mel).float(),
            "phonemes": torch.from_numpy(phonemes).long(),
        }


def collate_tts(batch: list[dict]) -> dict[str, torch.Tensor | list[str]]:
    batch = sorted(batch, key=lambda x: x["mel"].size(-1), reverse=True)
    ids = [b["utt_id"] for b in batch]
    x_lens = torch.tensor([b["phonemes"].numel() for b in batch], dtype=torch.long)
    y_lens = torch.tensor([b["mel"].size(-1) for b in batch], dtype=torch.long)
    max_x = int(x_lens.max().item())
    max_y = int(y_lens.max().item())
    # U-Net downsamples once; keep even frame counts.
    if max_y % 2 == 1:
        max_y += 1
    n_feats = batch[0]["mel"].size(0)
    x = torch.zeros(len(batch), max_x, dtype=torch.long)
    y = torch.zeros(len(batch), n_feats, max_y, dtype=torch.float32)
    for i, item in enumerate(batch):
        x[i, : item["phonemes"].numel()] = item["phonemes"]
        y[i, :, : item["mel"].size(-1)] = item["mel"]
    return {
        "utt_ids": ids,
        "phonemes": x,
        "phoneme_lengths": x_lens,
        "mels": y,
        "mel_lengths": y_lens,
    }
