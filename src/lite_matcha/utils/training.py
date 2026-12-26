"""EMA, LR schedule, and checkpoint helpers."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any

import torch
from torch import nn


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            if not torch.is_floating_point(value):
                self.shadow[key] = value.detach().clone()
                continue
            self.shadow[key].mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.detach().clone() for k, v in state.items()}


def warmup_cosine_lambda(step: int, warmup: int, total: int, min_ratio: float = 0.05) -> float:
    if step < warmup:
        return float(step + 1) / float(max(warmup, 1))
    progress = (step - warmup) / float(max(total - warmup, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return min_ratio + (1.0 - min_ratio) * cosine


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write a checkpoint.

    The payload is written to a temporary file in the same directory, flushed and
    fsynced, and only then swapped into place with os.replace. A reader (inference,
    export, or resume) therefore never sees a half-written ``last.pt`` while
    training is still running, and an interrupted save leaves the previous
    checkpoint intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with open(tmp_path, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")
DEFAULT_KEEP_LAST_CHECKPOINTS = 5


def resolve_keep_last_checkpoints(train_cfg: dict[str, Any] | None) -> int | None:
    """Read the checkpoint retention setting from the ``train`` config section.

    ``keep_last_checkpoints`` wins; the older ``keep_last`` key is used when the
    new key is absent; otherwise the default is 5. ``0``, a negative value or
    ``None`` (when the key is present) means keep every ``step_*.pt``.
    """
    cfg = train_cfg or {}
    if "keep_last_checkpoints" in cfg:
        value = cfg.get("keep_last_checkpoints")
    elif "keep_last" in cfg:
        value = cfg.get("keep_last")
    else:
        value = DEFAULT_KEEP_LAST_CHECKPOINTS
    if value is None:
        return None
    keep = int(value)
    return keep if keep > 0 else None


def rotate_step_checkpoints(ckpt_dir: str | Path, keep_last_checkpoints: int | None) -> list[Path]:
    """Delete older ``step_*.pt`` files so only the newest ``keep_last_checkpoints`` remain.

    ``best.pt``, ``last.pt`` and any other file are never touched. ``None`` or a
    value <= 0 keeps everything. Returns the deleted paths.
    """
    if keep_last_checkpoints is None or int(keep_last_checkpoints) <= 0:
        return []
    keep = int(keep_last_checkpoints)
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return []
    steps: list[tuple[int, Path]] = []
    for path in ckpt_dir.iterdir():
        match = _STEP_CKPT_RE.match(path.name)
        if match and path.is_file():
            steps.append((int(match.group(1)), path))
    steps.sort(key=lambda item: item[0])
    removed: list[Path] = []
    for _, old in steps[: max(len(steps) - keep, 0)]:
        try:
            old.unlink()
            removed.append(old)
        except FileNotFoundError:
            pass
    return removed
