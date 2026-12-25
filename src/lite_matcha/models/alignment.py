"""Monotonic Alignment Search with a Numba fast path and NumPy fallback.

The dynamic program matches Glow-TTS / Matcha-TTS: every text token is used,
alignment is monotonic, and each mel frame is assigned to exactly one token.
No C/Cython extension is required, so the same code runs on Linux, macOS, and
Windows.
"""

from __future__ import annotations

import numpy as np
import torch

try:
    from numba import njit, prange

    _HAS_NUMBA = True
except Exception:  # pragma: no cover - optional acceleration
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def wrap(fn):
            return fn

        if args and callable(args[0]) and not kwargs:
            return args[0]
        return wrap

    prange = range  # type: ignore


@njit(cache=True)
def _maximum_path_each(path, value, t_x, t_y, max_neg_val=-1e9):
    index = t_x - 1
    for y in range(t_y):
        x_start = max(0, t_x + y - t_y)
        x_end = min(t_x, y + 1)
        for x in range(x_start, x_end):
            if x == y:
                v_cur = max_neg_val
            else:
                v_cur = value[x, y - 1]
            if x == 0:
                v_prev = 0.0 if y == 0 else max_neg_val
            else:
                v_prev = value[x - 1, y - 1]
            value[x, y] = max(v_cur, v_prev) + value[x, y]

    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index = index - 1


@njit(parallel=True, cache=True)
def _maximum_path_numba(paths, values, t_xs, t_ys):
    batch = values.shape[0]
    for i in prange(batch):
        _maximum_path_each(paths[i], values[i], t_xs[i], t_ys[i])


def _maximum_path_numpy(paths, values, t_xs, t_ys):
    for i in range(values.shape[0]):
        _maximum_path_each_py(paths[i], values[i], int(t_xs[i]), int(t_ys[i]))


def _maximum_path_each_py(path, value, t_x, t_y, max_neg_val=-1e9):
    index = t_x - 1
    for y in range(t_y):
        x_start = max(0, t_x + y - t_y)
        x_end = min(t_x, y + 1)
        for x in range(x_start, x_end):
            if x == y:
                v_cur = max_neg_val
            else:
                v_cur = value[x, y - 1]
            if x == 0:
                v_prev = 0.0 if y == 0 else max_neg_val
            else:
                v_prev = value[x - 1, y - 1]
            value[x, y] = max(v_cur, v_prev) + value[x, y]

    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index = index - 1


def maximum_path(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute the MAS alignment.

    Args:
        value: log-likelihoods of shape ``[B, T_text, T_mel]``.
        mask: binary mask of the same shape.
    Returns:
        hard alignment of shape ``[B, T_text, T_mel]``.
    """
    value = value * mask
    device = value.device
    dtype = value.dtype
    values = value.detach().cpu().numpy().astype(np.float32).copy()
    mask_np = mask.detach().cpu().numpy()
    paths = np.zeros_like(values, dtype=np.int32)
    t_xs = mask_np.sum(axis=1)[:, 0].astype(np.int32)
    t_ys = mask_np.sum(axis=2)[:, 0].astype(np.int32)
    if _HAS_NUMBA:
        try:
            _maximum_path_numba(paths, values, t_xs, t_ys)
        except Exception:
            values = value.detach().cpu().numpy().astype(np.float32).copy()
            paths = np.zeros_like(values, dtype=np.int32)
            _maximum_path_numpy(paths, values, t_xs, t_ys)
    else:
        _maximum_path_numpy(paths, values, t_xs, t_ys)
    return torch.from_numpy(paths).to(device=device, dtype=dtype)


def maximum_path_numpy_only(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Force the pure-Python/NumPy kernel (used by tests)."""
    value = value * mask
    values = value.detach().cpu().numpy().astype(np.float32).copy()
    mask_np = mask.detach().cpu().numpy()
    paths = np.zeros_like(values, dtype=np.int32)
    t_xs = mask_np.sum(axis=1)[:, 0].astype(np.int32)
    t_ys = mask_np.sum(axis=2)[:, 0].astype(np.int32)
    _maximum_path_numpy(paths, values, t_xs, t_ys)
    return torch.from_numpy(paths).to(device=value.device, dtype=value.dtype)


def sequence_mask(lengths: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(lengths.max().item())
    idx = torch.arange(max_length, device=lengths.device, dtype=lengths.dtype)
    return idx.unsqueeze(0) < lengths.unsqueeze(1)


def generate_path(duration: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Convert integer durations ``[B, T_text]`` into a hard alignment."""
    b, t_x, t_y = mask.shape
    cum = torch.cumsum(duration, dim=1)
    path = sequence_mask(cum.reshape(b * t_x), t_y).to(mask.dtype).view(b, t_x, t_y)
    path = path - torch.nn.functional.pad(path, (0, 0, 1, 0))[:, :-1]
    return path * mask


def fix_len_compatibility(length: int, num_downsamplings: int = 2) -> int:
    factor = 2**num_downsamplings
    return int((length + factor - 1) // factor * factor)


def duration_loss(logw: torch.Tensor, logw_target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    return torch.sum((logw - logw_target) ** 2) / torch.sum(lengths).clamp_min(1.0)
