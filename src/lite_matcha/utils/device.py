"""Device and AMP helpers for CUDA, Apple MPS, and CPU."""

from __future__ import annotations

import torch


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    if backend is None or not backend.is_available():
        return False
    try:
        torch.zeros(1, device="mps")
        return True
    except Exception:
        return False


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        prefer = prefer.lower()
        if prefer in {"auto", "default"}:
            prefer = None
        elif prefer == "cuda":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif prefer == "mps":
            return torch.device("mps" if _mps_available() else "cpu")
        elif prefer == "cpu":
            return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device | None = None) -> str:
    device = device or get_device("auto")
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA"
        return f"CUDA ({name})"
    if device.type == "mps":
        return "Apple MPS"
    return "CPU"


def amp_dtype(device: torch.device, requested: str = "auto") -> torch.dtype | None:
    requested = (requested or "auto").lower()
    if device.type != "cuda":
        return None
    if requested in {"off", "none", "fp32", "false"}:
        return None
    if requested in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if requested in {"fp16", "float16", "half"}:
        return torch.float16
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16
