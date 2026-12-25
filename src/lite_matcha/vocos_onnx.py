"""Export Vocos (24 kHz mel vocoder) to ONNX using only standard operators.

Vocos ends its forward pass with an inverse STFT. torch.istft has no ONNX
equivalent in the standard opset, and the TorchScript exporter would emit a
complex-valued graph, so the iSTFT is rewritten here as two ConvTranspose1d
layers whose kernels are the Hann-windowed inverse DFT basis (cosine and sine),
followed by division with the overlap-added squared window. Everything else in
Vocos (ConvNeXt backbone, linear head, exp / clip / cos / sin) already maps to
standard ops, so the exported graph runs on ONNX Runtime, ONNX Runtime Mobile
and CoreML conversion without PyTorch.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCOS_REPO = "charactr/vocos-mel-24khz"
VOCOS_ONNX_NAME = "vocos_24khz.onnx"
VOCOS_ONNX_INT8_NAME = "vocos_24khz_int8.onnx"


class PureISTFT(nn.Module):
    """Inverse STFT with real-valued standard ops only.

    Matches vocos.spectral_ops.ISTFT (and torch.istft(..., center=True) for
    padding="center") for both supported padding modes.

    Input: real and imaginary parts, each [B, n_fft // 2 + 1, T].
    Output: waveform [B, samples] where samples = (T - 1) * hop for "center"
    padding and T * hop for "same" padding.
    """

    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int | None = None,
        padding: str = "center",
        window: torch.Tensor | None = None,
    ):
        super().__init__()
        if padding not in ("center", "same"):
            raise ValueError("padding must be 'center' or 'same'")
        win_length = int(win_length or n_fft)
        if win_length != n_fft:
            raise ValueError("PureISTFT expects win_length == n_fft")
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = win_length
        self.padding = padding
        if window is None:
            window = torch.hann_window(win_length)
        window = window.detach().to(torch.float64).cpu()

        n = torch.arange(win_length, dtype=torch.float64)
        k = torch.arange(n_fft // 2 + 1, dtype=torch.float64)
        angle = 2.0 * torch.pi * k[:, None] * n[None, :] / float(n_fft)
        # torch.fft.irfft (norm="backward"): 1/N for DC and Nyquist, 2/N otherwise.
        scale = torch.full((n_fft // 2 + 1, 1), 2.0 / n_fft, dtype=torch.float64)
        scale[0] = 1.0 / n_fft
        if n_fft % 2 == 0:
            scale[-1] = 1.0 / n_fft
        cos_basis = torch.cos(angle) * scale * window[None, :]
        sin_basis = -torch.sin(angle) * scale * window[None, :]
        # ConvTranspose1d weight layout is [in_channels, out_channels, kernel].
        self.register_buffer("cos_basis", cos_basis.float()[:, None, :].contiguous())
        self.register_buffer("sin_basis", sin_basis.float()[:, None, :].contiguous())
        self.register_buffer("window_sq", (window * window).float()[None, None, :].contiguous())
        if padding == "center":
            self.trim = n_fft // 2
        else:
            self.trim = (win_length - hop_length) // 2

    def forward(self, real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
        wav = F.conv_transpose1d(real, self.cos_basis, stride=self.hop_length)
        wav = wav + F.conv_transpose1d(imag, self.sin_basis, stride=self.hop_length)
        envelope = F.conv_transpose1d(torch.ones_like(real[:, :1, :]), self.window_sq, stride=self.hop_length)
        wav = wav / envelope
        trim = self.trim
        if trim > 0:
            wav = wav[:, :, trim:-trim]
        return wav[:, 0, :]


class VocosOnnxWrapper(nn.Module):
    """mel [B, n_mels, T] -> audio [B, samples] wrapper around a Vocos model."""

    def __init__(self, vocos_model: nn.Module):
        super().__init__()
        head = vocos_model.head
        if not hasattr(head, "istft") or not hasattr(head, "out"):
            raise TypeError("VocosOnnxWrapper expects a Vocos model with an ISTFTHead")
        istft = head.istft
        self.backbone = vocos_model.backbone
        self.out = head.out
        self.mag_clip = 1e2  # vocos.heads.ISTFTHead clips the magnitude at 1e2
        self.istft = PureISTFT(
            n_fft=int(istft.n_fft),
            hop_length=int(istft.hop_length),
            win_length=int(istft.win_length),
            padding=str(istft.padding),
            window=istft.window,
        )
        self.eval()

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.backbone(mel)
        x = self.out(x).transpose(1, 2)
        mag, phase = x.chunk(2, dim=1)
        mag = torch.exp(mag)
        mag = torch.clamp(mag, max=self.mag_clip)
        real = mag * torch.cos(phase)
        imag = mag * torch.sin(phase)
        return self.istft(real, imag)


def _export(module: nn.Module, args: tuple, path: Path, opset: int) -> None:
    kwargs = dict(
        input_names=["mel"],
        output_names=["audio"],
        dynamic_axes={"mel": {0: "batch", 2: "n_frames"}, "audio": {0: "batch", 1: "n_samples"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(module, args, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(module, args, str(path), **kwargs)


def quantize_vocos_int8(onnx_path: str | Path, out_path: str | Path | None = None) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_path = Path(onnx_path)
    if out_path is None:
        out_path = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
    out_path = Path(out_path)
    quantize_dynamic(str(onnx_path), str(out_path), weight_type=QuantType.QInt8)
    return out_path


def load_vocos(repo_id: str = VOCOS_REPO) -> nn.Module:
    from vocos import Vocos

    return Vocos.from_pretrained(repo_id).cpu().eval()


def export_vocos_onnx(
    output_path: str | Path,
    repo_id: str = VOCOS_REPO,
    quantize_int8: bool = False,
    opset: int = 17,
    model: nn.Module | None = None,
    n_mels: int = 100,
    check: bool = True,
) -> dict:
    """Export Vocos to output_path (FP32). Optionally also write an INT8 copy.

    Returns a small report with paths, sizes and (if check) the max/mean
    absolute error against PyTorch Vocos.decode for a few frame counts.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = load_vocos(repo_id)
    wrapper = VocosOnnxWrapper(model).cpu().eval()
    dummy = torch.randn(1, n_mels, 64) * 1.5 - 5.0
    with torch.no_grad():
        _export(wrapper, (dummy,), output_path, opset)

    import onnx

    graph = onnx.load(str(output_path))
    onnx.checker.check_model(graph)

    report: dict = {
        "vocos": str(output_path),
        "vocos_bytes": output_path.stat().st_size,
        "opset": opset,
        "istft_padding": wrapper.istft.padding,
        "n_fft": wrapper.istft.n_fft,
        "hop_length": wrapper.istft.hop_length,
    }
    if check:
        report["parity"] = check_vocos_parity(model, output_path, n_mels=n_mels)
    if quantize_int8:
        int8_path = output_path.with_name(
            VOCOS_ONNX_INT8_NAME if output_path.name == VOCOS_ONNX_NAME else output_path.stem + "_int8.onnx"
        )
        quantize_vocos_int8(output_path, int8_path)
        report["vocos_int8"] = str(int8_path)
        report["vocos_int8_bytes"] = int8_path.stat().st_size
        if check:
            report["parity_int8"] = check_vocos_parity(model, int8_path, n_mels=n_mels)
    return report


def run_vocos_onnx(onnx_path: str | Path, mel):
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    mel = np.asarray(mel, dtype=np.float32)
    if mel.ndim == 2:
        mel = mel[None]
    name = sess.get_inputs()[0].name
    return sess.run(None, {name: mel})[0]


def check_vocos_parity(
    model: nn.Module,
    onnx_path: str | Path,
    frame_lengths: tuple[int, ...] = (17, 85, 120),
    n_mels: int = 100,
    seed: int = 0,
) -> dict:
    import numpy as np

    gen = torch.Generator().manual_seed(seed)
    result: dict = {}
    worst = 0.0
    for frames in frame_lengths:
        mel = torch.randn(1, n_mels, frames, generator=gen) * 1.5 - 5.0
        with torch.no_grad():
            ref = model.decode(mel).cpu().numpy()
        out = run_vocos_onnx(onnx_path, mel.numpy())
        if out.shape != ref.shape:
            raise AssertionError(f"shape mismatch at T={frames}: {out.shape} vs {ref.shape}")
        diff = np.abs(out - ref)
        result[str(frames)] = {
            "samples": int(ref.shape[-1]),
            "max_abs_err": float(diff.max()),
            "mean_abs_err": float(diff.mean()),
        }
        worst = max(worst, float(diff.max()))
    result["max_abs_err"] = worst
    return result


def try_export_vocos_onnx(
    output_path: str | Path,
    repo_id: str = VOCOS_REPO,
    quantize_int8: bool = False,
    opset: int = 17,
    required: bool = False,
) -> dict | None:
    """Best-effort export: returns None (after a warning) if vocos or the download is unavailable."""
    try:
        return export_vocos_onnx(output_path, repo_id=repo_id, quantize_int8=quantize_int8, opset=opset)
    except Exception as exc:  # missing package, offline HF download, export failure
        if required:
            raise
        print(
            f"[lite-matcha] warning: could not export {VOCOS_ONNX_NAME} ({type(exc).__name__}: {exc}). "
            "The bundle will not contain the ONNX vocoder; install vocos and allow access to "
            f"Hugging Face {repo_id}, then re-run the export."
        )
        return None
