"""ONNX export, INT8 quantization, and runtime smoke helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from lite_matcha.models.matcha import LiteMatchaTTS


class EncoderONNX(nn.Module):
    def __init__(self, model: LiteMatchaTTS):
        super().__init__()
        self.encoder = model.encoder

    def forward(self, phoneme_ids: torch.Tensor, lengths: torch.Tensor):
        mu, logw, mask = self.encoder(phoneme_ids, lengths)
        return mu, logw, mask


class DecoderStepONNX(nn.Module):
    def __init__(self, model: LiteMatchaTTS):
        super().__init__()
        self.estimator = model.decoder.estimator

    def forward(self, x: torch.Tensor, mask: torch.Tensor, mu: torch.Tensor, t: torch.Tensor):
        return self.estimator(x, mask, mu, t)


def _export(module: nn.Module, args: tuple, path: Path, input_names, output_names, dynamic_axes, opset: int):
    module.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(module, args, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(module, args, str(path), **kwargs)


def export_acoustic_onnx(
    model: LiteMatchaTTS,
    out_dir: str | Path,
    opset: int = 17,
    text_len: int = 16,
    mel_len: int = 32,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    encoder = EncoderONNX(model)
    decoder = DecoderStepONNX(model)

    phonemes = torch.randint(1, model.n_vocab, (1, text_len), dtype=torch.long)
    lengths = torch.tensor([text_len], dtype=torch.long)
    enc_path = out_dir / "encoder.onnx"
    _export(
        encoder,
        (phonemes, lengths),
        enc_path,
        ["phoneme_ids", "lengths"],
        ["mu", "logw", "mask"],
        {
            "phoneme_ids": {0: "batch", 1: "text"},
            "lengths": {0: "batch"},
            "mu": {0: "batch", 2: "text"},
            "logw": {0: "batch", 2: "text"},
            "mask": {0: "batch", 2: "text"},
        },
        opset,
    )

    x = torch.randn(1, model.n_feats, mel_len)
    mask = torch.ones(1, 1, mel_len)
    mu = torch.randn(1, model.n_feats, mel_len)
    t = torch.zeros(1)
    dec_path = out_dir / "decoder_step.onnx"
    _export(
        decoder,
        (x, mask, mu, t),
        dec_path,
        ["x", "mask", "mu", "t"],
        ["velocity"],
        {
            "x": {0: "batch", 2: "frames"},
            "mask": {0: "batch", 2: "frames"},
            "mu": {0: "batch", 2: "frames"},
            "t": {0: "batch"},
            "velocity": {0: "batch", 2: "frames"},
        },
        opset,
    )
    return {"encoder": enc_path, "decoder_step": dec_path}


def quantize_dynamic_int8(onnx_path: str | Path, out_path: str | Path | None = None) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_path = Path(onnx_path)
    out_path = Path(out_path) if out_path else onnx_path.with_name(onnx_path.stem + ".int8.onnx")
    quantize_dynamic(str(onnx_path), str(out_path), weight_type=QuantType.QInt8)
    return out_path


def run_onnx(path: str | Path, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)


def verify_encoder_parity(model: LiteMatchaTTS, onnx_path: str | Path, atol: float = 1e-4) -> float:
    model = model.cpu().eval()
    phonemes = torch.randint(1, model.n_vocab, (2, 12), dtype=torch.long)
    lengths = torch.tensor([12, 9], dtype=torch.long)
    phonemes[1, 9:] = 0
    with torch.no_grad():
        mu, logw, mask = model.encoder(phonemes, lengths)
    outs = run_onnx(
        onnx_path,
        {"phoneme_ids": phonemes.numpy(), "lengths": lengths.numpy()},
    )
    diffs = [
        float(np.max(np.abs(outs[0] - mu.numpy()))),
        float(np.max(np.abs(outs[1] - logw.numpy()))),
        float(np.max(np.abs(outs[2] - mask.numpy()))),
    ]
    max_diff = max(diffs)
    if max_diff > atol:
        raise AssertionError(f"Encoder ONNX parity failed: max diff {max_diff} > {atol}")
    return max_diff


def verify_decoder_parity(model: LiteMatchaTTS, onnx_path: str | Path, atol: float = 1e-4) -> float:
    model = model.cpu().eval()
    x = torch.randn(2, model.n_feats, 24)
    mask = torch.ones(2, 1, 24)
    mask[1, :, 20:] = 0
    mu = torch.randn(2, model.n_feats, 24)
    t = torch.tensor([0.3, 0.7])
    with torch.no_grad():
        vel = model.decoder.estimator(x, mask, mu, t)
    outs = run_onnx(
        onnx_path,
        {"x": x.numpy(), "mask": mask.numpy(), "mu": mu.numpy(), "t": t.numpy()},
    )
    max_diff = float(np.max(np.abs(outs[0] - vel.numpy())))
    if max_diff > atol:
        raise AssertionError(f"Decoder ONNX parity failed: max diff {max_diff} > {atol}")
    return max_diff
