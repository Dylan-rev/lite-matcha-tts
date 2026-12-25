"""Tests for the pure-ONNX Vocos export and the ONNX Runtime vocoder path."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from lite_matcha.vocos_onnx import (
    PureISTFT,
    VocosOnnxWrapper,
    export_vocos_onnx,
    run_vocos_onnx,
)

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src")}


def _vocos_istft(n_fft: int, hop: int, padding: str):
    spectral_ops = pytest.importorskip("vocos.spectral_ops")
    return spectral_ops.ISTFT(n_fft=n_fft, hop_length=hop, win_length=n_fft, padding=padding)


@pytest.mark.parametrize("padding", ["center", "same"])
@pytest.mark.parametrize("frames", [2, 5, 17, 85, 120])
def test_pure_istft_matches_vocos_istft(padding: str, frames: int):
    torch.manual_seed(frames)
    ref = _vocos_istft(1024, 256, padding)
    mine = PureISTFT(1024, 256, 1024, padding=padding, window=ref.window)
    spec = torch.randn(2, 513, frames, dtype=torch.complex64) * 3.0
    expected = ref(spec)
    actual = mine(spec.real.contiguous(), spec.imag.contiguous())
    assert actual.shape == expected.shape
    want = (frames - 1) * 256 if padding == "center" else frames * 256
    assert actual.shape[-1] == want
    assert (actual - expected).abs().max().item() < 1e-4


@pytest.mark.parametrize("padding", ["center", "same"])
def test_pure_istft_matches_torch_istft_center(padding: str):
    if padding == "same":
        pytest.skip("torch.istft only implements center=True padding")
    torch.manual_seed(1)
    window = torch.hann_window(1024)
    spec = torch.randn(1, 513, 40, dtype=torch.complex64)
    expected = torch.istft(spec, 1024, 256, 1024, window, center=True)
    actual = PureISTFT(1024, 256, 1024, padding="center", window=window)(spec.real, spec.imag)
    assert actual.shape == expected.shape
    assert (actual - expected).abs().max().item() < 1e-4


class _TinyBackbone(nn.Module):
    def __init__(self, n_mels: int, dim: int):
        super().__init__()
        self.embed = nn.Conv1d(n_mels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        return self.norm(x.transpose(1, 2))


class _TinyHead(nn.Module):
    """Same math as vocos.heads.ISTFTHead, with a small FFT for fast tests."""

    def __init__(self, dim: int, n_fft: int, hop: int, padding: str):
        super().__init__()
        self.out = nn.Linear(dim, n_fft + 2)
        spectral_ops = pytest.importorskip("vocos.spectral_ops")
        self.istft = spectral_ops.ISTFT(n_fft=n_fft, hop_length=hop, win_length=n_fft, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.out(x).transpose(1, 2)
        mag, p = x.chunk(2, dim=1)
        mag = torch.clip(torch.exp(mag), max=1e2)
        spec = mag * (torch.cos(p) + 1j * torch.sin(p))
        return self.istft(spec)


class TinyVocos(nn.Module):
    def __init__(self, padding: str = "center", n_mels: int = 100, dim: int = 32, n_fft: int = 64, hop: int = 16):
        super().__init__()
        self.backbone = _TinyBackbone(n_mels, dim)
        self.head = _TinyHead(dim, n_fft, hop, padding)

    def decode(self, mel: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(mel))


def _tiny(padding: str = "center") -> TinyVocos:
    torch.manual_seed(0)
    return TinyVocos(padding=padding).eval()


@pytest.mark.parametrize("padding", ["center", "same"])
def test_wrapper_matches_tiny_vocos(padding: str):
    model = _tiny(padding)
    wrapper = VocosOnnxWrapper(model)
    assert wrapper.istft.padding == padding
    for frames in (17, 85):
        mel = torch.randn(2, 100, frames)
        with torch.no_grad():
            ref = model.decode(mel)
            out = wrapper(mel)
        assert out.shape == ref.shape
        assert (out - ref).abs().max().item() < 1e-4


def test_exported_tiny_vocoder_runs_dynamic_lengths_in_onnxruntime(tmp_path: Path):
    import onnx

    model = _tiny("center")
    path = tmp_path / "vocos_24khz.onnx"
    report = export_vocos_onnx(path, model=model, opset=17, check=False)
    assert report["istft_padding"] == "center"

    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    assert [op.version for op in graph.opset_import if op.domain in ("", "ai.onnx")] == [17]
    ops = {node.op_type for node in graph.graph.node}
    assert "ConvTranspose" in ops
    assert not any("istft" in op.lower() or "dft" in op.lower() for op in ops)
    for value in list(graph.graph.input) + list(graph.graph.output) + list(graph.graph.value_info):
        assert value.type.tensor_type.elem_type != onnx.TensorProto.COMPLEX64
    inputs = {i.name: [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim] for i in graph.graph.input}
    outputs = {o.name: [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim] for o in graph.graph.output}
    assert inputs["mel"][0] == "batch" and inputs["mel"][2] == "n_frames"
    assert outputs["audio"] == ["batch", "n_samples"]

    for frames in (17, 120):
        mel = torch.randn(1, 100, frames) * 1.5 - 5.0
        with torch.no_grad():
            ref = model.decode(mel).numpy()
        out = run_vocos_onnx(path, mel.numpy())
        assert out.shape == (1, (frames - 1) * 16)
        assert np.abs(out - ref).max() < 1e-4

    # Batch dimension is dynamic too.
    mel = torch.randn(3, 100, 33)
    with torch.no_grad():
        ref = model.decode(mel).numpy()
    out = run_vocos_onnx(path, mel.numpy())
    assert out.shape == ref.shape == (3, 32 * 16)
    assert np.abs(out - ref).max() < 1e-4


def test_optional_int8_vocoder_export(tmp_path: Path):
    model = _tiny("center")
    path = tmp_path / "vocos_24khz.onnx"
    report = export_vocos_onnx(path, model=model, quantize_int8=True, check=False)
    assert Path(report["vocos_int8"]).name == "vocos_24khz_int8.onnx"
    assert (tmp_path / "vocos_24khz_int8.onnx").exists()
    out = run_vocos_onnx(tmp_path / "vocos_24khz_int8.onnx", torch.randn(1, 100, 20).numpy())
    assert out.shape == (1, 19 * 16)
    assert np.isfinite(out).all()


def test_export_onnx_cli_writes_manifest(tmp_path: Path):
    out_dir = tmp_path / "onnx"
    proc = subprocess.run(
        [sys.executable, str(REPO / "export_onnx.py"), "--out-dir", str(out_dir), "--skip-parity", "--no-int8"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=ENV,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["encoder"] == "encoder.onnx"
    assert manifest["decoder_step"] == "decoder_step.onnx"
    if (out_dir / "vocos_24khz.onnx").exists():
        assert manifest["vocos"] == "vocos_24khz.onnx"
    else:
        assert "vocos" not in manifest
        assert "warning" in proc.stdout


def test_export_onnx_cli_no_vocos(tmp_path: Path):
    out_dir = tmp_path / "onnx_novocos"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "export_onnx.py"),
            "--out-dir",
            str(out_dir),
            "--skip-parity",
            "--no-int8",
            "--no-vocos",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=ENV,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "vocos" not in manifest
    assert not (out_dir / "vocos_24khz.onnx").exists()


def _export_bundle_without_vocos(bundle: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "export_mobile_bundle.py"), "--out-dir", str(bundle), "--no-vocos"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=ENV,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mobile_bundle_manifest_without_vocos(tmp_path: Path):
    bundle = tmp_path / "bundle"
    _export_bundle_without_vocos(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["encoder_int8"] == "model_int8.onnx"
    assert "vocos" not in manifest
    assert not (bundle / "vocos_24khz.onnx").exists()


def test_onnx_infer_pure_onnx_vocoder_path(tmp_path: Path):
    bundle = tmp_path / "bundle"
    _export_bundle_without_vocos(bundle)

    # Put a tiny exported vocoder where the real vocos_24khz.onnx would be.
    model = _tiny("center")
    export_vocos_onnx(bundle / "vocos_24khz.onnx", model=model, check=False)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    manifest["vocos"] = "vocos_24khz.onnx"
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    out = tmp_path / "pure_onnx.wav"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "onnx_infer.py"),
            "--bundle",
            str(bundle),
            "--text",
            "Hello, world.",
            "--out",
            str(out),
            "--n-timesteps",
            "2",
            "--vocoder",
            "onnx",
            "--no-dsp",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=ENV,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "vocoder=onnx" in proc.stdout
    import soundfile as sf

    audio, sr = sf.read(str(out), dtype="float32")
    assert sr == 24000
    assert audio.size > 100
    assert np.isfinite(audio).all()
    assert float(np.abs(audio).max()) > 0.0

    # The pure ONNX path must not import torch.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['onnx_infer.py', '--bundle', %r, '--text', 'Hi.', '--out', %r,"
                " '--n-timesteps', '2', '--vocoder', 'onnx', '--no-dsp']\n"
                "runpy.run_path(%r, run_name='__main__')\n"
                "assert 'torch' not in sys.modules, 'torch was imported'\n"
                "assert 'vocos' not in sys.modules, 'vocos was imported'\n"
                "print('no-torch-ok')\n"
            )
            % (str(bundle), str(tmp_path / "probe.wav"), str(REPO / "scripts" / "onnx_infer.py")),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=ENV,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr
    assert "no-torch-ok" in probe.stdout


def test_onnx_infer_vocoder_onnx_requires_file(tmp_path: Path):
    bundle = tmp_path / "bundle"
    _export_bundle_without_vocos(bundle)
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "onnx_infer.py"),
            "--bundle",
            str(bundle),
            "--text",
            "Hello.",
            "--out",
            str(tmp_path / "x.wav"),
            "--vocoder",
            "onnx",
            "--no-dsp",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=ENV,
    )
    assert proc.returncode != 0
    assert "vocos_24khz.onnx" in (proc.stdout + proc.stderr)


def test_colab_defaults_target_hattie():
    nb = json.loads((REPO / "colab_train.ipynb").read_text(encoding="utf-8"))
    blob = "\n".join(
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]
    )
    assert "ENABLE_SEEDVC = True" in blob
    assert "ENABLE_SEEDVC = False" not in blob
    assert 'CORPUS = "data/corpus_pro.txt"' in blob
    assert 'REF_AUDIO = "assets/ref_vocal.wav"' in blob
    assert "tmp-" not in blob
