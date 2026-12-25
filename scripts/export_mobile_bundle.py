#!/usr/bin/env python3
"""Export a self-contained mobile/edge ONNX bundle."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lite_matcha.checkpoint import load_model_from_ckpt  # noqa: E402
from lite_matcha.models.matcha import build_model, count_parameters  # noqa: E402
from lite_matcha.onnx_export import export_acoustic_onnx, quantize_dynamic_int8  # noqa: E402
from lite_matcha.vocos_onnx import VOCOS_ONNX_NAME, try_export_vocos_onnx  # noqa: E402
from lite_matcha.symbols import SYMBOL_TO_ID, SYMBOLS, VOCAB_SIZE  # noqa: E402

README_MOBILE = """# Lite Matcha mobile / edge bundle

This folder is a self-contained inference bundle: acoustic model plus the
Vocos 24 kHz vocoder exported with standard ONNX operators only.

Files:
- `model_fp32.onnx` / `model_int8.onnx`: text encoder + duration predictor
- `decoder_step_fp32.onnx` / `decoder_step_int8.onnx`: one OT-CFM velocity step
- `vocos_24khz.onnx`: Vocos mel vocoder, input `mel` [B, 100, T], output `audio` [B, samples]
- `vocab.json`: phoneme symbol table
- `config.json`: mel stats, sample rate, ODE defaults
- `manifest.json`: list of the exported model files

Run on device or desktop:

```bash
python scripts/onnx_infer.py --bundle dist_mobile --text "Hello, world." --out outputs/onnx_demo.wav --dsp
```

Pipeline:
1. Convert English text to phoneme IDs with `vocab.json`
2. Run the encoder ONNX model to get `mu` and `logw`
3. Expand durations and run 4-8 Euler steps of the decoder
4. Denormalize the mel spectrogram
5. Run `vocos_24khz.onnx` to get 24 kHz WAV (no PyTorch needed)
"""


def export_bundle(
    checkpoint: str | None,
    out_dir: Path,
    stats: dict | None = None,
    with_vocos: bool = True,
    vocos_required: bool = False,
    vocos_int8: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    if checkpoint:
        model, cfg = load_model_from_ckpt(checkpoint, device, use_ema=True)
        stats = stats or {}
        if not stats and checkpoint:
            payload_stats = cfg.get("data_statistics", {})
            stats = {
                "mel_mean": float(payload_stats.get("mel_mean", 0.0)),
                "mel_std": float(payload_stats.get("mel_std", 1.0)),
            }
    else:
        model = build_model({"model": {"n_vocab": VOCAB_SIZE, "n_feats": 100}}).eval()
        cfg = {}
        stats = stats or {"mel_mean": 0.0, "mel_std": 1.0}

    tmp = out_dir / "_export_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    paths = export_acoustic_onnx(model, tmp, opset=17)
    enc_i8 = quantize_dynamic_int8(paths["encoder"], tmp / "encoder.int8.onnx")
    dec_i8 = quantize_dynamic_int8(paths["decoder_step"], tmp / "decoder_step.int8.onnx")

    shutil.copy2(paths["encoder"], out_dir / "model_fp32.onnx")
    shutil.copy2(paths["decoder_step"], out_dir / "decoder_step_fp32.onnx")
    shutil.copy2(enc_i8, out_dir / "model_int8.onnx")
    shutil.copy2(dec_i8, out_dir / "decoder_step_int8.onnx")

    vocab = {"symbols": SYMBOLS, "symbol_to_id": SYMBOL_TO_ID, "vocab_size": VOCAB_SIZE}
    (out_dir / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    config = {
        "sample_rate": 24000,
        "n_mels": 100,
        "n_feats": 100,
        "n_timesteps": 6,
        "temperature": 0.667,
        "length_scale": 1.0,
        "mel_mean": float(stats.get("mel_mean", getattr(model.mel_mean, "item", lambda: 0.0)())),
        "mel_std": float(stats.get("mel_std", getattr(model.mel_std, "item", lambda: 1.0)())),
        "n_params": count_parameters(model),
        "encoder_fp32": "model_fp32.onnx",
        "encoder_int8": "model_int8.onnx",
        "decoder_fp32": "decoder_step_fp32.onnx",
        "decoder_int8": "decoder_step_int8.onnx",
        "checkpoint": checkpoint,
    }
    # mel_mean/std may be tensors
    if hasattr(model.mel_mean, "detach"):
        config["mel_mean"] = float(model.mel_mean.detach().cpu().reshape(-1)[0])
        config["mel_std"] = float(model.mel_std.detach().cpu().reshape(-1)[0])
    manifest = {
        "opset": 17,
        "sample_rate": 24000,
        "n_mels": 100,
        "encoder_fp32": "model_fp32.onnx",
        "encoder_int8": "model_int8.onnx",
        "decoder_fp32": "decoder_step_fp32.onnx",
        "decoder_int8": "decoder_step_int8.onnx",
    }
    vocos_path = out_dir / VOCOS_ONNX_NAME
    vocos_int8_path = out_dir / "vocos_24khz_int8.onnx"
    if with_vocos:
        vocos_report = try_export_vocos_onnx(vocos_path, quantize_int8=vocos_int8, required=vocos_required)
        if vocos_report is not None:
            manifest["vocos"] = VOCOS_ONNX_NAME
            config["vocos"] = VOCOS_ONNX_NAME
            if "vocos_int8" in vocos_report:
                manifest["vocos_int8"] = Path(vocos_report["vocos_int8"]).name
        else:
            # Drop a stale vocoder left by an earlier export.
            vocos_path.unlink(missing_ok=True)
            vocos_int8_path.unlink(missing_ok=True)
    else:
        vocos_path.unlink(missing_ok=True)
        vocos_int8_path.unlink(missing_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "README_MOBILE.md").write_text(README_MOBILE, encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Lite Matcha mobile bundle")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="dist_mobile")
    parser.add_argument(
        "--vocos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export vocos_24khz.onnx into the bundle (default: on)",
    )
    parser.add_argument(
        "--vocos-required",
        action="store_true",
        help="Fail instead of warning if the Vocos ONNX export is not possible",
    )
    parser.add_argument(
        "--vocos-int8",
        action="store_true",
        help="Also write vocos_24khz_int8.onnx (FP32 is recommended for the vocoder)",
    )
    args = parser.parse_args()
    out = export_bundle(
        args.ckpt,
        Path(args.out_dir),
        with_vocos=args.vocos,
        vocos_required=args.vocos_required,
        vocos_int8=args.vocos_int8,
    )
    print(f"wrote mobile bundle to {out}")


if __name__ == "__main__":
    main()
