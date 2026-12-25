#!/usr/bin/env python3
"""Export the acoustic model to ONNX and optionally apply dynamic INT8 quantization.

By default the Vocos 24 kHz vocoder is exported as well (vocos_24khz.onnx,
standard ONNX ops only), and a manifest.json lists the exported files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lite_matcha.checkpoint import load_model_from_ckpt
from lite_matcha.models.matcha import build_model, count_parameters
from lite_matcha.onnx_export import (
    export_acoustic_onnx,
    quantize_dynamic_int8,
    verify_decoder_parity,
    verify_encoder_parity,
)
from lite_matcha.symbols import VOCAB_SIZE
from lite_matcha.vocos_onnx import VOCOS_ONNX_NAME, VOCOS_REPO, try_export_vocos_onnx


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Lite Matcha-TTS to ONNX")
    p.add_argument("--checkpoint", type=str, default=None, help="Optional trained checkpoint")
    p.add_argument("--out-dir", type=str, default="outputs/onnx")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--int8", action="store_true", default=True)
    p.add_argument("--no-int8", action="store_true")
    p.add_argument("--skip-parity", action="store_true")
    p.add_argument(
        "--vocos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export the Vocos 24 kHz vocoder to vocos_24khz.onnx (default: on)",
    )
    p.add_argument(
        "--vocos-required",
        action="store_true",
        help="Fail instead of warning when the Vocos export is not possible (missing package or offline)",
    )
    p.add_argument(
        "--vocos-int8",
        action="store_true",
        help="Also write vocos_24khz_int8.onnx (smaller, but FP32 is recommended for the vocoder)",
    )
    p.add_argument("--vocos-repo", type=str, default=VOCOS_REPO)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu")
    if args.checkpoint:
        model, _ = load_model_from_ckpt(args.checkpoint, device, use_ema=True)
    else:
        model = build_model({"model": {"n_vocab": VOCAB_SIZE, "n_feats": 100}}).eval()
        print("No checkpoint provided; exporting randomly initialized weights for graph verification.")

    out_dir = Path(args.out_dir)
    paths = export_acoustic_onnx(model, out_dir, opset=args.opset)
    report = {
        "n_params": count_parameters(model),
        "encoder_onnx": str(paths["encoder"]),
        "decoder_step_onnx": str(paths["decoder_step"]),
    }
    if not args.skip_parity:
        report["encoder_max_diff"] = verify_encoder_parity(model, paths["encoder"], atol=2e-3)
        report["decoder_max_diff"] = verify_decoder_parity(model, paths["decoder_step"], atol=2e-3)

    do_int8 = args.int8 and not args.no_int8
    if do_int8:
        enc_i8 = quantize_dynamic_int8(paths["encoder"])
        dec_i8 = quantize_dynamic_int8(paths["decoder_step"])
        report["encoder_int8"] = str(enc_i8)
        report["decoder_int8"] = str(dec_i8)
        # INT8 is allowed a looser tolerance.
        report["encoder_int8_max_diff"] = verify_encoder_parity(model, enc_i8, atol=0.35)
        report["decoder_int8_max_diff"] = verify_decoder_parity(model, dec_i8, atol=0.75)

    manifest = {
        "opset": args.opset,
        "sample_rate": 24000,
        "n_mels": 100,
        "encoder": paths["encoder"].name,
        "decoder_step": paths["decoder_step"].name,
    }
    if do_int8:
        manifest["encoder_int8"] = enc_i8.name
        manifest["decoder_step_int8"] = dec_i8.name

    if args.vocos:
        vocos_report = try_export_vocos_onnx(
            out_dir / VOCOS_ONNX_NAME,
            repo_id=args.vocos_repo,
            quantize_int8=args.vocos_int8,
            opset=args.opset,
            required=args.vocos_required,
        )
        if vocos_report is not None:
            report["vocos"] = vocos_report
            manifest["vocos"] = VOCOS_ONNX_NAME
            if "vocos_int8" in vocos_report:
                manifest["vocos_int8"] = Path(vocos_report["vocos_int8"]).name
    else:
        print("Skipping Vocos ONNX export (--no-vocos).")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
