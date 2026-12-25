#!/usr/bin/env python3
"""Synthesize a WAV from English text with Lite Matcha-TTS + Vocos."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lite_matcha.audio.io import save_wav
from lite_matcha.checkpoint import load_model_from_ckpt
from lite_matcha.text.frontend import EnglishFrontend
from lite_matcha.utils.device import describe_device, get_device
from lite_matcha.vocoder import Vocoder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lite Matcha-TTS inference")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--text", type=str, required=True, help="English word or sentence")
    p.add_argument("--out", type=str, default="outputs/infer.wav")
    p.add_argument("--n-timesteps", type=int, default=6)
    p.add_argument("--temperature", type=float, default=0.667)
    p.add_argument("--length-scale", type=float, default=1.0)
    p.add_argument("--solver", type=str, default="euler", choices=["euler", "midpoint"])
    p.add_argument("--vocoder", type=str, default="auto", choices=["auto", "vocos", "griffinlim"])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--use-ema", action="store_true", default=True)
    p.add_argument(
        "--dsp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply the 07_seedvc_loudnorm_16lufs DSP preset (default: on; disable with --no-dsp)",
    )
    p.add_argument("--air-gain-db", type=float, default=3.0)
    p.add_argument("--target-lufs", type=float, default=-16.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"device={device} ({describe_device(device)})")
    model, _ = load_model_from_ckpt(args.checkpoint, device, use_ema=args.use_ema)
    frontend = EnglishFrontend()
    ids = frontend.text_to_ids(args.text)
    phonemes = frontend.text_to_phonemes(args.text)
    print("normalized:", frontend.normalize(args.text))
    print("phonemes:", " ".join(phonemes))
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    x_lengths = torch.tensor([len(ids)], dtype=torch.long, device=device)
    with torch.inference_mode():
        out = model.synthesise(
            x,
            x_lengths,
            n_timesteps=args.n_timesteps,
            temperature=args.temperature,
            length_scale=args.length_scale,
            solver=args.solver,
        )
    mel = out["mel"][0].cpu()
    vocoder = Vocoder(backend=args.vocoder, device="cpu")
    wav = vocoder.decode(mel)
    save_wav(args.out, wav, 24000)
    if args.dsp:
        from lite_matcha.dsp import process_wav

        process_wav(args.out, args.out, air_gain_db=args.air_gain_db, target_lufs=args.target_lufs)
        print(f"applied DSP polish air_gain_db={args.air_gain_db} target_lufs={args.target_lufs}")
    print(f"wrote {Path(args.out).resolve()}  backend={vocoder.backend}  frames={mel.size(-1)}")


if __name__ == "__main__":
    main()
