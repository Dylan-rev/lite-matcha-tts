#!/usr/bin/env python3
"""Synthesize a WAV from English text with Lite Matcha-TTS + Vocos."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from lite_matcha.audio.io import save_wav
from lite_matcha.checkpoint import load_model_from_ckpt
from lite_matcha.text.chunking import (
    SPEED_PRESETS,
    concat_audio_chunks,
    resolve_length_scale,
    split_text_chunks,
)
from lite_matcha.text.frontend import EnglishFrontend
from lite_matcha.utils.device import describe_device, get_device
from lite_matcha.vocoder import Vocoder

SAMPLE_RATE = 24000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lite Matcha-TTS inference")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--text", type=str, required=True, help="English word, sentence, or paragraph")
    p.add_argument("--out", type=str, default="outputs/infer.wav")
    p.add_argument(
        "--n-timesteps",
        "--steps",
        dest="n_timesteps",
        type=int,
        default=16,
        help="CFM Euler ODE steps (default: 16)",
    )
    p.add_argument("--temperature", type=float, default=0.667)
    p.add_argument(
        "--length-scale",
        type=float,
        default=None,
        help="Duration multiplier; overrides --speed-preset when given",
    )
    p.add_argument(
        "--speed-preset",
        choices=list(SPEED_PRESETS),
        default="normal",
        help="slow=1.30, word=1.20 (slow word reading), normal=1.07, fast=0.95",
    )
    p.add_argument(
        "--no-chunk",
        action="store_true",
        help="Synthesize the whole text at once instead of splitting long text into sentences",
    )
    p.add_argument("--max-chunk-words", type=int, default=26)
    p.add_argument("--solver", type=str, default="euler", choices=["euler", "midpoint"])
    p.add_argument("--vocoder", type=str, default="auto", choices=["auto", "vocos", "griffinlim"])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--use-ema", action="store_true", default=True)
    p.add_argument(
        "--dsp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply DSP post-processing (default: on; disable with --no-dsp)",
    )
    p.add_argument(
        "--dsp-mode",
        choices=["loudnorm", "full"],
        default="loudnorm",
        help=(
            "loudnorm (default): only -16 LUFS / -1 dBTP loudness normalization, because the "
            "training targets already carry the EQ; full: the complete 07_seedvc_loudnorm_16lufs EQ chain"
        ),
    )
    p.add_argument("--air-gain-db", type=float, default=3.0)
    p.add_argument("--target-lufs", type=float, default=-16.0)
    return p.parse_args()


def synthesize_chunk(model, frontend, text: str, args: argparse.Namespace, device, length_scale: float) -> torch.Tensor:
    ids = frontend.text_to_ids(text)
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    x_lengths = torch.tensor([len(ids)], dtype=torch.long, device=device)
    with torch.inference_mode():
        out = model.synthesise(
            x,
            x_lengths,
            n_timesteps=args.n_timesteps,
            temperature=args.temperature,
            length_scale=length_scale,
            solver=args.solver,
        )
    return out["mel"][0].cpu()


def main() -> None:
    args = parse_args()
    length_scale = resolve_length_scale(args.speed_preset, args.length_scale)
    device = get_device(args.device)
    print(f"device={device} ({describe_device(device)})")
    model, _ = load_model_from_ckpt(args.checkpoint, device, use_ema=args.use_ema)
    frontend = EnglishFrontend()

    if args.no_chunk:
        chunks = [(args.text.strip(), 0.0)]
    else:
        chunks = split_text_chunks(args.text, max_words=args.max_chunk_words)
    print("normalized:", frontend.normalize(args.text))
    print(f"length_scale={length_scale} chunks={len(chunks)}")

    vocoder = Vocoder(backend=args.vocoder, device="cpu")
    waves: list[tuple[np.ndarray, float]] = []
    frames = 0
    for i, (chunk, pause) in enumerate(chunks, start=1):
        if len(chunks) > 1:
            print(f"chunk {i}/{len(chunks)}: {chunk}  pause_after={pause:.2f}s")
        else:
            print("phonemes:", " ".join(frontend.text_to_phonemes(chunk)))
        mel = synthesize_chunk(model, frontend, chunk, args, device, length_scale)
        frames += int(mel.size(-1))
        wav = vocoder.decode(mel)
        if torch.is_tensor(wav):
            wav = wav.detach().cpu().numpy()
        waves.append((np.asarray(wav, dtype=np.float32).reshape(-1), pause))
    audio = concat_audio_chunks(waves, sample_rate=SAMPLE_RATE)
    save_wav(args.out, audio, SAMPLE_RATE)
    if args.dsp:
        from lite_matcha.dsp import process_wav

        process_wav(
            args.out,
            args.out,
            air_gain_db=args.air_gain_db,
            target_lufs=args.target_lufs,
            mode=args.dsp_mode,
        )
        print(f"applied DSP mode={args.dsp_mode} air_gain_db={args.air_gain_db} target_lufs={args.target_lufs}")
    print(f"wrote {Path(args.out).resolve()}  backend={vocoder.backend}  frames={frames}")


if __name__ == "__main__":
    main()
