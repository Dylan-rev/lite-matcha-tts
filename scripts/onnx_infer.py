#!/usr/bin/env python3
"""Standalone ONNX Runtime inference for the exported mobile bundle."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _session(path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _ids_from_text(text: str, vocab: dict) -> list[int]:
    from lite_matcha.text.frontend import EnglishFrontend

    frontend = EnglishFrontend()
    # Prefer the exported table so a mobile client can stay in sync.
    symbol_to_id = vocab.get("symbol_to_id", {})
    phones = frontend.text_to_phonemes(text)
    unk = int(symbol_to_id.get("<unk>", 1))
    return [int(symbol_to_id.get(p, unk)) for p in phones]


def _expand(mu: np.ndarray, logw: np.ndarray, mask: np.ndarray, length_scale: float) -> tuple[np.ndarray, np.ndarray]:
    # mu: [1, C, T], logw/mask: [1, 1, T]
    durations = np.ceil(np.exp(logw) * length_scale).clip(min=1.0) * mask
    durations = durations.astype(np.int64).reshape(-1)
    frames = []
    mu_t = mu[0].transpose(1, 0)  # [T, C]
    for i, dur in enumerate(durations):
        if mask.reshape(-1)[i] <= 0:
            continue
        frames.append(np.repeat(mu_t[i : i + 1], int(dur), axis=0))
    if not frames:
        frames = [mu_t[:1]]
    mel_mu = np.concatenate(frames, axis=0).transpose(1, 0)[None, ...]
    # U-Net downsamples once; keep an even frame count.
    if mel_mu.shape[-1] % 2 == 1:
        mel_mu = np.concatenate([mel_mu, mel_mu[:, :, -1:]], axis=-1)
    y_mask = np.ones((1, 1, mel_mu.shape[-1]), dtype=np.float32)
    return mel_mu.astype(np.float32), y_mask


def synthesize_mel(
    bundle: Path,
    text: str,
    *,
    use_int8: bool = True,
    n_timesteps: int | None = None,
    temperature: float | None = None,
    length_scale: float | None = None,
) -> tuple[np.ndarray, dict]:
    config = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((bundle / "vocab.json").read_text(encoding="utf-8"))
    encoder_name = config["encoder_int8"] if use_int8 else config["encoder_fp32"]
    decoder_name = config["decoder_int8"] if use_int8 else config["decoder_fp32"]
    encoder = _session(bundle / encoder_name)
    decoder = _session(bundle / decoder_name)

    ids = _ids_from_text(text, vocab)
    phonemes = np.asarray(ids, dtype=np.int64)[None, :]
    lengths = np.asarray([len(ids)], dtype=np.int64)
    mu, logw, mask = encoder.run(None, {"phoneme_ids": phonemes, "lengths": lengths})
    mu_y, y_mask = _expand(
        mu.astype(np.float32),
        logw.astype(np.float32),
        mask.astype(np.float32),
        float(length_scale if length_scale is not None else config.get("length_scale", 1.0)),
    )

    steps = int(n_timesteps if n_timesteps is not None else config.get("n_timesteps", 6))
    temp = float(temperature if temperature is not None else config.get("temperature", 0.667))
    rng = np.random.default_rng(0)
    x = rng.standard_normal(mu_y.shape).astype(np.float32) * temp
    dt = 1.0 / max(steps, 1)
    t = 0.0
    for _ in range(steps):
        vel = decoder.run(
            None,
            {
                "x": x,
                "mask": y_mask,
                "mu": mu_y,
                "t": np.asarray([t], dtype=np.float32),
            },
        )[0]
        x = x + dt * vel.astype(np.float32)
        t += dt
    mel = x * float(config.get("mel_std", 1.0)) + float(config.get("mel_mean", 0.0))
    return mel.astype(np.float32), config


VOCOS_ONNX_NAME = "vocos_24khz.onnx"


def find_vocos_onnx(bundle: Path) -> Path | None:
    """Locate the exported Vocos ONNX vocoder in the bundle (manifest/config entry or default name)."""
    candidates = []
    for meta in ("manifest.json", "config.json"):
        meta_path = bundle / meta
        if meta_path.exists():
            try:
                name = json.loads(meta_path.read_text(encoding="utf-8")).get("vocos")
            except Exception:
                name = None
            if isinstance(name, str) and name:
                candidates.append(bundle / name)
    candidates.append(bundle / VOCOS_ONNX_NAME)
    for path in candidates:
        if path.exists():
            return path
    return None


def vocode_onnx(mel: np.ndarray, vocos_path: Path) -> np.ndarray:
    session = _session(vocos_path)
    mel_in = mel[None] if mel.ndim == 2 else mel
    name = session.get_inputs()[0].name
    audio = session.run(None, {name: np.ascontiguousarray(mel_in, dtype=np.float32)})[0]
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def _vocode_pytorch_vocos(mel_t: np.ndarray) -> np.ndarray:
    from vocos import Vocos
    import torch

    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
    wav = vocos.decode(torch.from_numpy(mel_t)[None])
    return wav.squeeze(0).detach().cpu().numpy()


def _vocode_griffinlim(mel_t: np.ndarray) -> np.ndarray:
    import torch
    from lite_matcha.audio.mel import griffin_lim_from_logmel

    wav = griffin_lim_from_logmel(torch.from_numpy(mel_t))
    return wav.detach().cpu().numpy()


def mel_to_wav(
    mel: np.ndarray,
    sample_rate: int = 24000,
    vocoder: str = "auto",
    bundle: Path | None = None,
) -> tuple[np.ndarray, str]:
    """Turn a log-mel [1, 100, T] or [100, T] into a waveform.

    vocoder:
      auto       - vocos_24khz.onnx in the bundle (pure ONNX Runtime), else PyTorch Vocos, else Griffin-Lim
      onnx       - require vocos_24khz.onnx in the bundle
      vocos      - PyTorch Vocos
      griffinlim - Griffin-Lim
    Returns (wav, backend_used).
    """
    mel_t = mel[0] if mel.ndim == 3 else mel
    mel_t = np.ascontiguousarray(mel_t, dtype=np.float32)
    if vocoder not in {"auto", "onnx", "vocos", "griffinlim"}:
        raise ValueError(f"unknown vocoder: {vocoder}")

    if vocoder in {"auto", "onnx"}:
        vocos_path = find_vocos_onnx(Path(bundle)) if bundle is not None else None
        if vocos_path is not None:
            return vocode_onnx(mel_t, vocos_path), "onnx"
        if vocoder == "onnx":
            raise FileNotFoundError(
                f"--vocoder onnx needs {VOCOS_ONNX_NAME} in {bundle}. "
                "Re-export the bundle with scripts/export_mobile_bundle.py (Vocos export is on by default)."
            )

    if vocoder in {"auto", "vocos"}:
        try:
            return _vocode_pytorch_vocos(mel_t), "vocos"
        except Exception as exc:
            if vocoder == "vocos":
                raise RuntimeError(
                    "Could not load PyTorch Vocos. Install vocos and allow the Hugging Face download, "
                    f"or use --vocoder onnx / griffinlim. Original error: {exc}"
                ) from exc
            print(f"[lite-matcha] PyTorch Vocos unavailable ({exc}); falling back to Griffin-Lim.")

    try:
        return _vocode_griffinlim(mel_t), "griffinlim"
    except Exception as exc:
        raise RuntimeError(
            "Could not vocode the predicted mel. Export the bundle with vocos_24khz.onnx, install vocos, "
            f"or keep torch/torchaudio available for the Griffin-Lim fallback. Original error: {exc}"
        ) from exc


def write_wav(path: Path, wav: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf

        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 1.0:
            wav = wav / peak
        sf.write(str(path), wav.astype(np.float32), sample_rate)
        return
    except Exception:
        import wave

        pcm = np.clip(wav, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(pcm.tobytes())


def main() -> None:
    from lite_matcha.text.chunking import (
        SPEED_PRESETS,
        concat_audio_chunks,
        resolve_length_scale,
        split_text_chunks,
    )

    parser = argparse.ArgumentParser(description="ONNX Runtime inference for Lite Matcha")
    parser.add_argument("--bundle", type=str, default="dist_mobile")
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--out", type=str, default="outputs/onnx_infer.wav")
    parser.add_argument("--fp32", action="store_true", help="Use FP32 ONNX instead of INT8")
    parser.add_argument(
        "--n-timesteps",
        "--steps",
        dest="n_timesteps",
        type=int,
        default=16,
        help="CFM Euler ODE steps (default: 16)",
    )
    parser.add_argument(
        "--length-scale",
        type=float,
        default=None,
        help="Duration multiplier; overrides --speed-preset when given",
    )
    parser.add_argument(
        "--speed-preset",
        choices=list(SPEED_PRESETS),
        default="normal",
        help="slow=1.30, word=1.20 (slow word reading), normal=1.07, fast=0.95",
    )
    parser.add_argument(
        "--no-chunk",
        action="store_true",
        help="Synthesize the whole text at once instead of splitting long text into sentences",
    )
    parser.add_argument("--max-chunk-words", type=int, default=26)
    parser.add_argument(
        "--vocoder",
        choices=["auto", "onnx", "vocos", "griffinlim"],
        default="auto",
        help="auto: vocos_24khz.onnx from the bundle if present, else PyTorch Vocos, else Griffin-Lim",
    )
    parser.add_argument(
        "--dsp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply DSP post-processing (default: on; disable with --no-dsp)",
    )
    parser.add_argument(
        "--dsp-mode",
        choices=["loudnorm", "full"],
        default="loudnorm",
        help=(
            "loudnorm (default): only -16 LUFS / -1 dBTP loudness normalization, because the "
            "training targets already carry the EQ; full: the complete 07_seedvc_loudnorm_16lufs EQ chain"
        ),
    )
    parser.add_argument("--air-gain-db", type=float, default=3.0)
    parser.add_argument("--target-lufs", type=float, default=-16.0)
    args = parser.parse_args()

    bundle = Path(args.bundle)
    length_scale = resolve_length_scale(args.speed_preset, args.length_scale)
    if args.no_chunk:
        chunks = [(args.text.strip(), 0.0)]
    else:
        chunks = split_text_chunks(args.text, max_words=args.max_chunk_words)

    t0 = time.perf_counter()
    waves: list[tuple[np.ndarray, float]] = []
    config: dict = {}
    vocoder_used = ""
    sample_rate = 24000
    for chunk, pause in chunks:
        mel, config = synthesize_mel(
            bundle,
            chunk,
            use_int8=not args.fp32,
            n_timesteps=args.n_timesteps,
            length_scale=length_scale,
        )
        sample_rate = int(config.get("sample_rate", 24000))
        wav, vocoder_used = mel_to_wav(
            mel,
            sample_rate=sample_rate,
            vocoder=args.vocoder,
            bundle=bundle,
        )
        waves.append((np.asarray(wav, dtype=np.float32).reshape(-1), pause))
    wav = concat_audio_chunks(waves, sample_rate=sample_rate)
    elapsed = time.perf_counter() - t0
    out = Path(args.out)
    write_wav(out, wav, sample_rate)
    if args.dsp:
        from lite_matcha.dsp import process_wav

        process_wav(out, out, air_gain_db=args.air_gain_db, target_lufs=args.target_lufs, mode=args.dsp_mode)
    duration = max(len(wav) / float(sample_rate), 1e-6)
    print(
        f"wrote {out}  vocoder={vocoder_used}  chunks={len(chunks)}  length_scale={length_scale}  "
        f"latency={elapsed:.3f}s  audio={duration:.3f}s  RTF={elapsed / duration:.3f}"
    )


if __name__ == "__main__":
    main()
