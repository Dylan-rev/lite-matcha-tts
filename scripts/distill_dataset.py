#!/usr/bin/env python3
"""Build an LJSpeech-compatible distillation corpus.

Stage 1: base English TTS (edge-tts, or a mock backend for tests)
Stage 2: optional pitch-locked Seed-VC conversion
Stage 3: optional DSP + loudness polish

The output directory matches LJSpeech layout:
  <output_dir>/metadata.csv
  <output_dir>/wavs/<utt_id>.wav
and can be passed straight to:
  python scripts/prepare_ljspeech.py --ljspeech-dir <output_dir>
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lite_matcha.dsp import (  # noqa: E402
    DEFAULT_AIR_GAIN_DB,
    DEFAULT_TARGET_LUFS,
    SAMPLE_RATE,
    convert_to_wav_24k,
    process_wav,
    require_ffmpeg,
)


def read_corpus(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        lines.append(text)
    if not lines:
        raise ValueError(f"No usable utterances found in {path}")
    return lines


def make_utt_id(index: int) -> str:
    return f"utt_{index:04d}"


def validate_wav(path: Path, sample_rate: int = SAMPLE_RATE) -> None:
    if not path.exists() or path.stat().st_size < 64:
        raise RuntimeError(f"WAV missing or empty: {path}")
    audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
    if audio.size == 0:
        raise RuntimeError(f"WAV has no samples: {path}")
    if not np.isfinite(audio).all():
        raise RuntimeError(f"WAV contains NaN/Inf: {path}")
    if sr != sample_rate:
        raise RuntimeError(f"WAV sample rate {sr} != {sample_rate}: {path}")
    if audio.shape[1] != 1:
        raise RuntimeError(f"WAV is not mono: {path}")
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0:
        raise RuntimeError(f"WAV is silent: {path}")


def write_tone_wav(path: Path, text: str, sample_rate: int = SAMPLE_RATE) -> None:
    """Deterministic mock TTS used by tests and offline dry-runs."""
    duration = min(2.4, 1.2 + 0.08 * max(len(text.split()), 1))
    t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)
    freq = 180.0 + (sum(ord(ch) for ch in text) % 80)
    wav = 0.18 * np.sin(2 * np.pi * freq * t)
    fade = min(240, wav.size // 8)
    if fade > 0:
        wav[:fade] *= np.linspace(0.0, 1.0, fade)
        wav[-fade:] *= np.linspace(1.0, 0.0, fade)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sample_rate, subtype="PCM_16")


async def _edge_tts_save(text: str, voice: str, rate: str, dest: Path) -> None:
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError(
            "edge-tts is not installed. Run: pip install edge-tts"
        ) from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
    await communicate.save(str(dest))


def synthesize_edge_tts(
    text: str,
    dest_wav: Path,
    *,
    voice: str,
    rate: str,
    retries: int,
) -> None:
    last_error: Exception | None = None
    tmp_mp3 = dest_wav.with_suffix(".mp3")
    for attempt in range(1, retries + 1):
        try:
            asyncio.run(_edge_tts_save(text, voice, rate, tmp_mp3))
            convert_to_wav_24k(tmp_mp3, dest_wav)
            validate_wav(dest_wav)
            tmp_mp3.unlink(missing_ok=True)
            return
        except Exception as exc:  # noqa: BLE001 - retry any synthesis failure
            last_error = exc
            tmp_mp3.unlink(missing_ok=True)
            dest_wav.unlink(missing_ok=True)
            time.sleep(min(2 ** (attempt - 1), 8))
    raise RuntimeError(f"edge-tts failed after {retries} retries: {last_error}")


def run_seed_vc(
    source_wav: Path,
    dest_wav: Path,
    *,
    ref_audio: Path,
    seed_vc_dir: Path,
    seed_vc_python: str,
    f0_condition: bool,
    auto_f0_adjust: bool,
    semi_tone_shift: int,
    diffusion_steps: int,
    length_adjust: float,
    inference_cfg_rate: float,
    retries: int,
) -> None:
    inference_py = seed_vc_dir / "inference.py"
    if not inference_py.exists():
        raise FileNotFoundError(
            f"Seed-VC inference.py not found at {inference_py}. "
            "Clone https://github.com/Plachtaa/seed-vc and pass --seed-vc-dir."
        )
    if not ref_audio.exists():
        raise FileNotFoundError(f"Reference audio not found: {ref_audio}")

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp_dir = dest_wav.parent / f".vc_{dest_wav.stem}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            seed_vc_python,
            str(inference_py),
            "--source",
            str(source_wav),
            "--target",
            str(ref_audio),
            "--output",
            str(tmp_dir),
            "--diffusion-steps",
            str(diffusion_steps),
            "--length-adjust",
            str(length_adjust),
            "--inference-cfg-rate",
            str(inference_cfg_rate),
            "--f0-condition",
            "True" if f0_condition else "False",
            "--auto-f0-adjust",
            "True" if auto_f0_adjust else "False",
            "--semi-tone-shift",
            str(semi_tone_shift),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(seed_vc_dir),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr or proc.stdout or "Seed-VC failed")
            wavs = sorted(tmp_dir.glob("*.wav"))
            if not wavs:
                raise RuntimeError(f"Seed-VC produced no WAV in {tmp_dir}")
            convert_to_wav_24k(wavs[0], dest_wav)
            validate_wav(dest_wav)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            shutil.rmtree(tmp_dir, ignore_errors=True)
            dest_wav.unlink(missing_ok=True)
            time.sleep(min(2 ** (attempt - 1), 8))
    raise RuntimeError(f"Seed-VC failed after {retries} retries: {last_error}")


def write_metadata(output_dir: Path, rows: list[tuple[str, str]]) -> None:
    meta = output_dir / "metadata.csv"
    with meta.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="|", lineterminator="\n")
        for utt_id, text in rows:
            writer.writerow([utt_id, text, text])


def distill(args: argparse.Namespace) -> None:
    require_ffmpeg()
    corpus = read_corpus(Path(args.corpus))
    output_dir = Path(args.output_dir)
    wav_dir = output_dir / "wavs"
    work_dir = output_dir / ".work"
    base_dir = work_dir / "base"
    vc_dir = work_dir / "vc"
    wav_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    vc_dir.mkdir(parents=True, exist_ok=True)

    rows = [(make_utt_id(i + 1), text) for i, text in enumerate(corpus)]
    write_metadata(output_dir, rows)

    pending: list[tuple[str, str]] = []
    skipped = 0
    for utt_id, text in rows:
        final_wav = wav_dir / f"{utt_id}.wav"
        if args.resume and final_wav.exists():
            try:
                validate_wav(final_wav)
                skipped += 1
                continue
            except Exception:
                final_wav.unlink(missing_ok=True)
        pending.append((utt_id, text))

    print(f"corpus={len(rows)} pending={len(pending)} resumed={skipped} skip_vc={args.skip_vc} dsp={args.dsp}")

    async def _stage1() -> None:
        sem = asyncio.Semaphore(max(1, int(args.concurrency)))

        async def _one(utt_id: str, text: str) -> None:
            dest = base_dir / f"{utt_id}.wav"
            if args.resume and dest.exists():
                try:
                    validate_wav(dest)
                    return
                except Exception:
                    dest.unlink(missing_ok=True)
            async with sem:
                if args.tts_backend == "mock":
                    write_tone_wav(dest, text)
                    validate_wav(dest)
                    print(f"[tts:mock] {utt_id}")
                    return
                await asyncio.to_thread(
                    synthesize_edge_tts,
                    text,
                    dest,
                    voice=args.voice,
                    rate=args.rate,
                    retries=args.retries,
                )
                print(f"[tts] {utt_id}")

        await asyncio.gather(*[_one(utt_id, text) for utt_id, text in pending])

    if pending:
        asyncio.run(_stage1())

    for utt_id, _text in pending:
        base_wav = base_dir / f"{utt_id}.wav"
        validate_wav(base_wav)
        converted = vc_dir / f"{utt_id}.wav"
        if args.skip_vc:
            convert_to_wav_24k(base_wav, converted)
        else:
            if not args.ref_audio:
                raise SystemExit("--ref-audio is required unless --skip-vc is set")
            run_seed_vc(
                base_wav,
                converted,
                ref_audio=Path(args.ref_audio),
                seed_vc_dir=Path(args.seed_vc_dir),
                seed_vc_python=args.seed_vc_python,
                f0_condition=args.f0_condition,
                auto_f0_adjust=args.auto_f0_adjust,
                semi_tone_shift=args.semi_tone_shift,
                diffusion_steps=args.diffusion_steps,
                length_adjust=args.length_adjust,
                inference_cfg_rate=args.inference_cfg_rate,
                retries=args.retries,
            )
            print(f"[vc] {utt_id}")

        final_wav = wav_dir / f"{utt_id}.wav"
        if args.dsp:
            process_wav(
                converted,
                final_wav,
                air_gain_db=args.air_gain_db,
                target_lufs=args.target_lufs,
            )
            print(f"[dsp] {utt_id}")
        else:
            convert_to_wav_24k(converted, final_wav)
        validate_wav(final_wav)
        print(f"[done] {utt_id}")

    # Final integrity check for the whole split, including resumed files.
    for utt_id, _text in rows:
        validate_wav(wav_dir / f"{utt_id}.wav")
    print(f"wrote LJSpeech-compatible dataset to {output_dir}")


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "t", "yes", "y"}:
        return True
    if lowered in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got {value!r}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Distill an LJSpeech-format voice dataset")
    p.add_argument("--corpus", type=str, default="data/sample_corpus.txt")
    p.add_argument("--output-dir", type=str, default="data/distilled_ljspeech")
    p.add_argument("--voice", type=str, default="en-US-AvaNeural")
    p.add_argument("--rate", type=str, default="-8%")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--tts-backend", choices=["edge", "mock"], default="edge")
    p.add_argument("--skip-vc", action="store_true", help="Skip Seed-VC and keep the base TTS voice")
    p.add_argument("--ref-audio", type=str, default=None, help="Target speaker reference WAV for Seed-VC")
    p.add_argument("--seed-vc-dir", type=str, default="third_party/seed-vc")
    p.add_argument("--seed-vc-python", type=str, default=sys.executable)
    p.add_argument("--f0-condition", type=str2bool, default=True)
    p.add_argument("--auto-f0-adjust", type=str2bool, default=False)
    p.add_argument("--semi-tone-shift", type=int, default=2)
    p.add_argument("--diffusion-steps", type=int, default=20)
    p.add_argument("--length-adjust", type=float, default=1.0)
    p.add_argument("--inference-cfg-rate", type=float, default=0.7)
    p.add_argument("--dsp", dest="dsp", action="store_true", default=True)
    p.add_argument("--no-dsp", dest="dsp", action="store_false")
    p.add_argument("--air-gain-db", type=float, default=DEFAULT_AIR_GAIN_DB)
    p.add_argument("--target-lufs", type=float, default=DEFAULT_TARGET_LUFS)
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    distill(args)


if __name__ == "__main__":
    main()
