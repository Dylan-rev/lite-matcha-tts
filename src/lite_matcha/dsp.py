"""Lightweight ffmpeg DSP polish for mobile / headphone playback.

Verified chain (07_seedvc_loudnorm_16lufs preset):
  highpass 80 Hz
  +1.5 dB @ 280 Hz (subtle low-mid warmth)
  -1.5 dB @ 3 kHz (soften the 2–4 kHz ear-fatigue band)
  treble air shelf (default +3.0 dB @ 6.5 kHz)
  gentle compression (acompressor threshold=-20dB ratio=2.5)
  2-pass EBU R128 loudnorm to -16 LUFS / -1.0 dBTP

Output is always 24 kHz mono PCM16 WAV.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SAMPLE_RATE = 24000
DEFAULT_AIR_GAIN_DB = 3.0
DEFAULT_TARGET_LUFS = -16.0
DEFAULT_TRUE_PEAK = -1.0
DEFAULT_LRA = 7.0
DSP_MODES = ("full", "loudnorm")
DEFAULT_MODE = "full"

_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


class FFmpegNotFoundError(RuntimeError):
    """Raised when the ffmpeg binary is not available on PATH."""


def require_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FFmpegNotFoundError(
            "ffmpeg was not found on PATH. Install ffmpeg and retry. "
            "On Debian/Ubuntu: sudo apt-get install ffmpeg. "
            "On macOS: brew install ffmpeg. "
            "On Windows: winget install ffmpeg, then reopen the terminal."
        )
    return exe


def normalize_mode(mode: str | None) -> str:
    """Validate a DSP mode name: "full" (EQ + compression + loudnorm) or "loudnorm"."""
    value = DEFAULT_MODE if mode is None else str(mode).strip().lower()
    if value not in DSP_MODES:
        raise ValueError(f"unknown DSP mode {mode!r}; choose from {', '.join(DSP_MODES)}")
    return value


def build_filters(mode: str = DEFAULT_MODE, air_gain_db: float = DEFAULT_AIR_GAIN_DB) -> list[str]:
    """Filters applied before loudnorm for the given mode.

    "full" returns the 07_seedvc_loudnorm_16lufs EQ/compression chain.
    "loudnorm" returns an empty list: no EQ, no treble boost, no compression.
    """
    if normalize_mode(mode) == "loudnorm":
        return []
    return build_eq_filters(air_gain_db)


def build_eq_filters(air_gain_db: float = DEFAULT_AIR_GAIN_DB) -> list[str]:
    return [
        "highpass=f=80",
        "equalizer=f=280:t=q:w=1.0:g=1.5",
        "equalizer=f=3000:t=q:w=1.2:g=-1.5",
        f"treble=g={float(air_gain_db)}:f=6500:t=q:w=0.7",
        "acompressor=threshold=-20dB:ratio=2.5",
    ]


def _run_ffmpeg(args: list[str]) -> subprocess.CompletedProcess[str]:
    ffmpeg = require_ffmpeg()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg failed:\n"
            + " ".join(args)
            + "\n"
            + (proc.stderr or proc.stdout or "").strip()
        )
    return proc


def _parse_loudnorm_stats(stderr: str) -> dict[str, str]:
    match = _JSON_RE.search(stderr)
    if not match:
        raise RuntimeError(f"Could not parse loudnorm measurement JSON from ffmpeg output:\n{stderr}")
    payload = json.loads(match.group(0))
    required = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    missing = [key for key in required if key not in payload]
    if missing:
        raise RuntimeError(f"loudnorm JSON missing keys {missing}: {payload}")
    return payload


def _finite_float(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _loudnorm_filter(
    stats: dict[str, str],
    *,
    target_lufs: float,
    true_peak: float,
    lra: float,
) -> str:
    measured_i = _finite_float(stats.get("input_i", ""))
    measured_tp = _finite_float(stats.get("input_tp", ""))
    measured_lra = _finite_float(stats.get("input_lra", ""))
    measured_thresh = _finite_float(stats.get("input_thresh", ""))
    offset = _finite_float(stats.get("target_offset", ""))
    # Short words can make first-pass integrated loudness undefined (-inf).
    # Fall back to one-pass loudnorm so distillation still succeeds.
    if (
        measured_i is None
        or measured_tp is None
        or measured_lra is None
        or measured_thresh is None
        or offset is None
        or not (-99.0 <= measured_i <= 0.0)
    ):
        return f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}:print_format=summary"
    return (
        f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}:"
        f"measured_I={measured_i}:"
        f"measured_TP={measured_tp}:"
        f"measured_LRA={measured_lra}:"
        f"measured_thresh={measured_thresh}:"
        f"offset={offset}:"
        "linear=true:print_format=summary"
    )


def measure_integrated_lufs(input_path: str | Path) -> float:
    """Measure integrated loudness of an existing file without applying the polish EQ."""
    proc = _run_ffmpeg(
        [
            "-y",
            "-i",
            str(input_path),
            "-af",
            "loudnorm=I=-16:TP=-1.0:LRA=7:print_format=json",
            "-f",
            "null",
            "-",
        ]
    )
    stats = _parse_loudnorm_stats(proc.stderr)
    return float(stats["input_i"])


def measure_loudnorm(
    input_path: str | Path,
    *,
    air_gain_db: float = DEFAULT_AIR_GAIN_DB,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    true_peak: float = DEFAULT_TRUE_PEAK,
    lra: float = DEFAULT_LRA,
    mode: str = DEFAULT_MODE,
) -> dict[str, str]:
    filters = build_filters(mode, air_gain_db) + [
        f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}:print_format=json"
    ]
    proc = _run_ffmpeg(
        [
            "-y",
            "-i",
            str(input_path),
            "-af",
            ",".join(filters),
            "-f",
            "null",
            "-",
        ]
    )
    return _parse_loudnorm_stats(proc.stderr)


def process_wav(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    air_gain_db: float = DEFAULT_AIR_GAIN_DB,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    true_peak: float = DEFAULT_TRUE_PEAK,
    lra: float = DEFAULT_LRA,
    sample_rate: int = SAMPLE_RATE,
    mode: str = DEFAULT_MODE,
) -> Path:
    """Apply the DSP chain and write 24 kHz mono PCM16.

    mode="full" (default, used for distillation targets): the full
    07_seedvc_loudnorm_16lufs chain (EQ, treble shelf, compression, 2-pass loudnorm).
    mode="loudnorm": only the 2-pass loudnorm (-16 LUFS / -1 dBTP). Use this at
    inference time when the model was trained on targets that already carry the
    EQ, so the +3 dB treble shelf is not applied twice.
    """
    mode = normalize_mode(mode)
    require_ffmpeg()
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input audio not found: {src}")
    dst = Path(output_path) if output_path is not None else src
    dst.parent.mkdir(parents=True, exist_ok=True)

    stats = measure_loudnorm(
        src,
        air_gain_db=air_gain_db,
        target_lufs=target_lufs,
        true_peak=true_peak,
        lra=lra,
        mode=mode,
    )
    loudnorm = _loudnorm_filter(stats, target_lufs=target_lufs, true_peak=true_peak, lra=lra)
    filters = build_filters(mode, air_gain_db) + [loudnorm, f"aresample={sample_rate}"]

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        _run_ffmpeg(
            [
                "-y",
                "-i",
                str(src),
                "-af",
                ",".join(filters),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(tmp_path),
            ]
        )
        shutil.move(str(tmp_path), str(dst))
    finally:
        if tmp_path.exists() and tmp_path != dst:
            tmp_path.unlink(missing_ok=True)
    return dst


# Backwards-compatible aliases.
process_audio = process_wav
apply_dsp = process_wav


def convert_to_wav_24k(input_path: str | Path, output_path: str | Path) -> Path:
    """Resample / downmix any ffmpeg-readable audio to 24 kHz mono PCM16 WAV."""
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
    )
    return dst


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Apply Lite Matcha mobile DSP polish")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--air-gain-db", type=float, default=DEFAULT_AIR_GAIN_DB)
    parser.add_argument("--target-lufs", type=float, default=DEFAULT_TARGET_LUFS)
    parser.add_argument("--mode", choices=list(DSP_MODES), default=DEFAULT_MODE)
    args = parser.parse_args(argv)
    out = process_wav(
        args.input,
        args.output,
        air_gain_db=args.air_gain_db,
        target_lufs=args.target_lufs,
        mode=args.mode,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
