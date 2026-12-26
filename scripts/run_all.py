#!/usr/bin/env python3
"""Turnkey launcher for the Lite Matcha-TTS kit."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_CONFIGS = {
    "base": "configs/custom_distill.yaml",
    "large": "configs/custom_distill_large.yaml",
}
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lite_matcha.utils.device import describe_device, get_device  # noqa: E402


def load_env_local(path: Path | None = None) -> None:
    env_path = path or (REPO_ROOT / ".env.local")
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def python_exe() -> str:
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def run_cmd(args: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(args), flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(args, cwd=str(cwd or REPO_ROOT), env=env)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def print_hardware() -> None:
    device = get_device("auto")
    print(f"Detected hardware: {describe_device(device)}")
    if os.environ.get("SEEDVC_DIR"):
        print(f"Seed-VC dir: {os.environ['SEEDVC_DIR']}")
    if os.environ.get("SEEDVC_PYTHON"):
        print(f"Seed-VC python: {os.environ['SEEDVC_PYTHON']}")


def write_synthetic_ljspeech(out_dir: Path, texts: list[str], sr: int = 24000) -> None:
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(0)
    for i, text in enumerate(texts, start=1):
        utt = f"utt_{i:04d}"
        seconds = 0.8
        t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False)
        freq = 180 + (i * 17)
        wav = 0.12 * np.sin(2 * np.pi * freq * t) + 0.01 * rng.standard_normal(t.shape[0])
        sf.write(str(wav_dir / f"{utt}.wav"), wav.astype(np.float32), sr)
        rows.append((utt, text, text))
    with (out_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="|")
        writer.writerows(rows)


def first_corpus_lines(corpus: Path, n: int) -> list[str]:
    lines = []
    for raw in corpus.read_text(encoding="utf-8").splitlines():
        text = raw.strip()
        if text and not text.startswith("#"):
            lines.append(text)
        if len(lines) >= n:
            break
    return lines


def cmd_quickstart(args: argparse.Namespace) -> None:
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    distilled = work / "distilled"
    processed = work / "processed"
    train_dir = work / "train"
    bundle = work / "dist_mobile"
    sample_wav = work / "quickstart.wav"

    if args.offline_smoke:
        print("Running offline smoke quickstart with synthetic WAVs")
        texts = first_corpus_lines(REPO_ROOT / "data" / "corpus_starter.txt", 6)
        write_synthetic_ljspeech(distilled, texts)
    else:
        subset = work / "quickstart_corpus.txt"
        lines = first_corpus_lines(Path(args.corpus), 5)
        subset.write_text("\n".join(lines) + "\n", encoding="utf-8")
        distill_cmd = [
            python_exe(),
            str(REPO_ROOT / "scripts" / "distill_dataset.py"),
            "--corpus",
            str(subset),
            "--output-dir",
            str(distilled),
            "--skip-vc",
            "--tts-backend",
            "edge",
        ]
        try:
            run_cmd(distill_cmd)
        except SystemExit:
            print("edge-tts quickstart failed. Re-run with --offline-smoke if you are offline.")
            raise

    run_cmd(
        [
            python_exe(),
            str(REPO_ROOT / "scripts" / "prepare_ljspeech.py"),
            "--ljspeech-dir",
            str(distilled),
            "--output-dir",
            str(processed),
            "--val-size",
            "1",
        ]
    )
    run_cmd(
        [
            python_exe(),
            str(REPO_ROOT / "train.py"),
            "--config",
            str(REPO_ROOT / "configs" / "smoke.yaml"),
            "--output-dir",
            str(train_dir),
            "--max-steps",
            "2",
            "--device",
            "auto",
            "--override",
            f"data.processed_dir={processed}",
            "--override",
            "data.num_workers=0",
            "--override",
            "train.batch_size=2",
        ]
    )
    ckpt = train_dir / "checkpoints" / "last.pt"
    run_cmd(
        [
            python_exe(),
            str(REPO_ROOT / "scripts" / "export_mobile_bundle.py"),
            "--ckpt",
            str(ckpt),
            "--out-dir",
            str(bundle),
        ]
    )
    run_cmd(
        [
            python_exe(),
            str(REPO_ROOT / "infer.py"),
            "--checkpoint",
            str(ckpt),
            "--text",
            "Hello, world.",
            "--out",
            str(sample_wav),
            "--n-timesteps",
            "2",
            "--vocoder",
            "griffinlim",
            "--device",
            "auto",
            "--dsp",
        ]
    )
    if not sample_wav.exists() or sample_wav.stat().st_size < 100:
        raise SystemExit(f"Quickstart WAV missing or empty: {sample_wav}")
    print(f"Quickstart OK: {sample_wav}")


def ensure_bundled_ref_audio() -> Path | None:
    """Materialize bundled assets/ref_vocal.wav from assets/ref_vocal.wav.b64 if present."""
    wav_path = REPO_ROOT / "assets" / "ref_vocal.wav"
    b64_path = REPO_ROOT / "assets" / "ref_vocal.wav.b64"
    if wav_path.exists() and wav_path.stat().st_size > 1000:
        return wav_path
    if b64_path.exists():
        import base64

        tmp = wav_path.with_suffix(".wav.tmp")
        tmp.write_bytes(base64.b64decode(b64_path.read_text(encoding="ascii")))
        os.replace(tmp, wav_path)
        return wav_path
    return None


def cmd_full(args: argparse.Namespace) -> None:
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    distilled = work / "distilled"
    processed = work / "processed"
    train_dir = work / "train"
    bundle = work / "dist_mobile"
    samples = work / "samples"
    samples.mkdir(parents=True, exist_ok=True)

    distill_cmd = [
        python_exe(),
        str(REPO_ROOT / "scripts" / "distill_dataset.py"),
        "--corpus",
        str(args.corpus),
        "--output-dir",
        str(distilled),
    ]
    if not args.skip_vc and not args.ref_audio:
        bundled = ensure_bundled_ref_audio()
        if bundled is not None:
            args.ref_audio = str(bundled)
            print(f"Using bundled reference audio: {bundled}", flush=True)
        else:
            raise SystemExit(
                "full 需要 --ref-audio <参考人声.wav> 来克隆目标音色；"
                "如果只想用基础 AvaNeural 音色，请显式加上 --skip-vc。"
            )
    elif not args.skip_vc and args.ref_audio and not Path(args.ref_audio).exists():
        # If user passed assets/ref_vocal.wav before setup decoded it, materialize it automatically.
        if Path(args.ref_audio).name == "ref_vocal.wav":
            ensure_bundled_ref_audio()
    if args.skip_vc:
        distill_cmd.append("--skip-vc")
    else:
        distill_cmd.extend(
            [
                "--ref-audio",
                str(args.ref_audio),
                "--seed-vc-dir",
                os.environ.get("SEEDVC_DIR", "third_party/seed-vc"),
                "--seed-vc-python",
                os.environ.get("SEEDVC_PYTHON", python_exe()),
                "--semi-tone-shift",
                str(args.semi_tone_shift),
            ]
        )
    run_cmd(distill_cmd)

    distilled_count = 0
    meta_path = distilled / "metadata.csv"
    if meta_path.exists():
        distilled_count = sum(1 for line in meta_path.read_text(encoding="utf-8").splitlines() if line.strip())
    processed_ready = False
    stats_path = processed / "stats.json"
    if stats_path.exists() and (processed / "train.txt").exists():
        try:
            import json

            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            processed_ready = int(stats.get("n_utts", -1)) == distilled_count and distilled_count > 0
        except Exception:
            processed_ready = False
    if processed_ready:
        print(f"prepare already complete for {distilled_count} utterances, skipping")
    else:
        run_cmd(
            [
                python_exe(),
                str(REPO_ROOT / "scripts" / "prepare_ljspeech.py"),
                "--ljspeech-dir",
                str(distilled),
                "--output-dir",
                str(processed),
                "--val-size",
                "40",
            ]
        )
    if args.config:
        config_path = Path(args.config)
    else:
        config_path = REPO_ROOT / MODEL_CONFIGS[args.model_size]
    print(f"training config: {config_path}", flush=True)
    train_cmd = [
        python_exe(),
        str(REPO_ROOT / "train.py"),
        "--config",
        str(config_path),
        "--output-dir",
        str(train_dir),
        "--device",
        "auto",
        "--override",
        f"data.processed_dir={processed}",
    ]
    last_ckpt = train_dir / "checkpoints" / "last.pt"
    if last_ckpt.exists():
        train_cmd.extend(["--resume", str(last_ckpt)])
        print(f"resuming training from {last_ckpt}")
    if args.max_steps is not None:
        train_cmd.extend(["--max-steps", str(args.max_steps)])
    run_cmd(train_cmd)
    ckpt = train_dir / "checkpoints" / "last.pt"
    run_cmd(
        [
            python_exe(),
            str(REPO_ROOT / "scripts" / "export_mobile_bundle.py"),
            "--ckpt",
            str(ckpt),
            "--out-dir",
            str(bundle),
        ]
    )
    demos = [
        "Hello, world.",
        "Please read this sentence clearly.",
        "Where is the nearest train station?",
    ]
    for i, text in enumerate(demos, start=1):
        run_cmd(
            [
                python_exe(),
                str(REPO_ROOT / "infer.py"),
                "--checkpoint",
                str(ckpt),
                "--text",
                text,
                "--out",
                str(samples / f"demo_{i}.wav"),
                "--device",
                "auto",
                "--dsp" if args.dsp else "--no-dsp",
                "--dsp-mode",
                args.dsp_mode,
            ]
        )
    print(f"Full pipeline finished. Bundle: {bundle}")


def cmd_speak(args: argparse.Namespace) -> None:
    out = Path(args.out)
    cmd = [
        python_exe(),
        str(REPO_ROOT / "infer.py"),
        "--checkpoint",
        str(args.ckpt),
        "--text",
        args.text,
        "--out",
        str(out),
        "--device",
        "auto",
    ]
    cmd.append("--dsp" if args.dsp else "--no-dsp")
    cmd.extend(["--dsp-mode", args.dsp_mode])
    cmd.extend(["--speed-preset", args.speed_preset])
    if args.length_scale is not None:
        cmd.extend(["--length-scale", str(args.length_scale)])
    if args.no_chunk:
        cmd.append("--no-chunk")
    cmd.extend(["--max-chunk-words", str(args.max_chunk_words)])
    run_cmd(cmd)


def cmd_export(args: argparse.Namespace) -> None:
    cmd = [
        python_exe(),
        str(REPO_ROOT / "scripts" / "export_mobile_bundle.py"),
        "--ckpt",
        str(args.ckpt),
        "--out-dir",
        str(args.out_dir),
    ]
    if not getattr(args, "vocos", True):
        cmd.append("--no-vocos")
    if getattr(args, "vocos_int8", False):
        cmd.append("--vocos-int8")
    run_cmd(cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lite Matcha-TTS turnkey launcher")
    sub = parser.add_subparsers(dest="command", required=True)

    q = sub.add_parser("quickstart", help="Fast end-to-end self check")
    q.add_argument("--offline-smoke", action="store_true")
    q.add_argument("--corpus", default="data/corpus_starter.txt")
    q.add_argument("--work-dir", default="runs/quickstart")
    q.set_defaults(func=cmd_quickstart)

    f = sub.add_parser("full", help="Distill, train, export, and synthesize demos")
    f.add_argument("--corpus", default="data/corpus_starter.txt")
    f.add_argument("--ref-audio", default=None)
    f.add_argument("--skip-vc", action="store_true")
    f.add_argument("--work-dir", default="runs/my_voice")
    f.add_argument("--max-steps", type=int, default=None)
    f.add_argument(
        "--model-size",
        choices=sorted(MODEL_CONFIGS),
        default="base",
        help="base: configs/custom_distill.yaml (~12M); large: configs/custom_distill_large.yaml (~32M)",
    )
    f.add_argument("--config", default=None, help="Training config path; overrides --model-size")
    f.add_argument(
        "--semi-tone-shift",
        type=int,
        default=2,
        help="Seed-VC pitch shift in semitones for distillation (default: 2)",
    )
    f.add_argument(
        "--dsp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply DSP to the demo samples (default: on; disable with --no-dsp)",
    )
    f.add_argument(
        "--dsp-mode",
        choices=["loudnorm", "full"],
        default="loudnorm",
        help="Demo sample DSP: loudnorm (default, loudness only) or full (EQ chain)",
    )
    f.set_defaults(func=cmd_full)

    s = sub.add_parser("speak", help="Synthesize one utterance")
    s.add_argument("text")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--out", default="outputs/speak.wav")
    s.add_argument(
        "--dsp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply DSP post-processing (default: on; disable with --no-dsp)",
    )
    s.add_argument(
        "--dsp-mode",
        choices=["loudnorm", "full"],
        default="loudnorm",
        help="loudnorm (default, loudness only) or full (complete EQ chain)",
    )
    s.add_argument("--speed-preset", choices=["slow", "word", "normal", "fast"], default="normal")
    s.add_argument("--length-scale", type=float, default=None, help="Overrides --speed-preset when set")
    s.add_argument("--no-chunk", action="store_true", help="Synthesize the whole text at once")
    s.add_argument("--max-chunk-words", type=int, default=26)
    s.set_defaults(func=cmd_speak)

    e = sub.add_parser("export", help="Export a mobile ONNX bundle")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out-dir", default="dist_mobile")
    e.add_argument(
        "--vocos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also export vocos_24khz.onnx into the bundle (default: on)",
    )
    e.add_argument("--vocos-int8", action="store_true", help="Also write vocos_24khz_int8.onnx")
    e.set_defaults(func=cmd_export)
    return parser


def main() -> None:
    load_env_local()
    print_hardware()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
