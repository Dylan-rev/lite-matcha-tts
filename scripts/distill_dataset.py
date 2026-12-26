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
import threading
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
    throttle: "EdgeThrottle | None" = None,
    label: str = "",
) -> None:
    last_error: Exception | None = None
    tmp_mp3 = dest_wav.with_suffix(".mp3")
    retries = max(1, int(retries))
    for attempt in range(1, retries + 1):
        try:
            if throttle is not None:
                throttle.wait()
            asyncio.run(_edge_tts_save(text, voice, rate, tmp_mp3))
            convert_to_wav_24k(tmp_mp3, dest_wav)
            validate_wav(dest_wav)
            tmp_mp3.unlink(missing_ok=True)
            return
        except Exception as exc:  # noqa: BLE001 - retry any synthesis failure
            last_error = exc
            tmp_mp3.unlink(missing_ok=True)
            dest_wav.unlink(missing_ok=True)
            if attempt < retries:
                delay = min(2 ** attempt, 20)
                print(
                    f"[tts] {label or dest_wav.stem} attempt {attempt}/{retries} failed: "
                    f"{type(exc).__name__}: {exc}; retrying in {delay}s",
                    flush=True,
                )
                time.sleep(delay)
            else:
                print(
                    f"[tts] {label or dest_wav.stem} attempt {attempt}/{retries} failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
    raise RuntimeError(f"edge-tts failed after {retries} attempts: {last_error}")


class EdgeThrottle:
    """Space out live edge-tts calls across worker threads to avoid rate limits."""

    def __init__(self, delay: float) -> None:
        self.delay = max(0.0, float(delay))
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self.delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = self._next_allowed - now
            if sleep_for > 0:
                time.sleep(sleep_for)
                now = time.monotonic()
            self._next_allowed = now + self.delay


class FailureTracker:
    """Track per-utterance failures; flag a systemic outage after N consecutive failures."""

    def __init__(self, max_consecutive: int = 10) -> None:
        self.max_consecutive = max_consecutive
        self.consecutive = 0
        self.failed: dict[str, str] = {}
        self.systemic = False
        self._lock = threading.Lock()

    def success(self) -> None:
        with self._lock:
            self.consecutive = 0

    def failure(self, utt_id: str, stage: str, exc: BaseException) -> None:
        with self._lock:
            self.failed[utt_id] = f"{stage}: {exc}"
            self.consecutive += 1
            count = self.consecutive
            if count >= self.max_consecutive:
                self.systemic = True
        print(
            f"[warn] 跳过 {utt_id}：{stage} 重试后仍失败（连续失败 {count} 条）：{exc}",
            flush=True,
        )
        if count >= self.max_consecutive:
            print(
                f"[error] 已连续 {count} 条合成失败，疑似 edge-tts 被限流或网络不可用，停止蒸馏。"
                "已生成的音频会保留，稍后重新运行会自动断点续跑。",
                flush=True,
            )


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
    fp16: bool = False,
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
            "--fp16",
            "True" if fp16 else "False",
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
    """Write metadata.csv atomically (temp file in the same directory + os.replace).

    Interrupting the run mid-write can therefore never leave a truncated metadata.csv.
    """
    meta = output_dir / "metadata.csv"
    tmp = output_dir / "metadata.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="|", lineterminator="\n")
        for utt_id, text in rows:
            writer.writerow([utt_id, text, text])
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, meta)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class ProgressETA:
    """Track elapsed time and estimate remaining time for long distillation runs."""

    def __init__(self, total: int) -> None:
        self.total = max(0, int(total))
        self.done = 0
        self.start = time.monotonic()

    def tick(self) -> str:
        self.done += 1
        elapsed = time.monotonic() - self.start
        if self.done > 0 and elapsed > 0:
            eta = elapsed / self.done * max(self.total - self.done, 0)
        else:
            eta = 0.0
        return (
            f"({self.done}/{self.total}) elapsed={format_duration(elapsed)} "
            f"eta={format_duration(eta)}"
        )


def resolve_seedvc_fp16(mode: str, seed_vc_python: str) -> bool:
    """Decide whether Seed-VC runs with --fp16.

    auto: True only when the Seed-VC interpreter reports a CUDA device (fp16 is
    about 2x faster there); False on CPU / Apple MPS where fp16 is unsupported or slower.
    """
    mode = str(mode).strip().lower()
    if mode in {"true", "1", "yes"}:
        return True
    if mode in {"false", "0", "no"}:
        return False
    if mode != "auto":
        raise SystemExit(f"--seedvc-fp16 must be auto, true or false, got {mode!r}")
    try:
        proc = subprocess.run(
            [seed_vc_python, "-c", "import torch; print(int(torch.cuda.is_available()))"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return proc.returncode == 0 and bool(lines) and lines[-1] == "1"
    except Exception:  # noqa: BLE001 - fall back to the safe fp32 path
        return False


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

    # Start from the utterances that already have a valid WAV so an interrupted run
    # never leaves metadata.csv pointing at missing audio.
    pending_ids = {utt_id for utt_id, _ in pending}
    write_metadata(output_dir, [(u, t) for u, t in rows if u not in pending_ids])

    print(
        f"corpus={len(rows)} pending={len(pending)} resumed={skipped} skip_vc={args.skip_vc} dsp={args.dsp}",
        flush=True,
    )

    tracker = FailureTracker(max_consecutive=10)
    throttle = EdgeThrottle(0.0 if args.tts_backend == "mock" else float(args.tts_delay))
    total_pending = len(pending)
    tts_progress = ProgressETA(total_pending)

    use_fp16 = False
    if not args.skip_vc and pending:
        if not args.ref_audio:
            raise SystemExit("--ref-audio is required unless --skip-vc is set")
        use_fp16 = resolve_seedvc_fp16(args.seedvc_fp16, args.seed_vc_python)
        print(
            f"[vc] seed-vc fp16={'True' if use_fp16 else 'False'} (mode={args.seedvc_fp16}) "
            f"f0_condition={args.f0_condition} auto_f0_adjust={args.auto_f0_adjust} "
            f"semi_tone_shift={args.semi_tone_shift} diffusion_steps={args.diffusion_steps}",
            flush=True,
        )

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
                if tracker.systemic:
                    return
                if args.tts_backend == "mock":
                    write_tone_wav(dest, text)
                    validate_wav(dest)
                    print(f"[tts:mock] {utt_id}", flush=True)
                    return
                try:
                    await asyncio.to_thread(
                        synthesize_edge_tts,
                        text,
                        dest,
                        voice=args.voice,
                        rate=args.rate,
                        retries=args.retries,
                        throttle=throttle,
                        label=utt_id,
                    )
                except Exception as exc:  # noqa: BLE001 - skip this utterance, keep going
                    tracker.failure(utt_id, "edge-tts", exc)
                    return
                tracker.success()
                print(f"[tts] {utt_id} {tts_progress.tick()}", flush=True)

        async def _guarded(utt_id: str, text: str) -> None:
            if tracker.systemic:
                return
            await _one(utt_id, text)

        await asyncio.gather(*[_guarded(utt_id, text) for utt_id, text in pending])

    if pending:
        asyncio.run(_stage1())

    post_consecutive = 0
    post_progress = ProgressETA(total_pending)
    kept_ids: set[str] = {utt_id for utt_id, _ in rows if utt_id not in {u for u, _ in pending}}
    for index, (utt_id, _text) in enumerate(pending, start=1):
        if tracker.systemic:
            break
        if utt_id in tracker.failed:
            continue
        final_wav = wav_dir / f"{utt_id}.wav"
        try:
            base_wav = base_dir / f"{utt_id}.wav"
            validate_wav(base_wav)
            converted = vc_dir / f"{utt_id}.wav"
            if args.skip_vc:
                convert_to_wav_24k(base_wav, converted)
            else:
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
                    fp16=use_fp16,
                )
                print(f"[vc] {utt_id} {post_progress.tick()}", flush=True)

            if args.dsp:
                # Training targets keep the full 07_seedvc_loudnorm_16lufs EQ profile.
                process_wav(
                    converted,
                    final_wav,
                    air_gain_db=args.air_gain_db,
                    target_lufs=args.target_lufs,
                    mode="full",
                )
                print(f"[dsp] {utt_id}", flush=True)
            else:
                convert_to_wav_24k(converted, final_wav)
            validate_wav(final_wav)
        except Exception as exc:  # noqa: BLE001 - skip this utterance, keep going
            final_wav.unlink(missing_ok=True)
            tracker.failed[utt_id] = f"post: {exc}"
            post_consecutive += 1
            print(
                f"[warn] 跳过 {utt_id}：转换/后处理失败（连续失败 {post_consecutive} 条）：{exc}",
                flush=True,
            )
            if post_consecutive >= 10:
                tracker.systemic = True
                print(
                    f"[error] 已连续 {post_consecutive} 条后处理失败，停止蒸馏。已生成的音频会保留。",
                    flush=True,
                )
            continue
        post_consecutive = 0
        kept_ids.add(utt_id)
        if args.skip_vc:
            print(f"[done] {utt_id} {post_progress.tick()}", flush=True)
        else:
            print(f"[done] {utt_id} ({index}/{total_pending})", flush=True)
        # Periodically checkpoint metadata.csv (atomically) with the finished utterances.
        if len(kept_ids) % 50 == 0:
            write_metadata(output_dir, [(u, t) for u, t in rows if u in kept_ids])

    # Keep metadata.csv strictly aligned with the WAVs that actually exist and validate.
    kept_rows: list[tuple[str, str]] = []
    for utt_id, text in rows:
        final_wav = wav_dir / f"{utt_id}.wav"
        try:
            validate_wav(final_wav)
        except Exception:
            final_wav.unlink(missing_ok=True)
            continue
        kept_rows.append((utt_id, text))
    write_metadata(output_dir, kept_rows)

    skipped_failed = len(rows) - len(kept_rows)
    if tracker.systemic:
        raise SystemExit(
            f"蒸馏中止：连续多条失败。已保留 {len(kept_rows)}/{len(rows)} 条有效音频在 {output_dir}，"
            "稍后重新运行即可断点续跑。"
        )
    if not kept_rows:
        raise SystemExit(f"蒸馏失败：没有任何一条音频成功生成（{output_dir}）。请检查网络或 edge-tts 是否可用。")
    if skipped_failed:
        print(
            f"[warn] 共跳过 {skipped_failed} 条失败的语句；metadata.csv 只保留 {len(kept_rows)} 条有效音频。"
            "重新运行会再次尝试这些失败的语句。",
            flush=True,
        )
    print(f"wrote LJSpeech-compatible dataset to {output_dir} ({len(kept_rows)} utterances)", flush=True)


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
    p.add_argument("--retries", type=int, default=6)
    p.add_argument(
        "--tts-delay",
        type=float,
        default=0.15,
        help="Seconds to space out live edge-tts calls (ignored for the mock backend)",
    )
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
    p.add_argument(
        "--seedvc-fp16",
        choices=["auto", "true", "false"],
        default="auto",
        help="Seed-VC --fp16: auto (default) enables fp16 only on CUDA; true/false force it",
    )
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
