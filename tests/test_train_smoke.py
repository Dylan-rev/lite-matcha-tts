import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def _write_tiny_ljspeech(root: Path, n: int = 6, sr: int = 22050) -> None:
    wav_dir = root / "wavs"
    wav_dir.mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(0)
    texts = [
        "Hello world.",
        "This is a test.",
        "Please read this sentence.",
        "Lite matcha speech.",
        "A short English line.",
        "Numbers like 3 stay speakable.",
    ]
    for i in range(n):
        utt = f"LJ{i:03d}"
        t = np.linspace(0, 0.6, int(sr * 0.6), endpoint=False)
        wav = 0.1 * np.sin(2 * np.pi * (180 + 20 * i) * t) + 0.01 * rng.standard_normal(t.shape[0])
        sf.write(wav_dir / f"{utt}.wav", wav.astype(np.float32), sr)
        rows.append((utt, texts[i], texts[i]))
    with (root / "metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="|")
        writer.writerows(rows)


def test_prepare_and_two_step_training(tmp_path: Path):
    repo = Path(__file__).resolve().parents[1]
    raw = tmp_path / "LJSpeech-1.1"
    processed = tmp_path / "processed"
    out = tmp_path / "run"
    _write_tiny_ljspeech(raw)

    prep = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts" / "prepare_ljspeech.py"),
            "--dataset-dir",
            str(raw),
            "--output-dir",
            str(processed),
            "--val-size",
            "2",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(repo / "src")},
    )
    assert prep.returncode == 0, prep.stdout + prep.stderr
    assert (processed / "stats.json").exists()
    assert (processed / "train.txt").exists()
    mel = np.load(next((processed / "mels").glob("*.npy")))
    assert mel.shape[0] == 100

    train = subprocess.run(
        [
            sys.executable,
            str(repo / "train.py"),
            "--config",
            str(repo / "configs" / "smoke.yaml"),
            "--output-dir",
            str(out),
            "--max-steps",
            "2",
            "--device",
            "cpu",
            "--override",
            f"data.processed_dir={processed}",
            "--override",
            "data.num_workers=0",
            "--override",
            "train.batch_size=2",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(repo / "src")},
    )
    assert train.returncode == 0, train.stdout + "\n" + train.stderr
    assert (out / "checkpoints" / "last.pt").exists()
    ckpt = torch.load(out / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 2
    assert 8_000_000 <= int(ckpt["n_params"]) <= 15_000_000
