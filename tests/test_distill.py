import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def test_distill_skip_vc_builds_ljspeech_dir_and_preprocesses(tmp_path: Path):
    repo = Path(__file__).resolve().parents[1]
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "# comment\n\nhello\nPlease read this sentence.\nthank you\n",
        encoding="utf-8",
    )
    out = tmp_path / "distilled"
    env = {**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(repo / "src")}

    distill = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts" / "distill_dataset.py"),
            "--corpus",
            str(corpus),
            "--output-dir",
            str(out),
            "--tts-backend",
            "mock",
            "--skip-vc",
            "--dsp",
            "--concurrency",
            "2",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
    )
    assert distill.returncode == 0, distill.stdout + "\n" + distill.stderr

    meta = out / "metadata.csv"
    assert meta.exists()
    rows = list(csv.reader(meta.open(encoding="utf-8"), delimiter="|"))
    assert len(rows) == 3
    assert rows[0][0] == "utt_0001"
    assert rows[0][1] == rows[0][2] == "hello"

    wavs = sorted((out / "wavs").glob("*.wav"))
    assert len(wavs) == 3
    for wav in wavs:
        audio, sr = sf.read(str(wav), dtype="float32")
        assert sr == 24000
        assert audio.ndim == 1
        assert audio.size > 0
        assert np.isfinite(audio).all()
        assert float(np.max(np.abs(audio))) <= 0.99

    # Resume should keep the finished files and succeed again.
    distill2 = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts" / "distill_dataset.py"),
            "--corpus",
            str(corpus),
            "--output-dir",
            str(out),
            "--tts-backend",
            "mock",
            "--skip-vc",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
    )
    assert distill2.returncode == 0, distill2.stdout + distill2.stderr
    assert "resumed=3" in distill2.stdout

    processed = tmp_path / "processed"
    prep = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts" / "prepare_ljspeech.py"),
            "--ljspeech-dir",
            str(out),
            "--output-dir",
            str(processed),
            "--val-size",
            "1",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
    )
    assert prep.returncode == 0, prep.stdout + "\n" + prep.stderr
    assert (processed / "stats.json").exists()
    assert (processed / "train.txt").exists()
    mel = np.load(next((processed / "mels").glob("*.npy")))
    assert mel.shape[0] == 100
