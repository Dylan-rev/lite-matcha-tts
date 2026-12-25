import subprocess
import sys
from pathlib import Path

import torch

from lite_matcha.models.matcha import build_model, count_parameters
from lite_matcha.symbols import VOCAB_SIZE
from lite_matcha.utils.training import save_checkpoint


def test_infer_writes_wav(tmp_path: Path):
    repo = Path(__file__).resolve().parents[1]
    model = build_model({"model": {"n_vocab": VOCAB_SIZE, "n_feats": 100}})
    ckpt = tmp_path / "dummy.pt"
    save_checkpoint(
        ckpt,
        {
            "step": 0,
            "model": model.state_dict(),
            "ema": model.state_dict(),
            "config": {"model": {"n_vocab": VOCAB_SIZE, "n_feats": 100}},
            "stats": {"mel_mean": -4.0, "mel_std": 2.0},
            "n_params": count_parameters(model),
        },
    )
    out = tmp_path / "hello.wav"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo / "infer.py"),
            "--checkpoint",
            str(ckpt),
            "--text",
            "Hello.",
            "--out",
            str(out),
            "--n-timesteps",
            "2",
            "--vocoder",
            "griffinlim",
            "--device",
            "cpu",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(repo / "src")},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out.exists() and out.stat().st_size > 100
