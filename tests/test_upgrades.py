"""Tests for corpus_ultra, the large model config, sentence chunking and speed presets."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lite_matcha.text.chunking import (  # noqa: E402
    PAUSE_CLAUSE,
    PAUSE_PARAGRAPH,
    PAUSE_SENTENCE,
    SPEED_PRESETS,
    concat_audio_chunks,
    resolve_length_scale,
    split_text_chunks,
)
from lite_matcha.utils.config import load_config  # noqa: E402


def test_abbreviations_decimals_and_initials_are_not_split():
    text = "Dr. Smith paid $3.14 in the U.S."
    assert split_text_chunks(text) == [(text, 0.0)]
    text = "Mr. and Mrs. Brown met Prof. Li at 9 a.m., e.g. near St. Louis."
    assert split_text_chunks(text) == [(text, 0.0)]
    text = "J. K. Rowling wrote it."
    assert split_text_chunks(text) == [(text, 0.0)]


def test_short_inputs_are_unchanged():
    assert split_text_chunks("apple") == [("apple", 0.0)]
    assert split_text_chunks("  Where is the station?  ") == [("Where is the station?", 0.0)]


def test_multi_sentence_paragraphs_and_pauses():
    chunks = split_text_chunks("Hello there. How are you? I am fine!")
    assert [c for c, _ in chunks] == ["Hello there.", "How are you?", "I am fine!"]
    assert [p for _, p in chunks] == [PAUSE_SENTENCE, PAUSE_SENTENCE, 0.0]

    chunks = split_text_chunks("First one. Second one.\n\nThird one. Fourth one.")
    assert [c for c, _ in chunks] == ["First one.", "Second one.", "Third one.", "Fourth one."]
    assert [p for _, p in chunks] == [PAUSE_SENTENCE, PAUSE_PARAGRAPH, PAUSE_SENTENCE, 0.0]

    chunks = split_text_chunks("Wait; then go. Done.")
    assert [c for c, _ in chunks] == ["Wait;", "then go.", "Done."]


def test_long_sentence_splits_at_clauses():
    text = (
        "The quick brown fox jumps over the lazy dog while the sun sets behind the distant hills, "
        "and the children run home before dinner because their mother called them, but the dog stays "
        "outside and watches the birds that fly across the orange sky."
    )
    assert len(text.split()) > 30
    chunks = split_text_chunks(text)
    assert len(chunks) >= 2
    assert all(len(c.split()) <= 26 for c, _ in chunks)
    assert [p for _, p in chunks][:-1] == [PAUSE_CLAUSE] * (len(chunks) - 1)
    assert chunks[-1][1] == 0.0
    assert " ".join(c for c, _ in chunks) == text


def test_concat_audio_chunks_silence_and_passthrough():
    sr = 24000
    a = np.ones(sr // 2, dtype=np.float32) * 0.5
    b = np.ones(sr // 4, dtype=np.float32) * -0.25
    c = np.ones(1000, dtype=np.float32) * 0.1

    single = concat_audio_chunks([(a, 0.0)], sample_rate=sr)
    assert single.dtype == np.float32 and single.shape == a.shape
    np.testing.assert_array_equal(single, a)

    out = concat_audio_chunks([(a, PAUSE_SENTENCE), (b, PAUSE_PARAGRAPH), (c, 0.0)], sample_rate=sr)
    gap1 = int(round(PAUSE_SENTENCE * sr))
    gap2 = int(round(PAUSE_PARAGRAPH * sr))
    assert out.ndim == 1 and out.dtype == np.float32
    assert out.shape[0] == a.size + gap1 + b.size + gap2 + c.size
    assert np.all(out[a.size : a.size + gap1] == 0.0)
    start_c = a.size + gap1 + b.size + gap2
    assert np.all(out[a.size + gap1 + b.size : start_c] == 0.0)
    assert np.isfinite(out).all()
    # Outer edges are untouched; boundaries fade to zero.
    assert out[0] == pytest.approx(0.5)
    assert out[-1] == pytest.approx(0.1)
    assert abs(out[a.size - 1]) < 1e-6
    assert abs(out[a.size + gap1]) < 1e-6


def test_speed_preset_resolution():
    assert SPEED_PRESETS == {"slow": 1.25, "word": 1.18, "normal": 1.0, "fast": 0.90}
    assert resolve_length_scale(None, None) == 1.0
    assert resolve_length_scale("normal", None) == 1.0
    assert resolve_length_scale("word", None) == 1.18
    assert resolve_length_scale("slow", None) == 1.25
    assert resolve_length_scale("fast", None) == 0.90
    assert resolve_length_scale("word", 0.8) == 0.8
    with pytest.raises(ValueError):
        resolve_length_scale("turbo", None)


def test_large_config_param_count_forward_and_export(tmp_path: Path):
    import torch

    from lite_matcha.models.matcha import build_model, count_parameters
    from lite_matcha.symbols import VOCAB_SIZE
    from lite_matcha.utils.training import save_checkpoint

    cfg = load_config(REPO / "configs" / "custom_distill_large.yaml")
    cfg["model"]["n_vocab"] = VOCAB_SIZE
    model = build_model(cfg)
    n_params = count_parameters(model)
    assert 25_000_000 <= n_params <= 35_000_000

    x = torch.randint(2, VOCAB_SIZE, (2, 32))
    x_lengths = torch.tensor([32, 28])
    y = torch.randn(2, 100, 96)
    y_lengths = torch.tensor([96, 80])
    out = model(x, x_lengths, y, y_lengths)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    ckpt = tmp_path / "large.pt"
    state = model.state_dict()
    save_checkpoint(ckpt, {"step": 0, "model": state, "ema": state, "config": cfg, "stats": {}})
    out_dir = tmp_path / "onnx"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "export_onnx.py"),
            "--checkpoint",
            str(ckpt),
            "--out-dir",
            str(out_dir),
            "--no-vocos",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    names = {p.name for p in out_dir.glob("*.onnx")}
    assert {"encoder.onnx", "decoder_step.onnx"} <= names
    assert any(n.startswith("encoder") and "int8" in n for n in names)
    assert any(n.startswith("decoder_step") and "int8" in n for n in names)
    report = json.loads((out_dir / "export_report.json").read_text()) if (out_dir / "export_report.json").exists() else {}
    if report:
        assert report["n_params"] == n_params


def test_corpus_ultra():
    path = REPO / "data" / "corpus_ultra.txt"
    assert path.exists()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 20_000
    assert all(line.strip() for line in lines)
    lowered = [line.lower() for line in lines]
    assert len(set(lowered)) == len(lines)
    pro = (REPO / "data" / "corpus_pro.txt").read_text(encoding="utf-8").splitlines()
    assert set(pro) <= set(lines)
    assert sum(line.endswith("?") for line in lines) >= 3500
    assert sum(line.endswith("!") for line in lines) >= 1200


def test_model_size_flag_mapping():
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_all.py"), "full", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "--model-size" in proc.stdout and "large" in proc.stdout
    source = (REPO / "scripts" / "run_all.py").read_text(encoding="utf-8")
    assert '"large": "configs/custom_distill_large.yaml"' in source
