"""Tests for corpus_ultra, the large model config, sentence chunking and speed presets."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src")}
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
    assert SPEED_PRESETS == {"slow": 1.30, "word": 1.20, "normal": 1.07, "fast": 0.95}
    assert resolve_length_scale(None, None) == 1.07
    assert resolve_length_scale("normal", None) == 1.07
    assert resolve_length_scale("word", None) == 1.20
    assert resolve_length_scale("slow", None) == 1.30
    assert resolve_length_scale("fast", None) == 0.95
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
        env=ENV,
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


# ---------------------------------------------------------------------------
# v2 acoustic optimizations
# ---------------------------------------------------------------------------


def test_calibrated_speed_presets():
    assert SPEED_PRESETS["normal"] == 1.07
    assert SPEED_PRESETS["word"] == 1.20
    assert SPEED_PRESETS["slow"] == 1.30
    assert SPEED_PRESETS["fast"] == 0.95


def test_dsp_modes_filter_chain():
    from lite_matcha.dsp import (
        apply_dsp,
        build_eq_filters,
        build_filters,
        normalize_mode,
        process_audio,
        process_wav,
    )

    full = build_filters("full")
    assert full == build_eq_filters()
    joined = ",".join(full)
    for needle in ("highpass=f=80", "equalizer=f=280", "equalizer=f=3000", "treble=g=3.0:f=6500", "acompressor"):
        assert needle in joined
    assert build_filters() == full  # default stays the distillation chain

    assert build_filters("loudnorm") == []
    assert normalize_mode("LOUDNORM") == "loudnorm"
    with pytest.raises(ValueError):
        normalize_mode("eq-only")

    assert process_audio is process_wav
    assert apply_dsp is process_wav


def _write_tone(path: Path, seconds: float = 2.0, sr: int = 24000) -> None:
    import soundfile as sf

    t = np.arange(int(seconds * sr)) / sr
    rng = np.random.default_rng(0)
    wav = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 7000 * t) + 0.01 * rng.standard_normal(t.size)
    sf.write(str(path), wav.astype(np.float32), sr)


def _band_ratio_above(path: Path, cutoff: float = 6000.0) -> float:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32")
    spec = np.abs(np.fft.rfft(wav)) ** 2
    freqs = np.fft.rfftfreq(wav.size, 1.0 / sr)
    return float(spec[freqs > cutoff].sum() / max(spec.sum(), 1e-12))


def test_dsp_loudnorm_mode_has_no_treble_boost(tmp_path: Path):
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    import soundfile as sf

    from lite_matcha.dsp import measure_integrated_lufs, process_wav

    src = tmp_path / "tone.wav"
    _write_tone(src)
    full = tmp_path / "full.wav"
    loud = tmp_path / "loud.wav"
    process_wav(src, full, mode="full")
    process_wav(src, loud, mode="loudnorm")

    for out in (full, loud):
        info = sf.info(str(out))
        assert info.samplerate == 24000 and info.channels == 1 and info.subtype == "PCM_16"
        assert measure_integrated_lufs(out) == pytest.approx(-16.0, abs=1.5)

    # The full chain boosts 6.5 kHz by +3 dB; loudnorm-only must not.
    assert _band_ratio_above(full) > _band_ratio_above(loud) * 1.15
    src_ratio = _band_ratio_above(src)
    assert _band_ratio_above(loud) == pytest.approx(src_ratio, rel=0.25)


def test_checkpoint_rotation_keeps_newest_and_best_last(tmp_path: Path):
    from lite_matcha.utils.training import resolve_keep_last_checkpoints, rotate_step_checkpoints

    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    for step in range(200, 200 * 9, 200):
        (ckpt / f"step_{step:07d}.pt").write_bytes(b"x")
    (ckpt / "best.pt").write_bytes(b"b")
    (ckpt / "last.pt").write_bytes(b"l")
    (ckpt / "notes.txt").write_text("keep")

    removed = rotate_step_checkpoints(ckpt, 5)
    names = sorted(p.name for p in ckpt.iterdir())
    assert len(removed) == 3
    assert names == [
        "best.pt",
        "last.pt",
        "notes.txt",
        "step_0000800.pt",
        "step_0001000.pt",
        "step_0001200.pt",
        "step_0001400.pt",
        "step_0001600.pt",
    ]

    assert rotate_step_checkpoints(ckpt, 0) == []
    assert rotate_step_checkpoints(ckpt, None) == []
    assert len(list(ckpt.glob("step_*.pt"))) == 5

    assert resolve_keep_last_checkpoints({}) == 5
    assert resolve_keep_last_checkpoints({"keep_last": 8}) == 8
    assert resolve_keep_last_checkpoints({"keep_last": 8, "keep_last_checkpoints": 5}) == 5
    assert resolve_keep_last_checkpoints({"keep_last_checkpoints": 0}) is None
    assert resolve_keep_last_checkpoints({"keep_last_checkpoints": None}) is None

    for name in ("custom_distill.yaml", "custom_distill_large.yaml"):
        cfg = load_config(REPO / "configs" / name)
        assert cfg["train"]["keep_last_checkpoints"] == 5
        assert int(cfg["train"]["save_every"]) >= 1000


def test_inference_cli_defaults_and_dsp_mode_flags():
    for script in ("infer.py", "scripts/onnx_infer.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO / script), "--help"], cwd=REPO, capture_output=True, text=True, env=ENV
        )
        assert proc.returncode == 0, proc.stderr
        assert "--steps" in proc.stdout
        assert "--dsp-mode" in proc.stdout and "--no-dsp" in proc.stdout
    for command in ("speak", "full"):
        proc = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "run_all.py"), command, "--help"],
            cwd=REPO,
            capture_output=True,
            text=True,
            env=ENV,
        )
        assert proc.returncode == 0, proc.stderr
        assert "--dsp-mode" in proc.stdout and "--no-dsp" in proc.stdout
        if command == "full":
            assert "--semi-tone-shift" in proc.stdout

    import importlib.util

    for script, argv in (
        ("infer.py", ["--checkpoint", "x.pt", "--text", "hi"]),
        ("scripts/onnx_infer.py", ["--text", "hi"]),
    ):
        spec = importlib.util.spec_from_file_location("cli_mod", REPO / script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        old_argv = sys.argv
        try:
            sys.argv = [script, *argv]
            if hasattr(mod, "parse_args"):
                args = mod.parse_args()
                assert args.n_timesteps == 16
                assert args.dsp_mode == "loudnorm" and args.dsp is True
        finally:
            sys.argv = old_argv
