from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lite_matcha.dsp import FFmpegNotFoundError, measure_integrated_lufs, process_wav, require_ffmpeg


def _write_synth(path: Path, sr: int = 22050, seconds: float = 4.0, amp: float = 0.05) -> None:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False)
    wav = amp * (
        0.7 * np.sin(2 * np.pi * 220 * t)
        + 0.2 * np.sin(2 * np.pi * 880 * t)
        + 0.1 * np.sin(2 * np.pi * 3200 * t)
    )
    sf.write(str(path), wav.astype(np.float32), sr)


def test_require_ffmpeg_errors_when_missing(monkeypatch):
    monkeypatch.setattr("lite_matcha.dsp.shutil.which", lambda _: None)
    with pytest.raises(FFmpegNotFoundError, match="ffmpeg was not found"):
        require_ffmpeg()


def test_dsp_outputs_24k_mono_pcm_without_clipping(tmp_path: Path):
    src = tmp_path / "in.wav"
    dst = tmp_path / "out.wav"
    _write_synth(src)
    process_wav(src, dst, air_gain_db=2.0, target_lufs=-16.0)

    info = sf.info(str(dst))
    audio, sr = sf.read(str(dst), dtype="float32")
    assert sr == 24000
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert audio.size > 0
    assert np.isfinite(audio).all()
    peak = float(np.max(np.abs(audio)))
    # True-peak target is -1.0 dBTP ≈ 0.891; allow a small measurement margin.
    assert peak <= 0.95
    assert peak > 0.05

    measured = measure_integrated_lufs(dst)
    assert abs(measured - (-16.0)) < 1.5


def test_dsp_handles_short_word_clip(tmp_path: Path):
    src = tmp_path / "short.wav"
    dst = tmp_path / "short_out.wav"
    _write_synth(src, sr=24000, seconds=0.4, amp=0.08)
    process_wav(src, dst)
    audio, sr = sf.read(str(dst), dtype="float32")
    assert sr == 24000
    assert np.isfinite(audio).all()
    assert float(np.max(np.abs(audio))) <= 0.95
