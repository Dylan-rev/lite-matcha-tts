import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from lite_matcha.utils.config import load_config
from scripts.validate_corpus import validate_corpus


def test_corpus_starter_validation():
    repo = Path(__file__).resolve().parents[1]
    report = validate_corpus(repo / "data" / "corpus_starter.txt", min_lines=1000)
    assert report["lines"] >= 1000
    assert report["unique"] == report["lines"]
    assert report["phonemes"] >= 60


def test_custom_distill_config_loads():
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "configs" / "custom_distill.yaml")
    assert cfg["data"]["sample_rate"] == 24000
    assert cfg["data"]["n_mels"] == 100
    assert cfg["model"]["n_feats"] == 100
    assert cfg["train"]["device"] == "auto"
    assert cfg["train"]["grad_accum_steps"] >= 1
    assert cfg["dsp"]["target_lufs"] == -16.0


def test_package_kit_zip_contents(tmp_path: Path):
    repo = Path(__file__).resolve().parents[1]
    out = tmp_path / "lite-matcha-tts-kit.zip"
    proc = subprocess.run(
        [sys.executable, str(repo / "scripts" / "package_kit.py"), "--out", str(out)],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out.exists() and out.stat().st_size > 1000
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
    joined = "\n".join(names)
    assert "lite-matcha-tts-kit/README.md" in names
    assert "lite-matcha-tts-kit/data/corpus_starter.txt" in names
    assert "lite-matcha-tts-kit/scripts/setup.sh" in names
    assert "lite-matcha-tts-kit/run.sh" in names
    assert "lite-matcha-tts-kit/colab_train.ipynb" in names
    assert ".git/" not in joined
    assert ".venv/" not in joined
    assert "third_party/" not in joined
    assert "__pycache__/" not in joined
    assert ".pytest_cache/" not in joined


def test_offline_quickstart_and_onnx_infer(tmp_path: Path):
    repo = Path(__file__).resolve().parents[1]
    work = tmp_path / "quickstart"
    env = {**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(repo / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts" / "run_all.py"),
            "quickstart",
            "--offline-smoke",
            "--work-dir",
            str(work),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    wav = work / "quickstart.wav"
    assert wav.exists() and wav.stat().st_size > 100
    audio, sr = sf.read(str(wav), dtype="float32")
    assert sr == 24000
    assert audio.size > 0
    assert np.isfinite(audio).all()

    bundle = work / "dist_mobile"
    for name in (
        "model_fp32.onnx",
        "model_int8.onnx",
        "decoder_step_fp32.onnx",
        "decoder_step_int8.onnx",
        "vocab.json",
        "config.json",
        "README_MOBILE.md",
    ):
        assert (bundle / name).exists(), name
    cfg = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
    assert cfg["sample_rate"] == 24000

    onnx_out = tmp_path / "onnx_int8.wav"
    infer = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts" / "onnx_infer.py"),
            "--bundle",
            str(bundle),
            "--text",
            "Hello, world.",
            "--out",
            str(onnx_out),
            "--n-timesteps",
            "2",
            "--dsp",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
    )
    assert infer.returncode == 0, infer.stdout + "\n" + infer.stderr
    assert "RTF=" in infer.stdout
    assert onnx_out.exists() and onnx_out.stat().st_size > 100


def _cell_source(cell: dict) -> str:
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def _python_without_colab_magics(source: str) -> str:
    cleaned = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%") or stripped.startswith("?"):
            indent = line[: len(line) - len(stripped)]
            cleaned.append(f"{indent}pass")
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def test_colab_train_notebook_is_valid():
    import ast

    repo = Path(__file__).resolve().parents[1]
    path = repo / "colab_train.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    cells = notebook.get("cells") or []
    assert cells, "notebook has no cells"
    code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
    markdown_cells = [cell for cell in cells if cell.get("cell_type") == "markdown"]
    assert code_cells
    assert markdown_cells
    joined = "\n".join(_cell_source(cell) for cell in cells)
    for needle in (
        "nvidia-smi",
        "google.colab.drive.mount",
        "WORK_DIR",
        "ENABLE_SEEDVC",
        "./run.sh quickstart",
        "scripts/run_all.py",
        "IPython.display",
        "./run.sh export",
        "google.colab.files.upload",
        "google.colab.files.download",
        "apt-get install -y ffmpeg espeak-ng",
    ):
        assert needle in joined, needle
    for index, cell in enumerate(code_cells):
        source = _python_without_colab_magics(_cell_source(cell))
        if not source.strip():
            continue
        try:
            ast.parse(source)
        except SyntaxError as exc:
            raise AssertionError(f"Invalid Python syntax in code cell {index}: {exc}") from exc
