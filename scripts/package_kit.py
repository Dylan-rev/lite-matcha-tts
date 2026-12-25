#!/usr/bin/env python3
"""Build a clean distributable zip of the turnkey kit."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

EXCLUDE_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "third_party",
    "__pycache__",
    ".pytest_cache",
    "runs",
    "dist",
    "outputs",
    "checkpoints",
    ".mypy_cache",
    ".ruff_cache",
}
EXCLUDE_FILE_SUFFIXES = {".pyc", ".pyo", ".pt", ".ckpt", ".onnx"}
EXCLUDE_FILE_NAMES = {".env.local", ".DS_Store"}
REQUIRED_FILES = {
    "README.md",
    "run.sh",
    "colab_train.ipynb",
    "data/corpus_starter.txt",
    "scripts/setup.sh",
    "scripts/run_all.py",
}


def should_skip(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part in EXCLUDE_DIR_NAMES or part.endswith(".egg-info") for part in rel.parts):
        return True
    if path.name in EXCLUDE_FILE_NAMES:
        return True
    if path.suffix in EXCLUDE_FILE_SUFFIXES:
        return True
    return False


def EXCLUDE_DIR_Names_safe(parts) -> set[str]:
    return EXCLUDE_DIR_NAMES


def iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIR_NAMES]
        for name in filenames:
            path = Path(dirpath) / name
            if should_skip(path, root):
                continue
            yield path


def package_kit(root: Path, out_zip: Path) -> Path:
    missing = [name for name in sorted(REQUIRED_FILES) if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(f"Kit is missing required files: {missing}")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in iter_files(root):
            zf.write(path, arcname=str(Path("lite-matcha-tts-kit") / path.relative_to(root)))
    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Package the Lite Matcha turnkey kit")
    parser.add_argument("--root", type=str, default=None)
    parser.add_argument("--out", type=str, default="dist/lite-matcha-tts-kit.zip")
    args = parser.parse_args()
    root = Path(args.root) if args.root else Path(__file__).resolve().parents[1]
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    package_kit(root, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
