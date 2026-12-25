#!/usr/bin/env python3
"""Validate a distillation corpus for uniqueness, cleanliness, and G2P coverage."""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lite_matcha.symbols import CONSONANTS, SYMBOL_TO_ID, UNK, VOWELS  # noqa: E402
from lite_matcha.text.frontend import EnglishFrontend  # noqa: E402

ALLOWED_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ,\.\?\!\':;\-]*$")
NUMBERING_RE = re.compile(r"^\s*\d+[\.\)\:\-]\s+")


def load_lines(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8").splitlines()
    lines = []
    for i, line in enumerate(raw, start=1):
        if line.strip() == "":
            raise ValueError(f"Empty line at {path}:{i}")
        if line != line.strip():
            raise ValueError(f"Leading/trailing whitespace at {path}:{i}")
        lines.append(line)
    return lines


def validate_corpus(path: Path, min_lines: int = 1000) -> dict:
    lines = load_lines(path)
    if len(lines) < min_lines:
        raise ValueError(f"Need at least {min_lines} lines, found {len(lines)}")

    lowered = [ln.lower() for ln in lines]
    counts = Counter(lowered)
    dupes = [text for text, n in counts.items() if n > 1]
    if dupes:
        raise ValueError(f"Duplicate lines found, e.g. {dupes[:5]}")

    frontend = EnglishFrontend()
    phones: set[str] = set()
    for i, line in enumerate(lines, start=1):
        if NUMBERING_RE.match(line):
            raise ValueError(f"Numbered line is not allowed at {path}:{i}: {line}")
        if not ALLOWED_RE.match(line):
            raise ValueError(f"Uncleansed characters at {path}:{i}: {line}")
        try:
            line.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError(f"Non UTF-8 content at {path}:{i}") from exc
        phonemes = frontend.text_to_phonemes(line)
        content = [p for p in phonemes if p not in {"<bos>", "<eos>", " "}]
        if not content:
            raise ValueError(f"G2P produced no phonemes at {path}:{i}: {line}")
        for phone in phonemes:
            if phone not in SYMBOL_TO_ID or phone == UNK:
                raise ValueError(f"Unknown phoneme {phone!r} at {path}:{i}: {line}")
            phones.add(phone)

    missing_consonants = [p for p in CONSONANTS if p not in phones]
    missing_vowels = [v for v in VOWELS if not any(f"{v}{s}" in phones for s in ("0", "1", "2"))]
    if missing_consonants or missing_vowels:
        raise ValueError(
            "Incomplete G2P phoneme coverage: "
            f"missing consonants={missing_consonants} missing vowels={missing_vowels}"
        )

    return {
        "path": str(path),
        "lines": len(lines),
        "unique": len(counts),
        "phonemes": len(phones),
        "missing_consonants": missing_consonants,
        "missing_vowels": missing_vowels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an English distillation corpus")
    parser.add_argument("corpus", nargs="?", default="data/corpus_starter.txt")
    parser.add_argument("--min-lines", type=int, default=1000)
    args = parser.parse_args()
    report = validate_corpus(Path(args.corpus), min_lines=args.min_lines)
    print(
        f"OK {report['path']}: {report['lines']} unique clean lines, "
        f"{report['phonemes']} phoneme symbols covered"
    )


if __name__ == "__main__":
    main()
