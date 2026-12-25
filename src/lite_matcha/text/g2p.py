"""CMUdict lookup with a lightweight rule-based G2P fallback.

The dictionary and fallback are deliberately simple so a mobile client can ship
``phoneme_dict.json`` plus a few dozen letter-to-sound rules.
"""

from __future__ import annotations

import gzip
import json
import re
from functools import lru_cache
from pathlib import Path

from lite_matcha.symbols import CONSONANTS, STRESSED_VOWELS

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ASSETS = Path(__file__).resolve().parents[3] / "assets"
_DEFAULT_DICT_CANDIDATES = [
    _PACKAGE_ROOT / "assets" / "cmudict.dict.gz",
    _REPO_ASSETS / "cmudict.dict.gz",
    _REPO_ASSETS / "cmudict.dict",
]

_VOWEL_SET = set(STRESSED_VOWELS)
_PHONE_SET = set(CONSONANTS) | _VOWEL_SET

# Digraphs and common endings, applied left to right.
_DIGRAPHS = [
    ("tion", ["SH", "AH0", "N"]),
    ("sion", ["ZH", "AH0", "N"]),
    ("ture", ["CH", "ER0"]),
    ("ough", ["OW1"]),
    ("augh", ["AO1"]),
    ("eigh", ["EY1"]),
    ("igh", ["AY1"]),
    ("ch", ["CH"]),
    ("sh", ["SH"]),
    ("th", ["TH"]),
    ("ph", ["F"]),
    ("wh", ["W"]),
    ("ck", ["K"]),
    ("ng", ["NG"]),
    ("qu", ["K", "W"]),
    ("wr", ["R"]),
    ("kn", ["N"]),
    ("ee", ["IY1"]),
    ("oo", ["UW1"]),
    ("ea", ["IY1"]),
    ("oa", ["OW1"]),
    ("ai", ["EY1"]),
    ("ay", ["EY1"]),
    ("oi", ["OY1"]),
    ("oy", ["OY1"]),
    ("au", ["AO1"]),
    ("aw", ["AO1"]),
    ("ow", ["OW1"]),
    ("ou", ["AW1"]),
    ("ew", ["UW1"]),
]

_LETTER = {
    "a": ["AE1"],
    "b": ["B"],
    "c": ["K"],
    "d": ["D"],
    "e": ["EH1"],
    "f": ["F"],
    "g": ["G"],
    "h": ["HH"],
    "i": ["IH1"],
    "j": ["JH"],
    "k": ["K"],
    "l": ["L"],
    "m": ["M"],
    "n": ["N"],
    "o": ["AA1"],
    "p": ["P"],
    "q": ["K"],
    "r": ["R"],
    "s": ["S"],
    "t": ["T"],
    "u": ["AH1"],
    "v": ["V"],
    "w": ["W"],
    "x": ["K", "S"],
    "y": ["Y"],
    "z": ["Z"],
}

_SUFFIXES = [
    ("'s", ["Z"]),
    ("ies", ["IY0", "Z"]),
    ("ied", ["IY0", "D"]),
    ("ing", ["IH0", "NG"]),
    ("est", ["AH0", "S", "T"]),
    ("ers", ["ER0", "Z"]),
    ("er", ["ER0"]),
    ("ed", ["D"]),
    ("es", ["IH0", "Z"]),
    ("ly", ["L", "IY0"]),
    ("s", ["Z"]),
]


def _open_dict(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def find_cmudict_path() -> Path | None:
    for candidate in _DEFAULT_DICT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


@lru_cache(maxsize=1)
def load_cmudict(path: str | None = None) -> dict[str, list[str]]:
    dict_path = Path(path) if path else find_cmudict_path()
    table: dict[str, list[str]] = {}
    if dict_path is None or not dict_path.exists():
        return table
    with _open_dict(dict_path) as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith(";;;"):
                continue
            if "  " in line:
                word, phones = line.split("  ", 1)
            else:
                parts = line.split()
                if len(parts) < 2:
                    continue
                word, phones = parts[0], " ".join(parts[1:])
            word = word.lower()
            if word.endswith(")"):
                # Keep the first listed pronunciation only.
                base = word[: word.rfind("(")]
                if base in table:
                    continue
                word = base
            if word in table:
                continue
            table[word] = phones.split()
    return table


def _is_vowel_letter(ch: str) -> bool:
    return ch in "aeiouy"


def _apply_magic_e(word: str) -> str | None:
    if len(word) >= 3 and word.endswith("e") and not _is_vowel_letter(word[-2]) and _is_vowel_letter(word[-3]):
        return word[:-1]
    return None


def _rule_g2p(word: str) -> list[str]:
    """Very small letter-to-sound fallback for OOV tokens."""
    w = word.lower()
    phones: list[str] = []
    magic = _apply_magic_e(w)
    long_vowel = None
    if magic is not None:
        long_vowel = magic[-2] if len(magic) >= 2 else None
        w = magic

    i = 0
    while i < len(w):
        matched = False
        for graph, mapping in _DIGRAPHS:
            if w.startswith(graph, i):
                phones.extend(mapping)
                i += len(graph)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        if long_vowel is not None and i == len(w) - 2 and ch == long_vowel:
            phones.extend({"a": ["EY1"], "e": ["IY1"], "i": ["AY1"], "o": ["OW1"], "u": ["UW1"], "y": ["AY1"]}.get(ch, _LETTER.get(ch, [])))
        elif ch == "c" and i + 1 < len(w) and w[i + 1] in "eiy":
            phones.append("S")
        elif ch == "g" and i + 1 < len(w) and w[i + 1] in "eiy":
            phones.append("JH")
        elif ch == "y" and i == 0:
            phones.append("Y")
        elif ch == "y":
            phones.append("IY0")
        else:
            phones.extend(_LETTER.get(ch, []))
        i += 1

    if not phones:
        phones = ["AH0"]
    return _ensure_stress(phones)


def _ensure_stress(phones: list[str]) -> list[str]:
    if any(p[-1:] in "012" for p in phones if p):
        return phones
    out = []
    stressed = False
    for p in phones:
        if not stressed and p in {v[:-1] for v in STRESSED_VOWELS}:
            out.append(p + "1")
            stressed = True
        elif p in {v[:-1] for v in STRESSED_VOWELS}:
            out.append(p + "0")
        else:
            out.append(p)
    return out


def _sanitize_phones(phones: list[str]) -> list[str]:
    clean = []
    for p in phones:
        p = p.strip().upper()
        if p in _PHONE_SET:
            clean.append(p)
        elif p + "0" in _PHONE_SET:
            clean.append(p + "0")
    return clean or ["AH0"]


class G2P:
    def __init__(self, dict_path: str | None = None, lexicon: dict[str, list[str]] | None = None):
        self.lexicon = lexicon if lexicon is not None else load_cmudict(dict_path)

    def lookup(self, word: str) -> list[str] | None:
        key = word.lower().strip("'")
        if key in self.lexicon:
            return list(self.lexicon[key])
        if word.lower() in self.lexicon:
            return list(self.lexicon[word.lower()])
        return None

    def pronounce(self, word: str) -> list[str]:
        raw = word.strip()
        if not raw:
            return []
        hit = self.lookup(raw)
        if hit:
            return _sanitize_phones(hit)

        lower = raw.lower()
        # Hyphen / apostrophe compounds.
        if "-" in lower:
            parts = [p for p in lower.split("-") if p]
            phones: list[str] = []
            for part in parts:
                phones.extend(self.pronounce(part))
            return phones

        for suffix, suffix_phones in _SUFFIXES:
            if lower.endswith(suffix) and len(lower) > len(suffix) + 1:
                stem = lower[: -len(suffix)]
                stem_phones = self.lookup(stem)
                if stem_phones:
                    return _sanitize_phones(stem_phones + suffix_phones)
                # doubling: running -> run
                if suffix in {"ing", "ed", "er", "est"} and len(stem) >= 2 and stem[-1] == stem[-2]:
                    stem_phones = self.lookup(stem[:-1])
                    if stem_phones:
                        return _sanitize_phones(stem_phones + suffix_phones)

        if lower.endswith("'s"):
            stem = self.pronounce(lower[:-2])
            return _sanitize_phones(stem + ["Z"])

        return _sanitize_phones(_rule_g2p(re.sub(r"[^a-z]", "", lower)))

    def export_json(self, path: str | Path, max_words: int | None = None) -> None:
        items = self.lexicon.items()
        if max_words is not None:
            items = list(items)[:max_words]
        payload = {word: phones for word, phones in items}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
