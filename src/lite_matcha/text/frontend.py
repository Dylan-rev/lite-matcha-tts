"""English text frontend: normalize, G2P, punctuation pauses, token IDs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from lite_matcha.symbols import (
    BOS,
    EOS,
    PAD,
    PUNCTUATION,
    SPACE,
    SYMBOL_TO_ID,
    SYMBOLS,
    UNK,
    symbol_id,
)
from lite_matcha.text.g2p import G2P, _DIGRAPHS, _LETTER, _SUFFIXES
from lite_matcha.text.normalize import ABBREVIATIONS, normalize_text

_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[,\.!?;:\-\"]")


class EnglishFrontend:
    def __init__(
        self,
        dict_path: str | None = None,
        add_bos_eos: bool = True,
        g2p: G2P | None = None,
    ):
        self.g2p = g2p or G2P(dict_path=dict_path)
        self.add_bos_eos = add_bos_eos

    def normalize(self, text: str) -> str:
        return normalize_text(text)

    def text_to_phonemes(self, text: str, normalize: bool = True) -> list[str]:
        spoken = self.normalize(text) if normalize else text.lower().strip()
        tokens = _TOKEN_RE.findall(spoken)
        phones: list[str] = []
        if self.add_bos_eos:
            phones.append(BOS)
        prev_was_word = False
        for tok in tokens:
            if tok in PUNCTUATION:
                if phones and phones[-1] == SPACE:
                    phones.pop()
                phones.append(tok)
                prev_was_word = False
                continue
            if prev_was_word:
                phones.append(SPACE)
            phones.extend(self.g2p.pronounce(tok))
            prev_was_word = True
        if phones and phones[-1] == SPACE:
            phones.pop()
        if self.add_bos_eos:
            phones.append(EOS)
        if not phones:
            phones = [BOS, EOS] if self.add_bos_eos else [PAD]
        return phones

    def phonemes_to_ids(self, phonemes: list[str]) -> list[int]:
        return [symbol_id(p) for p in phonemes]

    def text_to_ids(self, text: str, normalize: bool = True) -> list[int]:
        return self.phonemes_to_ids(self.text_to_phonemes(text, normalize=normalize))

    def __call__(self, text: str) -> dict:
        normalized = self.normalize(text)
        phonemes = self.text_to_phonemes(normalized, normalize=False)
        return {
            "text": text,
            "normalized": normalized,
            "phonemes": phonemes,
            "ids": self.phonemes_to_ids(phonemes),
        }


_DEFAULT_FRONTEND: EnglishFrontend | None = None


def get_frontend() -> EnglishFrontend:
    global _DEFAULT_FRONTEND
    if _DEFAULT_FRONTEND is None:
        _DEFAULT_FRONTEND = EnglishFrontend()
    return _DEFAULT_FRONTEND


def text_to_phonemes(text: str) -> list[str]:
    return get_frontend().text_to_phonemes(text)


def text_to_ids(text: str) -> list[int]:
    return get_frontend().text_to_ids(text)


def export_mobile_assets(out_dir: str | Path, frontend: EnglishFrontend | None = None) -> Path:
    """Write a JSON bundle that a mobile client can use without Python."""
    frontend = frontend or get_frontend()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "symbols.json").write_text(
        json.dumps({"symbols": SYMBOLS, "symbol_to_id": SYMBOL_TO_ID, "pad": PAD, "unk": UNK}, indent=2),
        encoding="utf-8",
    )
    frontend.g2p.export_json(out / "phoneme_dict.json")
    rules = {
        "abbreviations": ABBREVIATIONS,
        "digraphs": _DIGRAPHS,
        "letters": _LETTER,
        "suffixes": _SUFFIXES,
        "notes": (
            "Lookup phoneme_dict.json first (lowercase keys). "
            "If missing, strip a known suffix and retry, otherwise apply digraph/letter rules. "
            "Keep punctuation tokens as pauses."
        ),
    }
    (out / "g2p_fallback.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")
    return out
