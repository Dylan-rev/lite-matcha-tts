"""Phoneme / punctuation symbol table shared by training and mobile clients.

The inventory is ARPAbet with lexical stress on vowels (CMUdict style), plus a
small set of pause and punctuation tokens.  IDs are stable: do not reorder
without retraining.
"""

from __future__ import annotations

PAD = "_"
UNK = "<unk>"
SPACE = " "
BOS = "<bos>"
EOS = "<eos>"

PUNCTUATION = [",", ".", "!", "?", ";", ":", "-", '"']

# Unstressed consonants in CMUdict.
CONSONANTS = [
    "B",
    "CH",
    "D",
    "DH",
    "F",
    "G",
    "HH",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
]

VOWELS = [
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
]

STRESSED_VOWELS = [f"{v}{s}" for v in VOWELS for s in ("0", "1", "2")]

SPECIAL = [PAD, UNK, BOS, EOS, SPACE]

SYMBOLS = SPECIAL + PUNCTUATION + CONSONANTS + STRESSED_VOWELS
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYMBOL = {i: s for s, i in SYMBOL_TO_ID.items()}
VOCAB_SIZE = len(SYMBOLS)

PAUSE_TOKENS = {",", ".", "!", "?", ";", ":", "-", '"', SPACE}

# Map a few orthographic variants onto the inventory.
PUNCT_NORMALIZE = {
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "；": ";",
    "：": ":",
    "—": "-",
    "–": "-",
    "…": ".",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "(": ",",
    ")": ",",
    "[": ",",
    "]": ",",
}


def symbol_id(symbol: str) -> int:
    return SYMBOL_TO_ID.get(symbol, SYMBOL_TO_ID[UNK])


def ids_to_symbols(ids: list[int]) -> list[str]:
    return [ID_TO_SYMBOL.get(int(i), UNK) for i in ids]


def is_vowel(phone: str) -> bool:
    return phone[:2] in VOWELS or phone[:2] in {"AA", "AE", "AH", "AO", "AW", "AY"}
