"""Lightweight English text normalization for TTS.

The rules are intentionally simple so they can be reimplemented on mobile:
numbers, ordinals, common abbreviations, currency, and punctuation cleanup.
"""

from __future__ import annotations

import re
import unicodedata

from lite_matcha.symbols import PUNCT_NORMALIZE

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = [
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
]
_ORDINAL_ONES = {
    "zero": "zeroth",
    "one": "first",
    "two": "second",
    "three": "third",
    "four": "fourth",
    "five": "fifth",
    "six": "sixth",
    "seven": "seventh",
    "eight": "eighth",
    "nine": "ninth",
    "ten": "tenth",
    "eleven": "eleventh",
    "twelve": "twelfth",
    "thirteen": "thirteenth",
    "fourteen": "fourteenth",
    "fifteen": "fifteenth",
    "sixteen": "sixteenth",
    "seventeen": "seventeenth",
    "eighteen": "eighteenth",
    "nineteen": "nineteenth",
}
_ORDINAL_TENS = {
    "twenty": "twentieth",
    "thirty": "thirtieth",
    "forty": "fortieth",
    "fifty": "fiftieth",
    "sixty": "sixtieth",
    "seventy": "seventieth",
    "eighty": "eightieth",
    "ninety": "ninetieth",
}

ABBREVIATIONS = {
    "mr": "mister",
    "mrs": "missus",
    "ms": "miss",
    "dr": "doctor",
    "prof": "professor",
    "st": "saint",
    "jr": "junior",
    "sr": "senior",
    "vs": "versus",
    "etc": "etcetera",
    "eg": "for example",
    "ie": "that is",
    "approx": "approximately",
    "dept": "department",
    "univ": "university",
    "gov": "government",
    "inc": "incorporated",
    "ltd": "limited",
    "co": "company",
    "ave": "avenue",
    "blvd": "boulevard",
    "rd": "road",
    "ft": "fort",
    "mt": "mount",
    "no": "number",
    "fig": "figure",
}

_ABBREV_RE = re.compile(
    r"\b(" + "|".join(sorted(ABBREVIATIONS, key=len, reverse=True)) + r")\.",
    flags=re.IGNORECASE,
)
_ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b", flags=re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")
_CURRENCY_RE = re.compile(r"\$(\d+(?:,\d{3})*(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)%")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_WHITESPACE_RE = re.compile(r"\s+")


def _under_thousand(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] if ones == 0 else f"{_TENS[tens]} {_ONES[ones]}"
    hundreds, rest = divmod(n, 100)
    if rest == 0:
        return f"{_ONES[hundreds]} hundred"
    return f"{_ONES[hundreds]} hundred {_under_thousand(rest)}"


def number_to_words(n: int) -> str:
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 1000:
        return _under_thousand(n)
    parts: list[str] = []
    billions, n = divmod(n, 1_000_000_000)
    millions, n = divmod(n, 1_000_000)
    thousands, n = divmod(n, 1000)
    if billions:
        parts.append(f"{_under_thousand(billions)} billion")
    if millions:
        parts.append(f"{_under_thousand(millions)} million")
    if thousands:
        parts.append(f"{_under_thousand(thousands)} thousand")
    if n:
        parts.append(_under_thousand(n))
    return " ".join(parts) if parts else "zero"


def ordinal_to_words(n: int) -> str:
    words = number_to_words(n)
    chunks = words.split()
    last = chunks[-1]
    if last in _ORDINAL_ONES:
        chunks[-1] = _ORDINAL_ONES[last]
    elif last in _ORDINAL_TENS:
        chunks[-1] = _ORDINAL_TENS[last]
    elif last.endswith("y"):
        chunks[-1] = last[:-1] + "ieth"
    else:
        chunks[-1] = last + "th"
    return " ".join(chunks)


def _expand_decimal(token: str) -> str:
    token = token.replace(",", "")
    if "." in token:
        whole, frac = token.split(".", 1)
        whole_words = number_to_words(int(whole) if whole else 0)
        frac_words = " ".join(_ONES[int(d)] for d in frac)
        return f"{whole_words} point {frac_words}"
    return number_to_words(int(token))


def _expand_currency(match: re.Match[str]) -> str:
    raw = match.group(1).replace(",", "")
    if "." in raw:
        dollars, cents = raw.split(".", 1)
        cents = (cents + "00")[:2]
        d = int(dollars) if dollars else 0
        c = int(cents)
        pieces = []
        if d or c == 0:
            unit = "dollar" if d == 1 else "dollars"
            pieces.append(f"{number_to_words(d)} {unit}")
        if c:
            unit = "cent" if c == 1 else "cents"
            pieces.append(f"{number_to_words(c)} {unit}")
        return " and ".join(pieces)
    d = int(raw)
    unit = "dollar" if d == 1 else "dollars"
    return f"{number_to_words(d)} {unit}"


def _expand_time(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    if minute == 0:
        return f"{number_to_words(hour)} o'clock"
    if minute < 10:
        return f"{number_to_words(hour)} oh {number_to_words(minute)}"
    return f"{number_to_words(hour)} {number_to_words(minute)}"


def normalize_text(text: str) -> str:
    """Normalize English text into a lowercase, speakable string."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    for src, dst in PUNCT_NORMALIZE.items():
        text = text.replace(src, dst)
    text = text.replace("&", " and ")
    text = text.replace("@", " at ")
    text = _CURRENCY_RE.sub(_expand_currency, text)
    text = _PERCENT_RE.sub(lambda m: _expand_decimal(m.group(1)) + " percent", text)
    text = _TIME_RE.sub(_expand_time, text)
    text = _ABBREV_RE.sub(lambda m: ABBREVIATIONS[m.group(1).lower()], text)
    text = _ORDINAL_RE.sub(lambda m: ordinal_to_words(int(m.group(1))), text)
    text = _NUMBER_RE.sub(lambda m: _expand_decimal(m.group(0)), text)
    text = text.replace("'", "'")
    # Keep letters, apostrophes, whitespace, and inventory punctuation.
    text = re.sub(r"[^a-zA-Z'\s,\.!?;:\-\"]+", " ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text.lower()
