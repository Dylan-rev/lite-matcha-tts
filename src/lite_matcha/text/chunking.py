"""Sentence chunking and speed presets for inference on long text.

Long paragraphs are split at sentence punctuation, very long sentences are
split again at commas or conjunctions, each chunk is synthesized separately,
and the waveforms are joined with short silences. Short inputs come back as a
single chunk, so nothing changes for them.
"""

from __future__ import annotations

import re

import numpy as np

PAUSE_CLAUSE = 0.11
PAUSE_SENTENCE = 0.22
PAUSE_PARAGRAPH = 0.35

# Calibrated from acoustic measurements of the step-220,200 checkpoint, which
# spoke about 5-10% faster than the training targets. normal=1.07 brings the
# syllable rate back to about 5.0 syl/s.
SPEED_PRESETS: dict[str, float] = {
    "slow": 1.30,
    "word": 1.20,
    "normal": 1.07,
    "fast": 0.95,
}

ABBREVIATIONS = {
    "mr", "mrs", "ms", "mx", "dr", "prof", "st", "sr", "jr", "vs", "etc", "eg", "ie",
    "us", "uk", "am", "pm", "no", "mt", "ft", "inc", "ltd", "co", "approx", "dept",
    "fig", "al", "cf", "ca",
}

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
# Abbreviations that are usually followed by a capitalized name or noun, so a
# capital letter after them does not start a new sentence.
_TITLE_ABBREVIATIONS = {"mr", "mrs", "ms", "mx", "dr", "prof", "st", "sr", "jr", "mt", "ft"}

# After other abbreviations (U.S., etc., a.m.) a new sentence is assumed only when
# the next word is a typical sentence opener.
_SENTENCE_OPENERS = {
    "i", "i'm", "i've", "i'll", "i'd", "he", "she", "it", "it's", "they", "we", "you", "you're",
    "this", "that", "these", "those", "there", "then", "the", "a", "an", "but", "and", "so",
    "however", "yes", "no", "please", "what", "when", "where", "why", "how", "who", "which",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "will", "would", "should",
    "have", "has", "had", "let's", "my", "his", "her", "their", "our", "if", "after", "before",
}

_CONJUNCTIONS = {"and", "but", "or", "because", "which", "while", "that", "so", "although", "though", "when", "if"}
_CLOSERS = "\"'\u201d\u2019)]"


def resolve_length_scale(preset: str | None, length_scale: float | None) -> float:
    """Explicit length_scale wins; otherwise the preset; otherwise normal."""
    if length_scale is not None:
        if length_scale <= 0:
            raise ValueError(f"length_scale must be positive, got {length_scale}")
        return float(length_scale)
    name = (preset or "normal").strip().lower()
    if name not in SPEED_PRESETS:
        raise ValueError(f"unknown speed preset {preset!r}; choose from {', '.join(SPEED_PRESETS)}")
    return SPEED_PRESETS[name]


def _word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _is_protected_period(text: str, idx: int) -> bool:
    """True when the '.' at idx does not end a sentence."""
    prev = text[idx - 1] if idx > 0 else ""
    nxt = text[idx + 1] if idx + 1 < len(text) else ""
    if prev.isdigit() and nxt.isdigit():
        return True  # decimal number, 3.14
    # Walk back over the token before the period, keeping inner dots (U.S.).
    j = idx - 1
    while j >= 0 and (text[j].isalpha() or text[j] == "."):
        j -= 1
    token = text[j + 1 : idx]
    bare = token.replace(".", "").lower()
    if not bare:
        return False
    if bare in ABBREVIATIONS:
        return True
    if len(bare) == 1 and token[0].isupper():
        return True  # initial, as in "J. K. Rowling"
    if "." in token and all(len(p) <= 1 for p in token.split(".")):
        return True  # dotted abbreviation such as e.g. / p.m.
    return False


def _abbreviation_ends_sentence(text: str, idx: int) -> bool:
    """Decide whether a protected '.' still ends a sentence, e.g. 'in the U.S. Was it...'."""
    prev = text[idx - 1] if idx > 0 else ""
    nxt = text[idx + 1] if idx + 1 < len(text) else ""
    if prev.isdigit() and nxt.isdigit():
        return False
    j = idx - 1
    while j >= 0 and (text[j].isalpha() or text[j] == "."):
        j -= 1
    bare = text[j + 1 : idx].replace(".", "").lower()
    if bare in _TITLE_ABBREVIATIONS or (len(bare) == 1 and text[idx - 1].isupper() and "." not in text[j + 1 : idx]):
        return False
    rest = text[idx + 1 :].lstrip()
    if not rest or not text[idx + 1 : idx + 2].isspace():
        return False
    m = _WORD_RE.match(rest)
    if not m or not rest[0].isupper():
        return False
    return m.group(0).lower() in _SENTENCE_OPENERS


def _split_sentences(paragraph: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    i = 0
    n = len(paragraph)
    while i < n:
        ch = paragraph[i]
        if ch in ".?!;":
            if ch == "." and (paragraph[i - 1 : i] == "." or paragraph[i + 1 : i + 2] == "."):
                i += 1
                continue  # ellipsis
            if ch == "." and _is_protected_period(paragraph, i):
                if not _abbreviation_ends_sentence(paragraph, i):
                    i += 1
                    continue
            end = i + 1
            while end < n and paragraph[end] in ".?!;":
                end += 1
            while end < n and paragraph[end] in _CLOSERS:
                end += 1
            if end >= n or paragraph[end].isspace():
                piece = paragraph[start:end].strip()
                if piece:
                    sentences.append(piece)
                start = end
            i = end
            continue
        i += 1
    tail = paragraph[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    if _word_count(sentence) <= max_words:
        return [sentence]
    tokens = sentence.split()
    # Candidate cut positions are token indexes where the next chunk starts.
    cuts: list[tuple[int, int]] = []  # (index, priority) priority 0 = punctuation, 1 = conjunction
    for k in range(1, len(tokens)):
        prev = tokens[k - 1]
        word = re.sub(r"[^a-z']", "", tokens[k].lower())
        if prev.endswith((",", ":", "\u2014")) or prev.endswith("-") and len(prev) > 1 and prev[-2] == "-":
            cuts.append((k, 0))
        elif word in _CONJUNCTIONS:
            cuts.append((k, 1))
    if not cuts:
        return [sentence]

    chunks: list[str] = []
    begin = 0
    while _word_count(" ".join(tokens[begin:])) > max_words:
        # Prefer the latest punctuation cut that keeps the chunk within max_words,
        # then the latest conjunction cut; otherwise the earliest cut after the limit.
        window = [(k, p) for k, p in cuts if begin < k and _word_count(" ".join(tokens[begin:k])) <= max_words]
        chosen = None
        if window:
            punct = [k for k, p in window if p == 0 and _word_count(" ".join(tokens[begin:k])) >= max(3, max_words // 3)]
            conj = [k for k, p in window if p == 1 and _word_count(" ".join(tokens[begin:k])) >= max(3, max_words // 3)]
            if punct:
                chosen = punct[-1]
            elif conj:
                chosen = conj[-1]
            else:
                chosen = window[-1][0]
        else:
            later = [k for k, _ in cuts if k > begin]
            if not later:
                break
            chosen = later[0]
        piece = " ".join(tokens[begin:chosen]).strip()
        if piece:
            chunks.append(piece)
        begin = chosen
    rest = " ".join(tokens[begin:]).strip()
    if rest:
        chunks.append(rest)
    return chunks or [sentence]


def split_text_chunks(text: str, max_words: int = 26) -> list[tuple[str, float]]:
    """Split text into (chunk, pause_after_seconds) pairs.

    Paragraph breaks use PAUSE_PARAGRAPH, sentence ends PAUSE_SENTENCE, and
    clause splits inside a long sentence PAUSE_CLAUSE. The last chunk has 0.0.
    """
    if max_words < 1:
        raise ValueError("max_words must be >= 1")
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n+", text)]
    paragraphs = [p for p in paragraphs if p]
    if not paragraphs:
        return [(text.strip(), 0.0)]

    out: list[tuple[str, float]] = []
    for p_idx, para in enumerate(paragraphs):
        sentences = _split_sentences(para)
        for s_idx, sent in enumerate(sentences):
            pieces = _split_long_sentence(sent, max_words)
            for c_idx, piece in enumerate(pieces):
                if c_idx < len(pieces) - 1:
                    pause = PAUSE_CLAUSE
                elif s_idx < len(sentences) - 1:
                    pause = PAUSE_SENTENCE
                elif p_idx < len(paragraphs) - 1:
                    pause = PAUSE_PARAGRAPH
                else:
                    pause = 0.0
                out.append((piece, pause))
    if len(out) == 1:
        return [(text.strip(), 0.0)]
    return out


def _fade(wav: np.ndarray, fade_samples: int, fade_in: bool, fade_out: bool) -> np.ndarray:
    wav = np.array(wav, dtype=np.float32, copy=True)
    n = min(fade_samples, wav.shape[0] // 2)
    if n <= 0:
        return wav
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if fade_in:
        wav[:n] *= ramp
    if fade_out:
        wav[-n:] *= ramp[::-1]
    return wav


def concat_audio_chunks(
    chunks: list[tuple[np.ndarray, float]],
    sample_rate: int = 24000,
    fade_ms: float = 5.0,
) -> np.ndarray:
    """Join (waveform, pause_after_seconds) chunks with silence and 5 ms edge fades."""
    waves = [np.asarray(w, dtype=np.float32).reshape(-1) for w, _ in chunks]
    if not waves:
        return np.zeros(0, dtype=np.float32)
    if len(waves) == 1:
        return waves[0]
    fade_samples = int(round(sample_rate * fade_ms / 1000.0))
    parts: list[np.ndarray] = []
    last = len(waves) - 1
    for i, ((_, pause), wav) in enumerate(zip(chunks, waves)):
        parts.append(_fade(wav, fade_samples, fade_in=i > 0, fade_out=i < last))
        if i < last:
            gap = int(round(max(float(pause), 0.0) * sample_rate))
            if gap > 0:
                parts.append(np.zeros(gap, dtype=np.float32))
    return np.concatenate(parts).astype(np.float32, copy=False)
