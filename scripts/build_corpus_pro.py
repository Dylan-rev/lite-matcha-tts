#!/usr/bin/env python3
"""Build data/corpus_pro.txt from natural English sentences (Tatoeba, CC BY 2.0 FR)
plus the vocabulary / minimal-pair lines of data/corpus_starter.txt.

Usage: python scripts/build_corpus_pro.py --tatoeba /path/to/sentences.csv
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src"))

ALLOWED_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 ,\.\?\!\':;\-]*$")
BAD_RE = re.compile(r"(--|\.\.|,,|  |'\s|\s'|'$|^'|\d{5,}|[A-Z]{4,})")
PROFANITY = {
    "fuck", "fucking", "fucked", "shit", "bitch", "bastard", "asshole", "damn", "dick",
    "piss", "crap", "slut", "whore", "sex", "sexy", "porn", "nude", "naked", "kill",
    "killed", "murder", "murdered", "suicide", "gun", "drugs", "drunk", "hell", "stupid",
    "idiot", "hate", "dead", "die", "died", "death", "blood", "war", "bomb", "terrorist",
}
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def clean(text: str) -> str | None:
    t = text.strip()
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2014", ", ").replace("\u2013", "-").replace("\u2026", "...")
    if not t.isascii():
        return None
    if '"' in t or "(" in t or ")" in t or "/" in t:
        return None
    t = re.sub(r"\s+", " ", t).strip()
    if not ALLOWED_RE.match(t):
        return None
    if BAD_RE.search(t):
        return None
    if t[-1] not in ".?!":
        return None
    words = WORD_RE.findall(t)
    if not (7 <= len(words) <= 24):
        return None
    if any(w.lower() in PROFANITY for w in words):
        return None
    if any(w.lower() == "tatoeba" for w in words):
        return None
    # Avoid lines that are mostly proper nouns / lists.
    caps = sum(1 for w in words[1:] if w[0].isupper())
    if caps > 2:
        return None
    if any(len(w) > 18 for w in words):
        return None
    if not t[0].isupper():
        return None
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tatoeba", required=True)
    ap.add_argument("--starter", default=str(REPO_ROOT / "data" / "corpus_starter.txt"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "corpus_pro.txt"))
    ap.add_argument("--sentences", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    from lite_matcha.symbols import SYMBOL_TO_ID, UNK
    from lite_matcha.text.frontend import EnglishFrontend

    frontend = EnglishFrontend()

    def g2p_ok(line: str) -> bool:
        try:
            ph = frontend.text_to_phonemes(line)
        except Exception:
            return False
        return all(p in SYMBOL_TO_ID and p != UNK for p in ph)

    seen: set[str] = set()
    pool: list[str] = []
    with open(args.tatoeba, encoding="utf-8") as f:
        for raw in f:
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[1] != "eng":
                continue
            t = clean(parts[2])
            if t is None:
                continue
            key = re.sub(r"[^a-z0-9]", "", t.lower())
            if key in seen:
                continue
            seen.add(key)
            pool.append(t)
    print("candidate natural sentences:", len(pool))
    rng = random.Random(args.seed)
    rng.shuffle(pool)

    # Tatoeba is dominated by sentences about "Tom" and "Mary"; cap recurring
    # proper names so the corpus stays varied instead of repeating the same subjects.
    # A word counts as a proper name if it ever appears capitalized mid-sentence.
    proper_names: set[str] = set()
    for t in pool:
        for m in re.finditer(r"[A-Za-z]+", t):
            w = m.group(0)
            if m.start() == 0 or not w[0].isupper() or w == "I":
                continue
            prev = t[: m.start()].rstrip()
            if prev and prev[-1] in ".?!,:;":
                continue
            proper_names.add(w)
    name_caps = {"Tom": 260, "Mary": 170}
    default_name_cap = 30
    name_counts: dict[str, int] = {}

    def names_in(t: str) -> list[str]:
        return [w for w in re.findall(r"[A-Za-z]+", t) if w in proper_names]

    sentences: list[str] = []
    for t in pool:
        if len(sentences) >= args.sentences:
            break
        names = names_in(t)
        if any(name_counts.get(n, 0) >= name_caps.get(n, default_name_cap) for n in names):
            continue
        if not g2p_ok(t):
            continue
        for n in names:
            name_counts[n] = name_counts.get(n, 0) + 1
        sentences.append(t)

    starter = [l.strip() for l in Path(args.starter).read_text(encoding="utf-8").splitlines() if l.strip()]
    vocab: list[str] = []
    sent_keys = {re.sub(r"[^a-z0-9]", "", s.lower()) for s in sentences}
    for l in starter:
        if l not in vocab:
            vocab.append(l)

    out_lines = sentences + vocab
    # final dedupe on exact text
    final: list[str] = []
    exact: set[str] = set()
    for l in out_lines:
        if l in exact:
            continue
        exact.add(l)
        final.append(l)
    Path(args.out).write_text("\n".join(final) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(final)} lines ({len(sentences)} sentences, {len(vocab)} starter lines)")


if __name__ == "__main__":
    main()
