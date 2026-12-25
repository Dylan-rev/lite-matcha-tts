#!/usr/bin/env python3
"""Build data/corpus_ultra.txt.

Contents:
  * every line of data/corpus_pro.txt (which already contains corpus_starter.txt)
  * high-frequency single words and 2-3 word collocations taken from Tatoeba word
    counts, kept only when the word is in CMUdict and is not mostly capitalized
    (so names and place names are dropped)
  * fresh Tatoeba English sentences (CC BY 2.0 FR), sampled in strata that add
    questions, exclamations, contractions and long multi-clause sentences

Usage:
  python scripts/build_corpus_ultra.py --tatoeba /path/to/sentences.csv
  (sentences.csv is the Tatoeba export: id <TAB> lang <TAB> text)
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_corpus_pro import PROFANITY, WORD_RE  # noqa: E402

ALLOWED_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 ,\.\?\!\':;\-]*$")
BAD_RE = re.compile(r"(--|\.\.|,,|  |'\s|\s'|'$|^'|\d{5,}|[A-Z]{4,}|;\s*;|(?:^|\s)-|-(?:\s|$))")
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
CONTRACTION_RE = re.compile(
    r"\b(?:\w+n't|i'm|\w+'re|\w+'ve|\w+'ll|\w+'d|it's|that's|there's|here's|what's|he's|she's|"
    r"let's|who's|where's|how's|\w+'s)\b",
    re.IGNORECASE,
)

# Extra words that are fine in sentences but odd as isolated dictionary entries.
CONTRACTION_FRAGMENTS = {"ve", "re", "ll", "th", "em"}

# Capitalized words that are ordinary vocabulary rather than names.
CAPITALIZED_OK = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "english", "french", "german", "spanish", "chinese", "japanese", "italian", "russian",
    "korean", "arabic", "portuguese", "dutch", "greek", "latin", "esperanto",
    "american", "british", "european", "christmas", "easter", "god", "tv", "ok", "earth",
    "internet", "mr", "mrs", "ms", "dr",
}
RECURRING_NAMES = {"Tom", "Mary", "Tom's", "Mary's"}

WORD_BLOCKLIST = {
    "ass", "bloody",
    "mr", "mrs", "ms", "dr", "st", "vs", "etc", "ok", "okay", "tv", "pm", "am", "id", "oh", "ah",
    "uh", "um", "huh", "eh", "ha", "wow", "hey", "mm", "hmm", "la", "na", "de", "el", "le", "du",
    "thou", "thee", "thy", "hath", "ye", "doth", "art", "co", "anti", "non", "pre", "ex",
}


def normalize_punct(text: str) -> str:
    t = text.strip()
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2014", ", ").replace("\u2013", "-").replace("\u2026", "...")
    return re.sub(r"\s+", " ", t).strip()


def clean_sentence(text: str, min_words: int, max_words: int) -> str | None:
    t = normalize_punct(text)
    if not t.isascii():
        return None
    if any(ch in t for ch in '"()/'):
        return None
    if not ALLOWED_RE.match(t) or BAD_RE.search(t):
        return None
    if t[-1] not in ".?!":
        return None
    if not t[0].isupper():
        return None
    words = WORD_RE.findall(t)
    if not (min_words <= len(words) <= max_words):
        return None
    lowered = [w.lower() for w in words]
    if any(w in PROFANITY for w in lowered) or "tatoeba" in lowered:
        return None
    if sum(1 for w in words[1:] if w[0].isupper()) > 2:
        return None
    if any(len(w) > 18 for w in words):
        return None
    # Skip lines that glue two sentences together; chunking handles those at inference.
    if re.search(r"[.?!]\s+[A-Z]", t[:-1]):
        return None
    if "bloody" in t.lower():
        return None
    return t


def dedupe_key(line: str) -> str:
    return line.lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tatoeba", required=True, help="Tatoeba sentences.csv (id, lang, text)")
    ap.add_argument("--pro", default=str(REPO_ROOT / "data" / "corpus_pro.txt"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "corpus_ultra.txt"))
    ap.add_argument("--single-words", type=int, default=1800)
    ap.add_argument("--collocations", type=int, default=1000)
    ap.add_argument("--questions", type=int, default=3000)
    ap.add_argument("--exclamations", type=int, default=1300)
    ap.add_argument("--long", type=int, default=4200)
    ap.add_argument("--contractions", type=int, default=3000)
    ap.add_argument("--general", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    from lite_matcha.symbols import SYMBOL_TO_ID, UNK
    from lite_matcha.text.frontend import EnglishFrontend
    from lite_matcha.text.g2p import load_cmudict

    frontend = EnglishFrontend()
    lexicon = load_cmudict()

    def g2p_ok(line: str) -> bool:
        try:
            ph = frontend.text_to_phonemes(line)
        except Exception:
            return False
        return bool(ph) and all(p in SYMBOL_TO_ID and p != UNK for p in ph)

    pro = [l.strip() for l in Path(args.pro).read_text(encoding="utf-8").splitlines() if l.strip()]
    seen = {dedupe_key(l) for l in pro}
    pro_single = {l.lower().strip(".?!") for l in pro if len(l.split()) == 1}

    # ---- pass over Tatoeba: sentence pool, word counts, capitalization, collocations
    pool: list[str] = []
    pool_seen: set[str] = set()
    lower_count: Counter[str] = Counter()
    cap_mid_count: Counter[str] = Counter()
    bigrams: Counter[tuple[str, str]] = Counter()
    trigrams: Counter[tuple[str, str, str]] = Counter()

    with open(args.tatoeba, encoding="utf-8") as f:
        for raw in f:
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[1] != "eng":
                continue
            text = parts[2]
            toks = []
            for m in TOKEN_RE.finditer(text):
                w = m.group(0)
                before = text[: m.start()].rstrip()
                at_start = m.start() == 0 or (before and before[-1] in ".?!\"'")
                if w[0].isupper() and not at_start:
                    cap_mid_count[w.lower()] += 1
                elif not w[0].isupper():
                    lower_count[w.lower()] += 1
                toks.append((w.lower(), bool(at_start), w[0].isupper()))
            # Collocations: runs of lowercase words inside a sentence.
            run: list[str] = []
            runs: list[list[str]] = []
            for lw, at_start, is_cap in toks:
                if is_cap and not at_start:
                    if run:
                        runs.append(run)
                    run = []
                    continue
                run.append(lw)
            if run:
                runs.append(run)
            for r in runs:
                for i in range(len(r) - 1):
                    bigrams[(r[i], r[i + 1])] += 1
                for i in range(len(r) - 2):
                    trigrams[(r[i], r[i + 1], r[i + 2])] += 1

            t = clean_sentence(text, 3, 28)
            if t is None:
                continue
            key = dedupe_key(t)
            if key in pool_seen or key in seen:
                continue
            pool_seen.add(key)
            pool.append(t)

    print("fresh candidate sentences:", len(pool))
    rng = random.Random(args.seed)
    rng.shuffle(pool)

    def is_common_word(w: str) -> bool:
        if not re.fullmatch(r"[a-z]+(?:'[a-z]+)?", w) or w in WORD_BLOCKLIST:
            return False
        if w.replace("'", "") in PROFANITY or w in PROFANITY:
            return False
        if w in CONTRACTION_FRAGMENTS:
            return False
        if w not in lexicon:
            return False
        low = lower_count.get(w, 0)
        cap = cap_mid_count.get(w, 0)
        # Names and places are capitalized mid-sentence; ordinary words almost never are.
        return low >= 20 and cap <= 0.02 * (low + cap)

    freq = Counter(lower_count)

    # ---- single words
    single_words: list[str] = []
    for w, _ in freq.most_common():
        if len(single_words) >= args.single_words:
            break
        if len(w) < 2 and w not in {"a", "i"}:
            continue
        if not is_common_word(w) or w in pro_single or dedupe_key(w) in seen:
            continue
        if not g2p_ok(w):
            continue
        seen.add(dedupe_key(w))
        single_words.append(w)

    # ---- collocations (2-3 words)
    function_words = {
        "the", "a", "an", "of", "to", "in", "on", "at", "for", "with", "and", "or", "but", "is",
        "are", "was", "were", "be", "been", "my", "your", "his", "her", "our", "their", "this",
        "that", "it", "its", "i", "you", "he", "she", "we", "they", "me", "him", "them", "us",
        "not", "do", "does", "did", "have", "has", "had", "will", "would", "can", "could", "as",
        "by", "from", "if", "so", "than", "then", "there", "what", "which", "who", "all", "up",
    }
    scored: list[tuple[int, str]] = []
    for bg, c in bigrams.items():
        if c < 40:
            continue
        if not all(is_common_word(w) or w in {"a", "i"} for w in bg):
            continue
        if all(w in function_words for w in bg):
            continue
        scored.append((c, " ".join(bg)))
    for tg, c in trigrams.items():
        if c < 25:
            continue
        if not all(is_common_word(w) or w in {"a", "i"} for w in tg):
            continue
        if all(w in function_words for w in tg):
            continue
        # Prefer trigrams that are not just a bigram plus a function word on both sides.
        scored.append((c, " ".join(tg)))
    scored.sort(key=lambda x: (-x[0], x[1]))
    collocations: list[str] = []
    n_tri = 0
    for _, phrase in scored:
        if len(collocations) >= args.collocations:
            break
        if len(phrase.split()) == 3:
            if n_tri >= args.collocations * 0.4:
                continue
        if dedupe_key(phrase) in seen:
            continue
        if not g2p_ok(phrase):
            continue
        seen.add(dedupe_key(phrase))
        collocations.append(phrase)
        if len(phrase.split()) == 3:
            n_tri += 1

    # ---- sentence strata
    proper_names: set[str] = set()
    for t in pool:
        for m in TOKEN_RE.finditer(t):
            w = m.group(0)
            if m.start() == 0 or not w[0].isupper() or w == "I":
                continue
            prev = t[: m.start()].rstrip()
            if prev and prev[-1] in ".?!,:;":
                continue
            proper_names.add(w)
    name_caps = {"Tom": 700, "Mary": 450}
    default_name_cap = 12
    name_counts: Counter[str] = Counter()

    def names_in(t: str) -> list[str]:
        return [w for w in TOKEN_RE.findall(t) if w in proper_names]

    def has_strange_name(t: str) -> bool:
        """Reject sentences with rare names or words missing from CMUdict.

        A token is treated as a name when it is capitalized mid-sentence far more
        often than it is written lowercase. Weekdays, months, languages and the
        recurring Tatoeba characters Tom and Mary are kept.
        """
        for w in TOKEN_RE.findall(t):
            base = w.lower().split("'")[0]
            if base == "i" or base in CAPITALIZED_OK:
                continue
            if base not in lexicon:
                return True
            if w[0].isupper() and w not in RECURRING_NAMES:
                low = lower_count.get(base, 0)
                cap = cap_mid_count.get(base, 0)
                if cap >= 5 and cap > 0.5 * (low + cap):
                    return True
        return False

    used: set[str] = set()

    def take(pred, limit: int) -> list[str]:
        out: list[str] = []
        for t in pool:
            if len(out) >= limit:
                break
            key = dedupe_key(t)
            if key in used or key in seen:
                continue
            if not pred(t):
                continue
            if has_strange_name(t):
                continue
            names = names_in(t)
            if any(name_counts[n] >= name_caps.get(n, default_name_cap) for n in names):
                continue
            if not g2p_ok(t):
                continue
            for n in names:
                name_counts[n] += 1
            used.add(key)
            out.append(t)
        return out

    def nwords(t: str) -> int:
        return len(WORD_RE.findall(t))

    questions = take(lambda t: t.endswith("?"), args.questions)
    exclamations = take(lambda t: t.endswith("!"), args.exclamations)
    longs = take(
        lambda t: t.endswith(".") and 12 <= nwords(t) <= 28 and re.search(r"[,;:]", t) is not None,
        args.long,
    )
    contractions = take(
        lambda t: CONTRACTION_RE.search(t) is not None and 4 <= nwords(t) <= 28,
        args.contractions,
    )
    general = take(lambda t: 4 <= nwords(t) <= 28, args.general)
    sentences = questions + exclamations + longs + contractions + general

    final: list[str] = []
    exact: set[str] = set()
    for line in pro + single_words + collocations + sentences:
        if not line or line.lower() in exact:
            continue
        exact.add(line.lower())
        final.append(line)
    rng.shuffle(final)
    Path(args.out).write_text("\n".join(final) + "\n", encoding="utf-8")
    print(
        f"wrote {args.out}: {len(final)} lines = pro {len(pro)} + single words {len(single_words)} "
        f"+ collocations {len(collocations)} + questions {len(questions)} + exclamations {len(exclamations)} "
        f"+ long {len(longs)} + contractions {len(contractions)} + general {len(general)}"
    )


if __name__ == "__main__":
    main()
