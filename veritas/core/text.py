"""Shared text utilities used by the analyzer, detector, humanizer and benchmark."""
from __future__ import annotations

import re

# Abbreviations that end with a period but do not end a sentence.
_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "no", "fig", "eq", "al", "inc", "ltd", "approx", "dept", "est", "vol", "pp",
    "cf", "u.s", "u.k", "a.m", "p.m", "ph.d", "jan", "feb", "mar", "apr", "jun",
    "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}

_BOUNDARY = re.compile(r'[.!?]+["\')\]]*\s+')
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019][A-Za-z]+)?")
_WS_RE = re.compile(r"\s+")


def normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, tolerant of abbreviations and decimals."""
    text = text.strip()
    if not text:
        return []
    out: list[str] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        end = m.end()
        nxt = text[end:end + 1]
        if nxt and not (nxt.isupper() or nxt in "\"'([\u201c\u2018"):
            continue
        chunk = text[start:end]
        mm = re.search(r"([A-Za-z][A-Za-z.]*)[.!?]+[\"')\]]*\s*$", chunk)
        if mm:
            w = mm.group(1).lower().rstrip(".")
            if w in _ABBREV or len(w) == 1:
                continue
        out.append(chunk.strip())
        start = end
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def split_blocks(text: str) -> list[str]:
    """Split text into paragraph-like blocks (blank-line separated, else lines)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    if re.search(r"\n\s*\n", text):
        parts = re.split(r"\n\s*\n", text)
    else:
        parts = text.split("\n")
    return [p.strip() for p in parts if p.strip()]


def join_blocks(blocks: list[str], original: str = "") -> str:
    sep = "\n\n" if re.search(r"\n\s*\n", original) else "\n"
    return sep.join(blocks)


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def word_count(text: str) -> int:
    return len(words(text))


def syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def flesch_reading_ease(text: str) -> float:
    """Flesch Reading Ease (higher = easier). 0.0 when text is too short."""
    w = words(text)
    s = split_sentences(text)
    if not w or not s:
        return 0.0
    syl = sum(syllables(x) for x in w)
    return 206.835 - 1.015 * (len(w) / len(s)) - 84.6 * (syl / len(w))
