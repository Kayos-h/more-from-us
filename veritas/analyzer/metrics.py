"""Stylometric metrics computed from raw text (pure stdlib)."""
from __future__ import annotations

import math
import re
from collections import Counter

from ..core.text import (
    flesch_reading_ease,
    normalize_ws,
    split_blocks,
    split_sentences,
    words,
)
from .lexicon import (
    AI_TELLS,
    COLLOQUIAL_MARKERS,
    FORMAL_CONNECTIVES,
)

CONTENT_STOPWORDS: set[str] = set(
    """a an the and or but if then than so such as of to in on at by for with from into onto
    about above after again against all am are is was were be been being do does did doing
    have has had having i me my mine myself we us our ours you your yours he him his she her
    hers it its they them their theirs this that these those there here what which who whom
    whose when where why how not no nor only own same too very can will just should now
    would could may might must shall get got also more most some any each every both few
    other another over under up down out off once again further once more less least ever
    never always often sometimes really actually pretty quite rather much many even still
    because while although though until unless since before during between through without
    within upon toward towards across behind beyond around among per via etc it's don't
    doesn't didn't isn't aren't wasn't weren't won't wouldn't can't couldn't shouldn't
    couldn't i'm i've i'd i'll you're you've you'd you'll we're we've we'd we'll they're
    they've they'd they'll he's she's that's there's what's who's let's""".split()
)

_PASSIVE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|am)\s+(?:\w+ly\s+)?"
    r"(?:\w+(?:ed|en)|known|done|made|seen|taken|given|found|shown|written|built|held|"
    r"kept|left|sent|told|thought|brought|bought|caught|taught|understood)\b",
    re.I,
)
_CONTRACTION_RE = re.compile(
    r"\b\w+['\u2019](?:t|re|ve|ll|d|m)\b|"
    r"\b(?:it|that|there|he|she|what|who|here|where|how|let)['\u2019]s\b",
    re.I,
)
_FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
_SECOND_PERSON = {"you", "your", "yours"}
_SENT_STARTERS = {"and", "but", "so", "or", "yet", "plus", "because"}
_PUNCT_TYPES = [
    ("em_dash", re.compile(r"\u2014")),
    ("semicolon", re.compile(r";")),
    ("question", re.compile(r"\?")),
    ("exclamation", re.compile(r"!")),
    ("colon", re.compile(r":")),
    ("parentheses", re.compile(r"\(")),
]


def _pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.I)


_AI_TELL_PATTERNS = [(p, w, _pattern(p)) for p, w in AI_TELLS.items()]
_CONNECTIVE_PATTERNS = [(p, _pattern(p)) for p in FORMAL_CONNECTIVES]
_COLLOQUIAL_PATTERNS = [(p, _pattern(p)) for p in COLLOQUIAL_MARKERS]


def _entropy(labels: list[str]) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _stdev(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def content_words(text: str) -> list[str]:
    out: list[str] = []
    for w in words(text):
        lw = w.lower()
        if lw in CONTENT_STOPWORDS or len(lw) <= 2:
            continue
        if lw.endswith("'s") or lw.endswith("\u2019s"):
            lw = lw[:-2]
        if lw.endswith("ies") and len(lw) > 4:
            lw = lw[:-3] + "y"
        elif lw.endswith("s") and not lw.endswith("ss") and len(lw) > 3:
            lw = lw[:-1]
        out.append(lw)
    return out


def analyze_metrics(text: str) -> dict:
    text = normalize_ws(text.replace("\r\n", "\n"))
    lower = text.lower()
    sentences = split_sentences(text)
    paragraphs = split_blocks(text)
    w_tokens = words(text)
    n_words = len(w_tokens)
    n_sentences = len(sentences)
    n_paragraphs = len(paragraphs)
    if n_words == 0 or n_sentences == 0:
        raise ValueError("text has no words")

    sent_lengths = [len(words(s)) for s in sentences]
    mean_len = _mean(sent_lengths)
    sd_len = _stdev(sent_lengths)
    cv = sd_len / mean_len if mean_len else 0.0

    # Fragments and sentence-initial conjunctions (human texture signals).
    fragments = [i for i, s in enumerate(sentences) if len(words(s)) <= 4]
    init_conj = []
    openers = []
    for s in sentences:
        sw = words(s)
        first = sw[0].lower() if sw else ""
        openers.append(first)
        if first in _SENT_STARTERS:
            init_conj.append(first)

    unique_openers = len(set(openers))
    opener_diversity = unique_openers / n_sentences if n_sentences else 0.0
    opener_entropy = _entropy(openers)

    # Connective density.
    connective_count = 0
    for _, pat in _CONNECTIVE_PATTERNS:
        connective_count += len(pat.findall(lower))
    connective_density = 100.0 * connective_count / n_words

    # Contractions.
    contractions = _CONTRACTION_RE.findall(text)
    contraction_count = len(contractions)
    contraction_rate = contraction_count / n_sentences if n_sentences else 0.0

    # AI-tell phrases (longest-match-wins so overlapping phrases count once).
    sent_lowers = [s.lower() for s in sentences]
    raw_matches: list[tuple[int, int, str, float]] = []
    for phrase, weight, pat in _AI_TELL_PATTERNS:
        for mm in pat.finditer(lower):
            raw_matches.append((mm.start(), mm.end(), phrase, weight))
    raw_matches.sort(key=lambda t: (-(t[1] - t[0]), t[0]))
    taken: list[tuple[int, int]] = []
    accepted: list[tuple[str, float]] = []
    for start, end, phrase, weight in raw_matches:
        if any(start < e and end > s for s, e in taken):
            continue
        taken.append((start, end))
        accepted.append((phrase, weight))
    weighted = sum(w for _, w in accepted)
    phrase_counts = Counter(p for p, _ in accepted)
    hits = []
    for phrase, count in phrase_counts.items():
        weight = AI_TELLS[phrase]
        pat = _pattern(phrase)
        idxs = [i for i, sl in enumerate(sent_lowers) if pat.search(sl)]
        hits.append({"phrase": phrase, "count": count, "weight": weight, "sentences": idxs})
    hits.sort(key=lambda h: (-h["weight"] * h["count"], h["phrase"]))

    # Lexical diversity / repetition.
    alpha_tokens = [w.lower() for w in w_tokens if any(c.isalpha() for c in w)]
    n_alpha = len(alpha_tokens)
    unique_alpha = len(set(alpha_tokens))
    ttr = unique_alpha / n_alpha if n_alpha else 0.0
    herdan = math.log(unique_alpha) / math.log(n_alpha) if n_alpha > 1 else 0.0
    if n_alpha >= 3:
        trigrams = list(zip(alpha_tokens, alpha_tokens[1:], alpha_tokens[2:]))
        trigram_distinctness = len(set(trigrams)) / len(trigrams)
    else:
        trigram_distinctness = 1.0

    # Punctuation variety.
    punct_counts = {name: len(pat.findall(text)) for name, pat in _PUNCT_TYPES}
    punct_types = sum(1 for c in punct_counts.values() if c > 0)

    # Person + passive + colloquial.
    lower_tokens = [w.lower() for w in w_tokens]
    first_person_rate = sum(1 for w in lower_tokens if w in _FIRST_PERSON) / n_words
    second_person_rate = sum(1 for w in lower_tokens if w in _SECOND_PERSON) / n_words
    passive_count = len(_PASSIVE_RE.findall(text))
    passive_rate = passive_count / n_sentences if n_sentences else 0.0
    colloquial_count = 0
    for _, pat in _COLLOQUIAL_PATTERNS:
        colloquial_count += len(pat.findall(lower))
    colloquial_rate = 100.0 * colloquial_count / n_words

    # Paragraph variety (sentences per paragraph).
    if n_paragraphs >= 2:
        para_sent_counts = [max(1, len(split_sentences(p))) for p in paragraphs]
        para_cv = _stdev(para_sent_counts) / _mean(para_sent_counts)
    else:
        para_cv = 0.0

    return {
        "n_words": n_words,
        "n_sentences": n_sentences,
        "n_paragraphs": n_paragraphs,
        "n_chars": len(text),
        "mean_sentence_length": round(mean_len, 2),
        "stdev_sentence_length": round(sd_len, 2),
        "median_sentence_length": round(_median(sent_lengths), 2),
        "min_sentence_length": min(sent_lengths),
        "max_sentence_length": max(sent_lengths),
        "burstiness": round(cv, 4),
        "fragment_count": len(fragments),
        "fragment_rate": round(len(fragments) / n_sentences, 4),
        "initial_conjunction_count": len(init_conj),
        "initial_conjunction_rate": round(len(init_conj) / n_sentences, 4),
        "opener_diversity": round(opener_diversity, 4),
        "opener_entropy": round(opener_entropy, 3),
        "connective_count": connective_count,
        "connective_density": round(connective_density, 3),
        "contraction_count": contraction_count,
        "contraction_rate": round(contraction_rate, 4),
        "ai_tell_hits": hits,
        "ai_tell_weighted": round(weighted, 2),
        "trigram_distinctness": round(trigram_distinctness, 4),
        "type_token_ratio": round(ttr, 4),
        "lexical_diversity": round(herdan, 4),
        "flesch_reading_ease": round(flesch_reading_ease(text), 1),
        "punct_counts": punct_counts,
        "punct_types": punct_types,
        "first_person_rate": round(first_person_rate, 4),
        "second_person_rate": round(second_person_rate, 4),
        "passive_count": passive_count,
        "passive_rate": round(passive_rate, 4),
        "colloquial_count": colloquial_count,
        "colloquial_rate": round(colloquial_rate, 3),
        "paragraph_variety": round(para_cv, 4),
        "sentence_lengths": sent_lengths,
        "opener_words": openers,
    }
