"""Fact extraction and preservation checks.

Protects things a rewrite must never change: numbers, URLs, emails, citations,
quotes, and proper-noun entities. Entities are a best-effort regex heuristic
(no NLP dependency) and intentionally conservative: single capitalized words
are only kept when they look distinctive (all-caps acronyms, internal caps or
digits), so ordinary sentence-starting words are not treated as facts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..analyzer.lexicon import ENTITY_STOPWORDS
from ..core.text import normalize_ws

_URL_RE = re.compile(r"https?://[^\s<>\)\]]+|www\.[^\s<>\)\]]+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_CITATION_RE = re.compile(
    r"\[\d+(?:\s*[,\u2013\-]\s*\d+)*\]|\([A-Z][A-Za-z.\-]+(?:\s+et al\.?)?,?\s+\d{4}[a-z]?\)"
)
_QUOTE_RE = re.compile(r'"[^"\n]{2,}"|\u201c[^\u201d\n]{2,}\u201d')
_NUMBER_RE = re.compile(
    r"(?<![\w.])(?:[$€£]\s?)?\d+(?:,\d{3})*(?:\.\d+)?(?:\s?(?:%|percent|million|billion|thousand|trillion|bn|k\b))?(?![\w])",
    re.I,
)
_ENTITY_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9]*(?:[.\-&'\u2019][A-Za-z0-9]+)*"
    r"(?:\s+[A-Z][A-Za-z0-9]*(?:[.\-&'\u2019][A-Za-z0-9]+)*){0,3}"
)


def _unique(seq) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


@dataclass
class Facts:
    numbers: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    quotes: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "numbers": self.numbers,
            "urls": self.urls,
            "emails": self.emails,
            "citations": self.citations,
            "quotes": self.quotes,
            "entities": self.entities,
        }

    def prompt_items(self, limit: int = 24) -> list[str]:
        items: list[str] = []
        for kind in ("numbers", "urls", "emails", "citations", "quotes"):
            items.extend(getattr(self, kind))
        items.extend(self.entities)
        return _unique(items)[:limit]

    def is_empty(self) -> bool:
        return not any(
            (self.numbers, self.urls, self.emails, self.citations, self.quotes, self.entities)
        )


def _extract_entities(text: str) -> list[str]:
    out: list[str] = []
    for m in _ENTITY_RE.finditer(text):
        toks = m.group(0).split()
        while toks and toks[0] in ENTITY_STOPWORDS:
            toks.pop(0)
        while toks and toks[-1] in ENTITY_STOPWORDS:
            toks.pop()
        if not toks:
            continue
        if len(toks) == 1:
            t = toks[0]
            distinctive = (
                (t.isupper() and len(t) >= 2)
                or bool(re.search(r"[a-z][A-Z]", t))
                or bool(re.search(r"\d", t))
            )
            if not distinctive:
                continue
        out.append(" ".join(toks))
    return _unique(out)


def extract_facts(text: str) -> Facts:
    t = normalize_ws(text)
    numbers = _unique(normalize_ws(m.group(0)).strip() for m in _NUMBER_RE.finditer(t))
    urls = _unique(m.group(0).rstrip(".,;:") for m in _URL_RE.finditer(t))
    emails = _unique(_EMAIL_RE.findall(t))
    citations = _unique(normalize_ws(m.group(0)) for m in _CITATION_RE.finditer(t))
    quotes = _unique(m.group(0) for m in _QUOTE_RE.finditer(t))
    entities = _extract_entities(t)
    return Facts(
        numbers=numbers,
        urls=urls,
        emails=emails,
        citations=citations,
        quotes=quotes,
        entities=entities,
    )


def missing_facts(facts: Facts, rewritten: str) -> list[dict]:
    """Return [{'kind', 'item'}] for each protected item absent from the rewrite."""
    hay = normalize_ws(rewritten)
    hay_lower = hay.lower()
    out: list[dict] = []
    for kind in ("numbers", "urls", "emails", "citations", "quotes"):
        for item in getattr(facts, kind):
            key = normalize_ws(item)
            # token-boundary match: "12" must not count as preserved inside "120" / "2012"
            if not re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", hay, re.I):
                out.append({"kind": kind, "item": item})
    for ent in facts.entities:
        key = normalize_ws(ent)
        if not re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", hay):
            out.append({"kind": "entities", "item": ent})
    return out


def fact_penalty(missing: list[dict]) -> float:
    """Score penalty for dropped facts (capped at -60)."""
    penalty = 0.0
    entity_count = 0
    for m in missing:
        if m["kind"] == "entities":
            if entity_count < 8:
                penalty -= 8.0
                entity_count += 1
        else:
            penalty -= 25.0
    return round(max(penalty, -60.0), 1)
