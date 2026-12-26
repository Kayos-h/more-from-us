"""QA gate for a candidate rewrite: meaning similarity, facts, length."""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass

from ..analyzer.metrics import content_words
from ..core.text import word_count
from .factlock import Facts, extract_facts, fact_penalty, missing_facts

_EMBEDDER = None
_EMBED_TRIED = False


def _get_embedder():
    global _EMBEDDER, _EMBED_TRIED
    if _EMBED_TRIED:
        return _EMBEDDER
    _EMBED_TRIED = True
    if os.environ.get("VERITAS_USE_EMBEDDINGS", "1") == "0":
        return None
    try:
        from sentence_transformers import SentenceTransformer

        name = os.environ.get("VERITAS_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        _EMBEDDER = SentenceTransformer(name)
    except Exception:
        _EMBEDDER = None
    return _EMBEDDER


def _content_cosine(a: str, b: str) -> float:
    ca = Counter(content_words(a))
    cb = Counter(content_words(b))
    if not ca or not cb:
        return 0.0
    num = sum(ca[k] * cb[k] for k in ca.keys() & cb.keys())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return num / (na * nb) if na and nb else 0.0


def meaning_similarity(a: str, b: str) -> float:
    """Embedding cosine when sentence-transformers is installed, else content-word cosine."""
    emb = _get_embedder()
    if emb is not None:
        try:
            vecs = emb.encode([a, b], normalize_embeddings=True)
            return max(0.0, min(1.0, float(sum(float(x) * float(y) for x, y in zip(vecs[0], vecs[1])))))
        except Exception:
            pass
    return round(_content_cosine(a, b), 4)


@dataclass
class QAReport:
    ok: bool
    missing: list[dict]
    similarity: float
    length_ratio: float
    issues: list[str]
    penalty: float

    def to_dict(self) -> dict:
        return asdict(self)


def check_qa(
    original: str,
    rewritten: str,
    facts: Facts | None = None,
    sim_floor: float = 0.40,
) -> QAReport:
    facts = facts if facts is not None else extract_facts(original)
    rewritten = (rewritten or "").strip()
    missing = missing_facts(facts, rewritten) if rewritten else []
    sim = meaning_similarity(original, rewritten) if rewritten else 0.0
    owc = max(1, word_count(original))
    rwc = word_count(rewritten)
    ratio = round(rwc / owc, 3)
    issues: list[str] = []
    penalty = fact_penalty(missing)
    if not rewritten:
        issues.append("empty rewrite")
        return QAReport(False, [], 0.0, 0.0, issues, -60.0)
    if missing:
        issues.append("missing facts: " + ", ".join(m["item"] for m in missing[:6]))
    if sim < sim_floor:
        issues.append(f"low meaning similarity ({sim:.2f})")
        penalty -= 25.0
    if not (0.80 <= ratio <= 1.25):
        issues.append(f"length ratio {ratio:.2f} outside 0.80-1.25")
        penalty -= 40.0 if (ratio < 0.60 or ratio > 1.50) else 10.0
    ok = not missing and sim >= sim_floor and 0.80 <= ratio <= 1.25
    return QAReport(
        ok=ok,
        missing=missing,
        similarity=round(sim, 4),
        length_ratio=ratio,
        issues=issues,
        penalty=round(max(penalty, -60.0), 1),
    )
