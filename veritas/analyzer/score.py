"""Humanity Score, voice inference and prioritized defect list."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .metrics import analyze_metrics
from .perplexity import compute_perplexity

VOICE_NAMES = ("casual_student", "professional_blog", "academic_clean")

# Targets per register. contraction = contractions per sentence;
# texture = fragments + sentence-initial And/But/So + colloquial marker blend;
# connectives_good / connectives_bad = per-100-word thresholds.
VOICE_TARGETS: dict[str, dict[str, float]] = {
    "casual_student": {
        "contraction": 0.45, "texture": 0.08,
        "connectives_good": 0.35, "connectives_bad": 1.2, "opener_min": 0.70,
    },
    "professional_blog": {
        "contraction": 0.30, "texture": 0.06,
        "connectives_good": 0.50, "connectives_bad": 1.3, "opener_min": 0.74,
    },
    "academic_clean": {
        "contraction": 0.10, "texture": 0.04,
        "connectives_good": 0.80, "connectives_bad": 1.6, "opener_min": 0.78,
    },
}

WEIGHTS: dict[str, float] = {
    "burstiness": 0.20,
    "ai_tells": 0.22,
    "opener": 0.12,
    "connectives": 0.10,
    "texture": 0.10,
    "contraction": 0.08,
    "trigram": 0.06,
    "punct": 0.06,
    "paragraph": 0.06,
}

_ACADEMIC_RE = re.compile(
    r"\b(?:et al|hypothesis|hypotheses|methodology|literature review|participants|"
    r"empirical|statistical|statistically|significant|findings|theoretical|framework|"
    r"dataset|data set|results indicate|study|studies|experiment|experiments|"
    r"analysis|analyses|variable|variables|correlation|sample size)\b",
    re.I,
)


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _scale(x: float, lo: float, hi: float) -> float:
    return 100.0 * _clamp((x - lo) / (hi - lo))


@dataclass
class Defect:
    code: str
    severity: str  # "high" | "medium" | "low"
    message: str
    hint: str
    sentence: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Analysis:
    text: str
    voice: str
    score: float
    label: str
    subscores: dict[str, float]
    metrics: dict
    defects: list[Defect] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "voice": self.voice,
            "score": self.score,
            "label": self.label,
            "subscores": self.subscores,
            "metrics": self.metrics,
            "defects": [d.to_dict() for d in self.defects],
        }


def label_for(score: float) -> str:
    if score >= 80:
        return "Reads human-like"
    if score >= 65:
        return "Mostly human-like"
    if score >= 45:
        return "Mixed signals"
    return "Strongly AI-like"


def infer_voice(text: str, metrics: dict | None = None) -> str:
    m = metrics if metrics is not None else analyze_metrics(text)
    academic_hits = len(_ACADEMIC_RE.findall(text))
    if academic_hits >= 3 and m["contraction_rate"] < 0.12:
        return "academic_clean"
    if (
        m["contraction_rate"] >= 0.12
        or m["colloquial_count"] >= 1
        or m["first_person_rate"] >= 0.015
        or m["second_person_rate"] >= 0.015
    ):
        return "casual_student"
    return "professional_blog"


def _subscores(m: dict, targets: dict[str, float]) -> dict[str, float]:
    n_sent = m["n_sentences"]
    n_words = m["n_words"]

    if n_sent >= 4:
        burstiness = _scale(m["burstiness"], 0.20, 0.45)
    else:
        burstiness = 70.0

    ai_tells = _clamp(100.0 - 18.0 * m["ai_tell_weighted"], 0.0, 100.0)
    opener = _scale(m["opener_diversity"], 0.50, 0.85) if n_sent >= 4 else 70.0

    good = targets["connectives_good"]
    bad = targets["connectives_bad"]
    connectives = 100.0 * _clamp((bad - m["connective_density"]) / (bad - good))

    texture_raw = (
        m["fragment_rate"]
        + m["initial_conjunction_rate"]
        + min(m["colloquial_rate"], 1.5) / 15.0
    )
    texture = _scale(texture_raw, 0.0, targets["texture"])

    contraction = _scale(m["contraction_rate"], 0.0, targets["contraction"])
    trigram = _scale(m["trigram_distinctness"], 0.80, 0.96) if n_words >= 30 else 70.0
    punct = _scale(float(m["punct_types"]), 0.0, 3.0) if n_words >= 30 else 70.0
    paragraph = _scale(m["paragraph_variety"], 0.05, 0.35) if m["n_paragraphs"] >= 3 else 65.0

    return {
        "burstiness": round(burstiness, 1),
        "ai_tells": round(ai_tells, 1),
        "opener": round(opener, 1),
        "connectives": round(connectives, 1),
        "texture": round(texture, 1),
        "contraction": round(contraction, 1),
        "trigram": round(trigram, 1),
        "punct": round(punct, 1),
        "paragraph": round(paragraph, 1),
    }


def _defects(m: dict, subs: dict[str, float], targets: dict[str, float]) -> list[Defect]:
    out: list[Defect] = []
    n_sent = m["n_sentences"]
    n_words = m["n_words"]

    hits = m["ai_tell_hits"]
    if hits and subs["ai_tells"] < 60:
        top = []
        for h in hits[:5]:
            where = f" (sentence {h['sentences'][0] + 1})" if h["sentences"] else ""
            top.append(f"'{h['phrase']}'{where}")
        sev = "high" if subs["ai_tells"] < 35 else "medium"
        out.append(Defect(
            "AI_TELLS", sev,
            "AI-favorite phrasing found: " + ", ".join(top),
            "Replace with plainer wording or cut the phrase entirely.",
            hits[0]["sentences"][0] if hits[0]["sentences"] else None,
        ))

    if n_sent >= 4 and subs["burstiness"] < 55:
        cv = m["burstiness"]
        sev = "high" if cv < 0.28 else "medium"
        out.append(Defect(
            "BURSTINESS", sev,
            f"Sentence lengths are too uniform (variation {cv:.2f}; target 0.40+).",
            "Mix very short sentences (3-8 words) with longer ones (20+ words).",
        ))

    if n_sent >= 4 and subs["opener"] < 55:
        sev = "high" if subs["opener"] < 30 else "medium"
        out.append(Defect(
            "OPENERS", sev,
            f"Sentence openers repeat too much ({m['opener_diversity']:.0%} unique; target 75%+).",
            "Start sentences with different words; avoid consecutive sentences starting the same way.",
        ))

    good = targets["connectives_good"]
    if subs["connectives"] < 60:
        sev = "high" if m["connective_density"] > targets["connectives_bad"] else "medium"
        out.append(Defect(
            "CONNECTIVES", sev,
            f"Formal connectives are too dense ({m['connective_density']:.1f} per 100 words; target <= {good:.1f}).",
            "Keep at most one formal connector; use plain transitions or none.",
        ))

    if subs["contraction"] < 55:
        out.append(Defect(
            "CONTRACTIONS", "medium",
            f"Only {m['contraction_count']} contraction(s) in {n_sent} sentence(s) "
            f"(target ~{targets['contraction']:.1f} per sentence).",
            "Use natural contractions (don't, it's, we're) where they fit.",
        ))

    if subs["texture"] < 55:
        out.append(Defect(
            "TEXTURE", "medium",
            "Reads too polished: no fragments, sentence-initial And/But/So, or colloquial markers.",
            "Allow human texture: a short fragment, a sentence starting with But/So, or a casual aside.",
        ))

    if n_words >= 30 and subs["trigram"] < 50:
        out.append(Defect(
            "TRIGRAM", "low",
            f"Repetitive phrasing (trigram distinctness {m['trigram_distinctness']:.2f}; target 0.90+).",
            "Rephrase repeated word sequences.",
        ))

    if n_words >= 30 and subs["punct"] < 50:
        out.append(Defect(
            "PUNCTUATION", "low",
            f"Narrow punctuation range ({m['punct_types']} type(s) used).",
            "Add an em dash, a question, a colon, or a semicolon where natural.",
        ))

    if m["n_paragraphs"] >= 3 and subs["paragraph"] < 50:
        out.append(Defect(
            "PARAGRAPH", "low",
            "Paragraphs are too uniform in length.",
            "Let some paragraphs be one sentence and others longer.",
        ))

    rank = {"high": 0, "medium": 1, "low": 2}
    out.sort(key=lambda d: rank[d.severity])
    return out


def analyze(text: str, voice: str = "auto", include_perplexity: bool = False) -> Analysis:
    if not text or not text.strip():
        raise ValueError("text is empty")
    m = analyze_metrics(text)
    resolved = infer_voice(text, m) if voice == "auto" else voice
    if resolved not in VOICE_TARGETS:
        raise ValueError(f"unknown voice '{voice}'; choose from {', '.join(VOICE_NAMES)} or 'auto'")
    targets = VOICE_TARGETS[resolved]
    subs = _subscores(m, targets)
    score = round(sum(WEIGHTS[k] * subs[k] for k in WEIGHTS), 1)
    defects = _defects(m, subs, targets)
    if include_perplexity:
        ppl = compute_perplexity(text)
        if ppl is not None:
            m["perplexity"] = ppl
    return Analysis(
        text=text,
        voice=resolved,
        score=score,
        label=label_for(score),
        subscores=subs,
        metrics=m,
        defects=defects,
    )
