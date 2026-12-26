"""Detector v1: calibrated blend of stylometric, classifier and perplexity signals."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from ..analyzer import Analysis, analyze
from ..analyzer import perplexity as ppl_mod
from ..analyzer.lexicon import AI_TELLS
from ..core.text import split_sentences, words
from . import classifier as clf_mod

CALIBRATION_PATH = Path(__file__).with_name("calibration.json")

_TELL_PATTERNS = [
    (p, w, re.compile(r"(?<!\w)" + re.escape(p) + r"(?!\w)", re.I))
    for p, w in AI_TELLS.items()
]
_CONNECTIVE_OPENERS = (
    "furthermore", "moreover", "additionally", "consequently", "therefore",
    "in conclusion", "in summary", "ultimately", "overall", "notably",
    "firstly", "secondly", "lastly", "in addition",
)
_CONTRACTION_RE = re.compile(
    r"\b\w+['\u2019](?:t|re|ve|ll|d|m)\b|"
    r"\b(?:it|that|there|he|she|what|who|here|where|how|let)['\u2019]s\b",
    re.I,
)
_STARTERS = {"and", "but", "so", "or", "yet", "plus", "because"}


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class SentenceScore:
    index: int
    text: str
    risk: float
    reasons: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectionResult:
    ai_probability: float
    verdict: str  # "human" | "mixed" | "ai"
    signals: dict[str, float | None]
    sentence_scores: list[SentenceScore]
    reasons: list[str]

    def to_dict(self) -> dict:
        return {
            "ai_probability": self.ai_probability,
            "verdict": self.verdict,
            "signals": self.signals,
            "sentence_scores": [s.to_dict() for s in self.sentence_scores],
            "reasons": self.reasons,
        }


def sentence_risk(sentence: str, mean_len: float = 0.0) -> tuple[float, list[str]]:
    """Heuristic per-sentence AI risk in [0, 1] with short explanations."""
    risk = 0.30
    reasons: list[str] = []
    low = sentence.lower()
    tell_weight = sum(w for _, w, pat in _TELL_PATTERNS if pat.search(low))
    if tell_weight:
        risk += min(0.25, 0.10 * tell_weight)
        reasons.append("AI-favorite phrasing")
    sw = words(sentence)
    n = len(sw)
    first = sw[0].lower() if sw else ""
    if any(low.startswith(c) for c in _CONNECTIVE_OPENERS):
        risk += 0.12
        reasons.append("opens with a formal connector")
    if mean_len and 0.8 * mean_len <= n <= 1.2 * mean_len:
        risk += 0.08
        reasons.append("length close to the average")
    if _CONTRACTION_RE.search(sentence):
        risk -= 0.15
        reasons.append("uses a contraction")
    elif n > 10:
        risk += 0.08
        reasons.append("long sentence with no contractions")
    if n <= 4:
        risk -= 0.10
        reasons.append("short fragment")
    if first in _STARTERS:
        risk -= 0.08
        reasons.append(f"starts with '{first}'")
    return round(_clamp(risk, 0.02, 0.98), 3), reasons


class Detector:
    """v1 ensemble. Weights are a sensible prior; refit with `bench` later."""

    SIGNAL_WEIGHTS = {"stylometric": 0.45, "classifier": 0.35, "perplexity": 0.20}

    def __init__(
        self,
        use_classifier: bool | str = "auto",
        use_perplexity: bool | str = "auto",
        threshold_ai: float = 0.65,
        threshold_human: float = 0.35,
        calibration: dict | None = None,
    ) -> None:
        self.use_classifier = clf_mod.available() if use_classifier == "auto" else bool(use_classifier)
        self.use_perplexity = ppl_mod.available() if use_perplexity == "auto" else bool(use_perplexity)
        self.threshold_ai = threshold_ai
        self.threshold_human = threshold_human
        if calibration is not None:
            self.calibration = calibration
        else:
            try:
                self.calibration = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
            except Exception:
                self.calibration = None

    def _calibrated(self, signals: dict) -> float | None:
        """Logistic blend fitted by training/calibrate_ensemble.py (None if unavailable)."""
        cal = self.calibration
        if not cal or signals.get("classifier") is None:
            return None
        w = cal.get("weights", {})
        logit = (
            float(cal.get("intercept", 0.0))
            + float(w.get("stylometric", 0.0)) * float(signals.get("stylometric") or 0.0)
            + float(w.get("classifier", 0.0)) * float(signals.get("classifier") or 0.0)
            + float(w.get("perplexity", 0.0)) * float(signals.get("perplexity") or 0.0)
        )
        logit = max(-60.0, min(60.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def detect(self, text: str, analysis: Analysis | None = None) -> DetectionResult:
        a = analysis if analysis is not None else analyze(text)
        # Stylometric risk: 1 = AI-like (score 20), 0 = human-like (score 70+).
        stylometric = _clamp((70.0 - a.score) / 50.0)
        signals: dict[str, float | None] = {
            "stylometric": round(stylometric, 4),
            "classifier": None,
            "perplexity": None,
        }
        if self.use_classifier:
            c = clf_mod.classify_text(text)
            if c is not None:
                signals["classifier"] = c["ai_probability"]
        if self.use_perplexity:
            p = ppl_mod.compute_perplexity(text)
            if p is not None:
                signals["perplexity"] = p["perplexity_risk"]

        calibrated = self._calibrated(signals)
        if calibrated is not None:
            prob = calibrated
        else:
            num = den = 0.0
            for name, weight in self.SIGNAL_WEIGHTS.items():
                val = signals[name]
                if val is not None:
                    num += weight * val
                    den += weight
            prob = _clamp(num / den) if den else stylometric
        prob = round(_clamp(prob), 4)
        if prob >= self.threshold_ai:
            verdict = "ai"
        elif prob <= self.threshold_human:
            verdict = "human"
        else:
            verdict = "mixed"

        sentences = split_sentences(text)
        mean_len = a.metrics.get("mean_sentence_length", 0.0)
        s_scores: list[SentenceScore] = []
        for i, s in enumerate(sentences):
            r, why = sentence_risk(s, mean_len)
            s_scores.append(SentenceScore(index=i, text=s, risk=r, reasons=why))

        reasons = [d.message for d in a.defects[:4]]
        if not reasons:
            reasons = ["No strong AI signals found."]
        return DetectionResult(
            ai_probability=prob,
            verdict=verdict,
            signals=signals,
            sentence_scores=s_scores,
            reasons=reasons,
        )

    def risk(self, text: str) -> float:
        return self.detect(text).ai_probability
