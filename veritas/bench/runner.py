"""Benchmark harness: detector metrics + humanizer scoreboard on JSONL datasets.

Dataset row schema (one JSON object per line):
    {"id": "...", "text": "...", "label": "ai" | "human", "source": "...", "register": "..."}
"""
from __future__ import annotations

import json
from pathlib import Path

from ..detector import Detector
from ..humanizer import Humanizer, check_qa, extract_facts, missing_facts


def load_dataset(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}:{line_no}: invalid JSON ({e})") from e
            if "text" not in obj or "label" not in obj:
                raise ValueError(f"{p}:{line_no}: row needs 'text' and 'label'")
            label = str(obj["label"]).lower().strip()
            if label not in ("ai", "human"):
                raise ValueError(f"{p}:{line_no}: label must be 'ai' or 'human'")
            obj["label"] = label
            obj.setdefault("id", f"row-{line_no}")
            obj.setdefault("source", "unknown")
            obj.setdefault("register", "unknown")
            rows.append(obj)
    if not rows:
        raise ValueError(f"{p}: dataset is empty")
    return rows


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _round(x, nd: int = 4):
    return None if x is None else round(float(x), nd)


def auroc(y_true: list[int], y_score: list[float]) -> float | None:
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def tpr_at_fpr(y_true: list[int], y_score: list[float], target_fpr: float = 0.01) -> float | None:
    """Max TPR among thresholds whose FPR is <= target_fpr."""
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    best = 0.0
    for thr in sorted(set(y_score), reverse=True):
        tpr = sum(1 for p in pos if p >= thr) / len(pos)
        fpr = sum(1 for n in neg if n >= thr) / len(neg)
        if fpr <= target_fpr and tpr > best:
            best = tpr
    return best


def accuracy_at(y_true: list[int], y_score: list[float], threshold: float = 0.5) -> float | None:
    if not y_true:
        return None
    correct = sum(1 for y, s in zip(y_true, y_score) if (1 if s >= threshold else 0) == y)
    return correct / len(y_true)


def evaluate_detector(rows: list[dict], detector: Detector | None = None) -> dict:
    detector = detector or Detector()
    per_row: list[dict] = []
    y_true: list[int] = []
    scores: list[float] = []
    for r in rows:
        res = detector.detect(r["text"])
        per_row.append({
            "id": r.get("id"),
            "label": r["label"],
            "source": r.get("source"),
            "register": r.get("register"),
            "ai_probability": res.ai_probability,
            "verdict": res.verdict,
        })
        y_true.append(1 if r["label"] == "ai" else 0)
        scores.append(res.ai_probability)
    ai_scores = [s for y, s in zip(y_true, scores) if y == 1]
    human_scores = [s for y, s in zip(y_true, scores) if y == 0]
    return {
        "n": len(rows),
        "n_ai": len(ai_scores),
        "n_human": len(human_scores),
        "auroc": _round(auroc(y_true, scores)),
        "tpr_at_fpr_1pct": _round(tpr_at_fpr(y_true, scores, 0.01)),
        "tpr_at_fpr_5pct": _round(tpr_at_fpr(y_true, scores, 0.05)),
        "accuracy_at_0.5": _round(accuracy_at(y_true, scores, 0.5)),
        "mean_ai_score": _round(_mean(ai_scores)),
        "mean_human_score": _round(_mean(human_scores)),
        "rows": per_row,
    }


def evaluate_humanizer(
    rows: list[dict],
    humanizer: Humanizer,
    detector: Detector | None = None,
    limit: int | None = None,
) -> dict:
    detector = detector or Detector()
    ai_rows = [r for r in rows if r["label"] == "ai"]
    if limit is not None:
        ai_rows = ai_rows[:limit]
    per_doc: list[dict] = []
    for r in ai_rows:
        text = r["text"]
        res = humanizer.humanize(text)
        det_before = detector.detect(text)
        det_after = detector.detect(res.text)
        facts = extract_facts(text)
        miss = missing_facts(facts, res.text)
        qa = check_qa(text, res.text, facts)
        per_doc.append({
            "id": r.get("id"),
            "register": r.get("register"),
            "score_before": res.before.score,
            "score_after": res.after.score,
            "detector_before": det_before.ai_probability,
            "detector_after": det_after.ai_probability,
            "passed_detector": det_after.verdict == "human",
            "similarity": qa.similarity,
            "length_ratio": qa.length_ratio,
            "missing_facts": len(miss),
            "meaning_ok": qa.similarity >= 0.40 and 0.80 <= qa.length_ratio <= 1.25,
            "iterations": res.iterations,
            "candidates_scored": res.candidates_scored,
        })
    n = len(per_doc)

    def frac(key: str) -> float | None:
        return round(sum(1 for d in per_doc if d[key]) / n, 4) if n else None

    return {
        "n": n,
        "mean_score_before": _round(_mean([d["score_before"] for d in per_doc]), 2),
        "mean_score_after": _round(_mean([d["score_after"] for d in per_doc]), 2),
        "mean_score_gain": _round(_mean([d["score_after"] - d["score_before"] for d in per_doc]), 2),
        "pass_rate_detector": frac("passed_detector"),
        "mean_detector_risk_before": _round(_mean([d["detector_before"] for d in per_doc])),
        "mean_detector_risk_after": _round(_mean([d["detector_after"] for d in per_doc])),
        "mean_similarity": _round(_mean([d["similarity"] for d in per_doc])),
        "meaning_ok_rate": frac("meaning_ok"),
        "fact_preservation_rate": (
            round(sum(1 for d in per_doc if d["missing_facts"] == 0) / n, 4) if n else None
        ),
        "mean_iterations": _round(_mean([d["iterations"] for d in per_doc]), 2),
        "per_doc": per_doc,
    }


def run_bench(
    data_path: str | Path,
    *,
    humanizer: Humanizer | None = None,
    limit: int | None = None,
    out: str | Path | None = None,
    detector: Detector | None = None,
) -> dict:
    rows = load_dataset(data_path)
    det = detector or Detector()
    report: dict = {
        "dataset": str(data_path),
        "detector": evaluate_detector(rows, det),
    }
    if humanizer is not None:
        report["humanizer"] = evaluate_humanizer(rows, humanizer, detector=det, limit=limit)
    if out:
        Path(out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
