"""Humanizer pipeline: analyze -> rewrite candidates -> rank -> fact repair -> refine."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..analyzer import Analysis, analyze
from ..core.text import join_blocks, split_blocks, word_count
from .factlock import extract_facts
from .personas import VOICES, VoiceProfile, get_voice
from .prompts import build_rewrite_messages
from .qa import check_qa

_REWRITE_KEYS = {"min_similarity": 0.35}


def clean_output(raw: str) -> str:
    """Strip code fences, preambles and wrapping quotes from model output."""
    if not raw:
        return ""
    t = raw.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*\n?", "", t)
    t = re.sub(r"\n?```$", "", t).strip()
    lines = t.split("\n")
    while lines and re.match(
        r"^(here('s| is)|sure[,!.]?\s+here|rewritten|output:)", lines[0].strip(), re.I
    ):
        lines.pop(0)
        while lines and not lines[0].strip():
            lines.pop(0)
    t = "\n".join(lines).strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        inner = t[1:-1]
        if t[0] not in inner:
            t = inner.strip()
    return t


def is_protected_block(block: str) -> bool:
    """Blocks we never send to the rewriter (headings, lists, code, tiny lines)."""
    b = block.strip()
    if not b:
        return True
    if b.startswith(("#", ">", "|", "```", "- ", "* ", "• ")):
        return True
    if re.match(r"^\d+[.)]\s", b):
        return True
    if "." not in b and b.endswith(":"):
        return True
    if word_count(b) < 10:
        return True
    return False


@dataclass
class HumanizeResult:
    original: str
    text: str
    before: Analysis
    after: Analysis
    voice: str
    provider: str
    iterations: int = 0
    candidates_scored: int = 0
    log: list[str] = field(default_factory=list)
    detector_before: float | None = None
    detector_after: float | None = None

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "voice": self.voice,
            "provider": self.provider,
            "iterations": self.iterations,
            "candidates_scored": self.candidates_scored,
            "log": self.log,
            "detector_before": self.detector_before,
            "detector_after": self.detector_after,
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
        }


class Humanizer:
    """Hybrid humanizer: analyzer-driven rewriting with generate-and-rank + QA.

    When a `detector` is supplied it also runs a detector-in-the-loop pass:
    after the score-driven refinement, any paragraph the detector still flags
    is rewritten with its flagged sentences called out (sentence-level surgery)
    and kept only if the detector's risk drops.
    """

    def __init__(
        self,
        provider,
        voice: str = "auto",
        candidates: int = 2,
        max_iterations: int = 2,
        target_score: float = 72.0,
        temperature: float = 0.95,
        repair: bool = True,
        max_paragraphs_per_round: int = 2,
        detector=None,
        risk_threshold: float = 0.35,
        max_surgery_rounds: int = 2,
        max_surgery_paragraphs: int = 2,
    ) -> None:
        if voice != "auto" and voice not in VOICES:
            raise ValueError(f"unknown voice '{voice}'")
        self.provider = provider
        self.voice = voice
        self.candidates = max(1, int(candidates))
        self.max_iterations = max(0, int(max_iterations))
        self.target_score = float(target_score)
        self.temperature = float(temperature)
        self.repair = bool(repair)
        self.max_paragraphs_per_round = max(1, int(max_paragraphs_per_round))
        self.detector = detector
        self.risk_threshold = float(risk_threshold)
        self.max_surgery_rounds = max(0, int(max_surgery_rounds))
        self.max_surgery_paragraphs = max(1, int(max_surgery_paragraphs))

    # -- public API -------------------------------------------------------
    def humanize(self, text: str) -> HumanizeResult:
        if not text or not text.strip():
            raise ValueError("text is empty")
        before = analyze(text)
        voice_name = before.voice if self.voice == "auto" else self.voice
        profile = get_voice(voice_name)
        blocks = split_blocks(text)
        current = list(blocks)
        log: list[str] = []
        scored = 0
        detector_before = (
            self.detector.detect(text).ai_probability if self.detector is not None else None
        )

        for i, block in enumerate(current):
            if is_protected_block(block):
                continue
            out, n = self._rewrite_block(block, profile, log)
            scored += n
            if out is not None:
                current[i] = out

        joined = join_blocks(current, text) if current != blocks else text
        after = analyze(joined, voice=voice_name)
        iterations = 0
        while after.score < self.target_score and iterations < self.max_iterations:
            iterations += 1
            block_scores = [
                (analyze(b, voice=voice_name).score, i)
                for i, b in enumerate(current)
                if not is_protected_block(b)
            ]
            block_scores.sort()
            cutoff = max(self.target_score - 12.0, 50.0)
            targets = [i for s, i in block_scores if s < cutoff][: self.max_paragraphs_per_round]
            if not targets:
                break
            improved = False
            for idx in targets:
                old_score = analyze(current[idx], voice=voice_name).score
                new_block, n = self._rewrite_block(
                    current[idx],
                    profile,
                    log,
                    extra_hint=(
                        "This paragraph still reads too AI-like. Push sentence-length variety "
                        "harder, cut any remaining AI phrasing, and keep it natural."
                    ),
                )
                scored += n
                if new_block is not None and analyze(new_block, voice=voice_name).score > old_score + 1.0:
                    current[idx] = new_block
                    improved = True
            joined = join_blocks(current, text) if current != blocks else text
            after = analyze(joined, voice=voice_name)
            if not improved:
                break

        # ---- detector-in-the-loop: sentence-level surgery on flagged paragraphs ----
        if self.detector is not None and self.max_surgery_rounds > 0:
            current_risk = self.detector.detect(joined).ai_probability
            surgery_round = 0
            while current_risk > self.risk_threshold and surgery_round < self.max_surgery_rounds:
                surgery_round += 1
                block_risks = []
                for i, b in enumerate(current):
                    if is_protected_block(b):
                        continue
                    det = self.detector.detect(b)
                    block_risks.append((det.ai_probability, i, det))
                block_risks.sort(key=lambda t: -t[0])
                to_fix = [
                    (i, det) for r, i, det in block_risks if r > self.risk_threshold
                ][: self.max_surgery_paragraphs]
                if not to_fix:
                    break
                improved = False
                for idx, det in to_fix:
                    old_risk = det.ai_probability
                    sents = sorted(det.sentence_scores, key=lambda s: -s.risk)
                    flagged = [s for s in sents if s.risk >= 0.55] or sents[:2]
                    quotes = "; ".join(f'"{s.text[:120]}"' for s in flagged[:3])
                    hint = (
                        f"These sentences still read AI-generated: {quotes}. "
                        "Rewrite the paragraph so they sound natural — vary their length and "
                        "openers, cut formal wording, keep every fact."
                    )
                    new_block, n = self._rewrite_block(current[idx], profile, log, extra_hint=hint)
                    scored += n
                    if new_block is not None:
                        new_risk = self.detector.detect(new_block).ai_probability
                        if new_risk < old_risk - 0.02:
                            current[idx] = new_block
                            improved = True
                            log.append(
                                f"surgery round {surgery_round}: paragraph {idx + 1} "
                                f"risk {old_risk:.2f} -> {new_risk:.2f}"
                            )
                joined = join_blocks(current, text) if current != blocks else text
                after = analyze(joined, voice=voice_name)
                current_risk = self.detector.detect(joined).ai_probability
                if not improved:
                    break

        detector_after = (
            self.detector.detect(joined).ai_probability if self.detector is not None else None
        )
        return HumanizeResult(
            original=text,
            text=joined,
            before=before,
            after=after,
            voice=voice_name,
            provider=getattr(self.provider, "name", "unknown"),
            iterations=iterations,
            candidates_scored=scored,
            log=log,
            detector_before=detector_before,
            detector_after=detector_after,
        )

    # -- internals --------------------------------------------------------
    def _rewrite_block(
        self,
        block: str,
        profile: VoiceProfile,
        log: list[str],
        extra_hint: str | None = None,
    ) -> tuple[str | None, int]:
        facts = extract_facts(block)
        pa = analyze(block, voice=profile.name)
        messages = build_rewrite_messages(
            block, voice=profile, facts=facts, analysis=pa, extra_hint=extra_hint
        )
        # Generous cap: reasoning models (gemini-3.5-flash, gpt-oss-120b) spend
        # tokens on hidden reasoning before emitting the paragraph. max_tokens is
        # only a ceiling, so this costs nothing for models that don't need it.
        max_tokens = max(2000, int(word_count(block) * 6))
        best: tuple[float, float, str, object] | None = None
        scored = 0

        for k in range(self.candidates):
            try:
                raw = self.provider.generate(
                    messages,
                    temperature=min(1.2, self.temperature + 0.05 * k),
                    max_tokens=max_tokens,
                )
            except Exception as e:  # noqa: BLE001 - provider failure is non-fatal
                log.append(f"provider error: {e}")
                break
            out = clean_output(raw)
            if not out:
                log.append("discarded empty candidate")
                continue
            qa = check_qa(block, out, facts)
            ts = analyze(out, voice=profile.name).score
            scored += 1
            cand = (ts + qa.penalty, ts, out, qa)
            if best is None or cand[0] > best[0]:
                best = cand

        if best is None:
            return None, scored

        # Repair call if the best candidate dropped protected facts.
        if best[3].missing and self.repair:
            missing_items = ", ".join(m["item"] for m in best[3].missing[:10])
            repair_msgs = messages + [
                {"role": "assistant", "content": best[2]},
                {
                    "role": "user",
                    "content": (
                        f"Your rewrite lost these exact items: {missing_items}. "
                        "Rewrite the paragraph again from scratch, keeping every one of them "
                        "verbatim while still following the style rules."
                    ),
                },
            ]
            try:
                raw = self.provider.generate(
                    repair_msgs, temperature=self.temperature, max_tokens=max_tokens
                )
                out = clean_output(raw)
                if out:
                    qa = check_qa(block, out, facts)
                    ts = analyze(out, voice=profile.name).score
                    scored += 1
                    cand = (ts + qa.penalty, ts, out, qa)
                    if cand[0] > best[0]:
                        best = cand
            except Exception as e:  # noqa: BLE001
                log.append(f"repair error: {e}")

        _, text_score, out, qa = best
        if qa.similarity < _REWRITE_KEYS["min_similarity"]:
            log.append(f"rejected rewrite (meaning similarity {qa.similarity:.2f})")
            return None, scored
        if qa.missing:
            log.append("rejected rewrite (protected facts missing after repair)")
            return None, scored
        if not (0.70 <= qa.length_ratio <= 1.30):
            log.append(f"rejected rewrite (length ratio {qa.length_ratio:.2f}; likely truncated or padded)")
            return None, scored
        if text_score <= pa.score:
            log.append(f"kept original block (no score gain: {pa.score:.1f} vs {text_score:.1f})")
            return None, scored
        log.append(f"rewrote block: {pa.score:.1f} -> {text_score:.1f}")
        return out, scored
