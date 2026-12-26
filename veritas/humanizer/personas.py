"""Voice profiles (register + style rules for the rewriter)."""
from __future__ import annotations

from dataclasses import dataclass

from ..analyzer.score import VOICE_NAMES, VOICE_TARGETS, infer_voice


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    label: str
    description: str
    contraction_target: float
    contraction_rule: str
    imperfection_rule: str
    connective_max: float
    texture_target: float


VOICES: dict[str, VoiceProfile] = {
    "casual_student": VoiceProfile(
        name="casual_student",
        label="Casual student",
        description=(
            "relaxed, conversational, first-person where natural — like a sharp student "
            "writing to a friend, not a press release"
        ),
        contraction_target=VOICE_TARGETS["casual_student"]["contraction"],
        contraction_rule=(
            "Use natural contractions (don't, it's, we're, you'll) about once per sentence where they fit."
        ),
        imperfection_rule=(
            "Allow human texture: an occasional short sentence fragment, a sentence starting with "
            "And/But/So, or a casual aside — nothing that hurts clarity."
        ),
        connective_max=VOICE_TARGETS["casual_student"]["connectives_good"],
        texture_target=VOICE_TARGETS["casual_student"]["texture"],
    ),
    "professional_blog": VoiceProfile(
        name="professional_blog",
        label="Professional blog",
        description=(
            "clear, confident, plain-spoken — a competent writer for a general audience, "
            "not an academic and not corporate jargon"
        ),
        contraction_target=VOICE_TARGETS["professional_blog"]["contraction"],
        contraction_rule=(
            "Use a few contractions (roughly one every two or three sentences) where they sound natural."
        ),
        imperfection_rule=(
            "Allow light texture: one short sentence or a sentence starting with But/So is fine; stay crisp."
        ),
        connective_max=VOICE_TARGETS["professional_blog"]["connectives_good"],
        texture_target=VOICE_TARGETS["professional_blog"]["texture"],
    ),
    "academic_clean": VoiceProfile(
        name="academic_clean",
        label="Academic, clean",
        description=(
            "precise, measured academic prose — formal but not stiff, no slang, no fluff"
        ),
        contraction_target=VOICE_TARGETS["academic_clean"]["contraction"],
        contraction_rule=(
            "Avoid heavy contractions; at most one or two if they sound completely natural. Keep the tone precise."
        ),
        imperfection_rule=(
            "Stay polished, but vary rhythm and let a blunt short sentence land now and then."
        ),
        connective_max=VOICE_TARGETS["academic_clean"]["connectives_good"],
        texture_target=VOICE_TARGETS["academic_clean"]["texture"],
    ),
}

assert set(VOICES) == set(VOICE_NAMES)


def get_voice(name: str) -> VoiceProfile:
    if name == "auto":
        raise ValueError("resolve 'auto' with resolve_voice/infer_voice first")
    if name not in VOICES:
        raise ValueError(f"unknown voice '{name}'; choose from {', '.join(VOICES)} or 'auto'")
    return VOICES[name]


def resolve_voice(text: str, voice: str = "auto") -> str:
    return infer_voice(text) if voice == "auto" else voice
