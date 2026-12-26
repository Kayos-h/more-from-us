"""Prompt builders for the rewriter."""
from __future__ import annotations

from ..analyzer.lexicon import BANNED_WORDS, PROMPT_CONNECTIVES
from ..core.text import word_count
from .factlock import Facts
from .personas import VoiceProfile


def build_rewrite_messages(
    paragraph: str,
    *,
    voice: VoiceProfile,
    facts: Facts,
    analysis=None,
    extra_hint: str | None = None,
) -> list[dict]:
    n_words = max(1, word_count(paragraph))
    banned = ", ".join(BANNED_WORDS)
    system = (
        "You are a seasoned human editor. Rewrite ONE paragraph so it reads like a person "
        "wrote it, not an AI. Preserve the meaning and every fact.\n\n"
        "NON-NEGOTIABLES\n"
        "- Keep every name, number, date, percentage, URL, citation, quote and proper noun exactly as written.\n"
        "- Do not add new facts, examples, or claims. Do not drop key information.\n"
        f"- Match this register: {voice.description}\n"
        "- Output ONLY the rewritten paragraph as plain text. No quotes around it, no preamble, no markdown.\n\n"
        "STYLE RULES\n"
        "1. Vary sentence length hard: mix very short, punchy sentences (3-7 words) with longer, "
        "flowing ones (20+ words). Never put three sentences of similar length in a row.\n"
        "2. Start every sentence with a different word; never repeat the previous sentence's opener.\n"
        f"3. Never use any of these AI-favorite words: {banned}.\n"
        "4. Use at most ONE of these connectors in the whole paragraph (zero is better): "
        f"{', '.join(PROMPT_CONNECTIVES)}.\n"
        "5. Prefer direct active verbs and concrete subjects. Reorder clauses instead of stacking "
        "transitions; kill predictable openings (Furthermore, Moreover, In conclusion, "
        "It is important to note).\n"
        f"6. {voice.contraction_rule}\n"
        "7. " + voice.imperfection_rule + "\n"
        "8. No rule-of-three lists, no 'not only ... but also', no forced parallel structures, "
        "no em-dash overuse.\n"
        f"9. Length: about {n_words} words (within 15%)."
    )
    items = facts.prompt_items()
    fact_block = "; ".join(items) if items else "(none)"
    parts = [f"PARAGRAPH TO REWRITE:\n<<<\n{paragraph}\n>>>"]
    parts.append(f"PRESERVE VERBATIM: {fact_block}")
    if analysis is not None and getattr(analysis, "defects", None):
        lines = [
            f"- [{d.severity.upper()}] {d.code}: {d.message} Fix: {d.hint}"
            for d in analysis.defects
        ]
        parts.append("WEAKNESSES IN THIS DRAFT (fix these):\n" + "\n".join(lines))
    if extra_hint:
        parts.append("EXTRA NOTE: " + extra_hint)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
