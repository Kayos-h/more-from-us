"""Deterministic offline provider used for tests, demos and dry runs."""
from __future__ import annotations

import re

_REPLACEMENTS: list[tuple[str, str]] = [
    # Phrase-level edits (longest/most specific first).
    ("Furthermore, ", "Plus, "),
    ("Moreover, ", "And "),
    ("Additionally, ", "Also, "),
    ("Consequently, ", "So "),
    ("In conclusion, ", "So, "),
    ("It is important to note that ", "Keep in mind that "),
    ("It is worth noting that ", "Remember, "),
    ("it is important to note that ", "keep in mind that "),
    ("it is worth noting that ", "remember, "),
    ("delve into", "dig into"),
    ("utilize", "use"),
    ("utilizes", "uses"),
    ("utilized", "used"),
    ("leverage", "use"),
    ("leverages", "uses"),
    ("leveraging", "using"),
    ("seamless", "smooth"),
    ("seamlessly", "smoothly"),
    # Contractions.
    ("do not", "don't"),
    ("does not", "doesn't"),
    ("is not", "isn't"),
    ("are not", "aren't"),
    ("cannot", "can't"),
    ("will not", "won't"),
    ("would not", "wouldn't"),
    ("It is ", "It's "),
    ("it is ", "it's "),
    ("We are ", "We're "),
    ("we are ", "we're "),
    ("You are ", "You're "),
    ("you are ", "you're "),
]

_PARA_RE = re.compile(r"<<<(.+?)>>>", re.S)


def default_rewrite(messages: list[dict]) -> str:
    """Extract the paragraph between <<< >>> and apply deterministic edits."""
    para = None
    for m in reversed(messages):
        if m.get("role") == "user":
            mm = _PARA_RE.search(m.get("content", ""))
            if mm:
                para = mm.group(1).strip()
                break
    if para is None:
        content = next(
            (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), ""
        )
        para = content.strip()
    out = para
    for old, new in _REPLACEMENTS:
        out = out.replace(old, new)
    return out


class MockProvider:
    """Offline provider. Pass `fn(messages) -> str` to script responses."""

    def __init__(self, fn=None) -> None:
        self.name = "mock"
        self.fn = fn or default_rewrite
        self.calls = 0

    def generate(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.9,
        max_tokens: int = 1200,
        timeout: float = 120.0,
    ) -> str:
        self.calls += 1
        return self.fn(messages)
