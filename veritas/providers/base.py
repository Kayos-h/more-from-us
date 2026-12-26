"""Provider protocol shared by every rewriter backend."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


class ProviderError(RuntimeError):
    """Raised when a provider is misconfigured or a request fails."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    def generate(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.9,
        max_tokens: int = 1200,
        timeout: float = 120.0,
    ) -> str:  # pragma: no cover - protocol
        ...
