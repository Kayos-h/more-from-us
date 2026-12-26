"""Provider registry, defaults and fallback chain."""
from __future__ import annotations

import os

from .base import LLMProvider, ProviderError
from .mock import MockProvider
from .openai_compat import OpenAICompatProvider

PROVIDER_DEFAULTS: dict[str, dict] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "model": "gemini-3.5-flash-lite",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "model": "openai/gpt-oss-120b",
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "key_env": "MISTRAL_API_KEY",
        "model_env": "MISTRAL_MODEL",
        "model": "mistral-small-latest",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "base_env": "OLLAMA_BASE_URL",
        "key_env": "OLLAMA_API_KEY",
        "key_optional": True,
        "model_env": "OLLAMA_MODEL",
        "model": "qwen2.5:7b",
    },
}


def build_provider(
    name: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> LLMProvider:
    name = name.lower().strip()
    if name == "mock":
        return MockProvider()
    if name not in PROVIDER_DEFAULTS:
        raise ProviderError(
            f"unknown provider '{name}'; choose from mock, {', '.join(PROVIDER_DEFAULTS)}"
        )
    d = PROVIDER_DEFAULTS[name]
    key = api_key or os.environ.get(d["key_env"], "")
    if not key and not d.get("key_optional"):
        raise ProviderError(f"{name}: set {d['key_env']} in the environment (see .env.example)")
    base = base_url or (os.environ.get(d["base_env"], d["base_url"]) if d.get("base_env") else d["base_url"])
    mdl = model or os.environ.get(d["model_env"], d["model"])
    extra_body = None
    if name == "groq" and mdl.startswith("openai/gpt-oss"):
        # gpt-oss are reasoning models: cap hidden reasoning so the budget is
        # spent on the rewritten paragraph, not on an 8k-char internal monologue.
        effort = os.environ.get("GROQ_REASONING_EFFORT", "low")
        extra_body = {"reasoning_effort": effort} if effort else None
    return OpenAICompatProvider(
        name=name, base_url=base, api_key=key or "ollama", model=mdl, extra_body=extra_body
    )


class ChainProvider:
    """Tries providers in order; falls through on any error."""

    def __init__(self, providers: list[LLMProvider]) -> None:
        if not providers:
            raise ProviderError("chain requires at least one provider")
        self.providers = list(providers)
        self.name = "chain(" + ",".join(p.name for p in self.providers) + ")"

    def generate(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.9,
        max_tokens: int = 1200,
        timeout: float = 120.0,
    ) -> str:
        errors: list[str] = []
        for p in self.providers:
            try:
                return p.generate(
                    messages, temperature=temperature, max_tokens=max_tokens, timeout=timeout
                )
            except Exception as e:  # noqa: BLE001 - any provider failure falls through
                errors.append(f"{p.name}: {e}")
        raise ProviderError("all providers failed: " + " | ".join(errors))


def build_chain(names: list[str] | None = None) -> ChainProvider:
    if names is None:
        raw = os.environ.get("VERITAS_PROVIDER_CHAIN", "gemini,groq,mistral")
        names = [n.strip() for n in raw.split(",") if n.strip()]
    provs: list[LLMProvider] = []
    errors: list[str] = []
    for n in names:
        try:
            provs.append(build_provider(n))
        except ProviderError as e:
            errors.append(str(e))
    if not provs:
        raise ProviderError("no providers available: " + "; ".join(errors))
    return ChainProvider(provs)


__all__ = [
    "ChainProvider",
    "LLMProvider",
    "MockProvider",
    "OpenAICompatProvider",
    "PROVIDER_DEFAULTS",
    "ProviderError",
    "build_chain",
    "build_provider",
]
