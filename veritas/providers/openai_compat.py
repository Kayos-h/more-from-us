"""OpenAI-compatible chat-completions provider (Gemini, Groq, Mistral, Ollama, vLLM)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from .base import ProviderError

_RETRYABLE = {429, 500, 502, 503, 504}


class OpenAICompatProvider:
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        max_retries: int = 2,
        extra_body: dict | None = None,
    ) -> None:
        if not base_url:
            raise ProviderError(f"{name}: base_url is required")
        if not api_key:
            raise ProviderError(f"{name}: api_key is required")
        self.name = name
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = dict(extra_body) if extra_body else None

    @property
    def chat_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def generate(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.9,
        max_tokens: int = 1200,
        timeout: float = 120.0,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.extra_body:
            payload.update(self.extra_body)
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "veritas/0.1",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.chat_url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                return self._extract(body)
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                last_err = ProviderError(f"{self.name}: HTTP {e.code}: {detail}")
                if e.code in _RETRYABLE and attempt < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise last_err
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = ProviderError(f"{self.name}: network error: {e}")
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_err
        raise last_err if last_err else ProviderError(f"{self.name}: request failed")

    @staticmethod
    def _extract(body: dict) -> str:
        try:
            choice = body["choices"][0]
            msg = choice.get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):  # providers that return content parts
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            if content:
                return content
            text = choice.get("text")
            if text:
                return text
        except Exception:
            pass
        raise ProviderError(f"unexpected provider response: {str(body)[:200]}")
