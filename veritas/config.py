"""Runtime configuration: tiny .env loader and settings."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | os.PathLike = ".env", override: bool = False) -> int:
    """Load KEY=VALUE lines from a .env file into os.environ. Returns count loaded."""
    p = Path(path)
    if not p.is_file():
        return 0
    count = 0
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = val
            count += 1
    return count


@dataclass
class Settings:
    provider_chain: list[str]
    target_score: float
    candidates: int
    max_iterations: int

    @classmethod
    def from_env(cls) -> "Settings":
        chain = [
            n.strip()
            for n in os.environ.get("VERITAS_PROVIDER_CHAIN", "gemini,groq,mistral").split(",")
            if n.strip()
        ]
        return cls(
            provider_chain=chain,
            target_score=float(os.environ.get("VERITAS_TARGET_SCORE", "72")),
            candidates=int(os.environ.get("VERITAS_CANDIDATES", "2")),
            max_iterations=int(os.environ.get("VERITAS_ITERATIONS", "2")),
        )
