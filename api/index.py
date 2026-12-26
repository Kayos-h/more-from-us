"""Vercel serverless entry point for the Humanizer API (Veritas lite).

Serves the same FastAPI routes as the full local server:
``/api/health``, ``/api/analyze``, ``/api/detect``, ``/api/humanize``.

The hosted function has no ML wheels or model weights: detection uses the
stylometric signals, and humanization uses the deterministic ``offline``
rule-based provider. Deploy ``deploy/oracle`` for the full stack (ModernBERT
detector, human-corpus extractive mode, LLM chain).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("VERITAS_NO_DOTENV", "1")
os.environ.setdefault("VERITAS_USE_EMBEDDINGS", "0")
os.environ.setdefault("VERITAS_DISABLE_PREWARM", "1")

from veritas.api.app import app  # noqa: E402,F401
