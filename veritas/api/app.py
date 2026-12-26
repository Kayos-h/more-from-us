"""FastAPI backend for Veritas: /api/analyze, /api/detect, /api/humanize + web UI.

Run locally:
  uvicorn veritas.api.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..analyzer import analyze
from ..config import load_dotenv
from ..detector import Detector
from ..humanizer import Humanizer
from ..providers import MockProvider, ProviderError, build_chain, build_provider

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"

# Detector is heavy (loads ML models on first use) so keep one instance per process.
# Tests can replace _state["detector"] with a lightweight Detector(False, False).
_state: dict = {"detector": None, "extractive": None, "extractive_lock": threading.Lock()}
_ALLOWED_PROVIDERS = {"chain", "gemini", "groq", "mistral", "ollama", "offline", "mock", "extractive"}


def get_detector() -> Detector:
    if _state["detector"] is None:
        _state["detector"] = Detector()
    return _state["detector"]


def _load_extractive_corpus() -> list[dict]:
    """Human-only corpus for the extractive (no-LLM) mode: local human text files."""
    from ..humanizer.extractive import load_corpus

    rows: list[dict] = []
    envp = os.environ.get("VERITAS_EXTRACTIVE_CORPUS")
    files = [Path(envp)] if envp else [ROOT / "training" / "data" / "extra_humans.jsonl"]
    for p in files:
        if p.is_dir() or p.is_file():
            rows.extend(load_corpus(p))
    train = ROOT / "training" / "data" / "train.jsonl"
    if not envp and train.is_file():
        with train.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if int(r.get("label", 1)) == 0 and r.get("text"):
                    rows.append({"text": r["text"], "source": "corpus:" + str(r.get("source", "train"))})
    if not rows:
        raise HTTPException(
            status_code=503,
            detail=(
                "Human-corpus mode needs the full server bundle (Oracle). "
                "Use the offline rule-based rewrite here, or deploy the full stack."
            ),
        )
    return rows


def get_extractive():
    """Lazy singleton: tiered human-corpus (no LLM) humanizer for the web mode."""
    from ..humanizer.pattern import WordChoiceHumanizer
    from ..humanizer.universal import UniversalHumanizer

    if _state.get("extractive") is None:
        with _state["extractive_lock"]:
            if _state.get("extractive") is None:
                _state["extractive"] = UniversalHumanizer(
                    _load_extractive_corpus(), word_choice=WordChoiceHumanizer()
                )
    return _state["extractive"]


def _prewarm() -> None:
    """Warm the extractive singleton + embedding model off the request path (background thread)."""
    try:
        get_extractive()
        from ..humanizer import universal as _uni
        _uni._get_embedder()
    except Exception:
        pass


def _humanize_extractive(req: "HumanizeRequest") -> dict:
    try:
        ex = get_extractive()
        res = ex.rewrite(req.text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    try:
        before = analyze(req.text)
        after = analyze(res.text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    log = [
        f"extractive (no LLM): corpus coverage {res.coverage:.0%}, original kept "
        f"{res.orig_char_share:.1%} of chars, corpus {res.corpus_size} sentences"
    ]
    su = getattr(res, "sources_used", None)
    if su:
        log.append("sources: " + ", ".join(f"{k}={v}" for k, v in su.items()))
    if hasattr(res, "faithful"):
        log.append(
            f"guards: {res.word_count_out}/{res.word_count_in} words ({res.length_ratio:.2f}x), "
            f"content recall {res.content_recall:.0%}, faithful={'yes' if res.faithful else 'NO'}"
            + (f", missing facts: {', '.join(res.missing_facts[:5])}" if res.missing_facts else "")
        )
    for r in res.replacements[:8]:
        log.append(f"[{r['score']:.2f}] {r['selected'][:140]}")
    for n in (getattr(res, "notes", None) or [])[:4]:
        log.append(n)
    if getattr(res, "note", ""):
        log.append(res.note)
    out_text = res.text
    if hasattr(res, "faithful") and not res.faithful:
        # hard gate: never return text that failed the preservation guards
        out_text = req.text
        log.append("faithful=NO — returned the original text unchanged (guards failed)")
    return {
        "text": out_text,
        "voice": before.voice,
        "provider": "extractive",
        "iterations": 0,
        "candidates_scored": len(res.replacements),
        "log": log,
        "detector_before": None,
        "detector_after": None,
        "before": before.to_dict(),
        "after": after.to_dict(),
        "extractive": res.to_dict(),
    }


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1)
    voice: str = "auto"
    perplexity: bool = False


class DetectRequest(BaseModel):
    text: str = Field(min_length=1)


class HumanizeRequest(BaseModel):
    text: str = Field(min_length=1)
    voice: str = "auto"
    provider: str = "chain"
    model: str | None = None
    candidates: int = Field(default=2, ge=1, le=6)
    iterations: int = Field(default=2, ge=0, le=5)
    target: float = Field(default=72.0, ge=0.0, le=100.0)
    surgery: bool = True


def create_app() -> FastAPI:
    if os.environ.get("VERITAS_NO_DOTENV") != "1":
        load_dotenv(ROOT / ".env")
    app = FastAPI(
        title="Veritas",
        version=__version__,
        description="AI text detection and humanization toolkit",
    )
    if os.environ.get("VERITAS_NO_DOTENV") != "1" and os.environ.get("VERITAS_DISABLE_PREWARM") != "1":
        # Prewarm corpus index + word-choice + embedder so the first user request is fast.
        threading.Thread(target=_prewarm, name="veritas-prewarm", daemon=True).start()

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.post("/api/analyze")
    def api_analyze(req: AnalyzeRequest) -> dict:
        try:
            return analyze(req.text, voice=req.voice, include_perplexity=req.perplexity).to_dict()
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/detect")
    def api_detect(req: DetectRequest) -> dict:
        try:
            return get_detector().detect(req.text).to_dict()
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/humanize")
    def api_humanize(req: HumanizeRequest) -> dict:
        if req.provider not in _ALLOWED_PROVIDERS:
            raise HTTPException(status_code=400, detail=f"unknown provider '{req.provider}'")
        if req.provider == "extractive":
            # Human-corpus selection mode: never calls an LLM.
            return _humanize_extractive(req)
        try:
            if req.provider in ("offline", "mock"):
                provider = MockProvider()
                provider.name = "offline" if req.provider == "offline" else "mock"
            elif req.provider == "chain":
                provider = build_chain()
            else:
                provider = build_provider(req.provider, model=req.model)
        except ProviderError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        detector = get_detector() if req.surgery else None
        try:
            h = Humanizer(
                provider,
                voice=req.voice,
                candidates=req.candidates,
                max_iterations=req.iterations,
                target_score=req.target,
                detector=detector,
            )
            return h.humanize(req.text).to_dict()
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except ProviderError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e

    @app.get("/")
    def index():
        f = WEB_DIR / "index.html"
        if not f.is_file():
            return JSONResponse({"detail": "web/index.html not found"}, status_code=404)
        return FileResponse(f, media_type="text/html")

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("veritas.api.app:app", host="127.0.0.1", port=8000)
