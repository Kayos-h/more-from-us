"""Optional perplexity signal (requires torch + transformers; lazily imported)."""
from __future__ import annotations

import math
import os

_MODEL_CACHE: dict[str, tuple] = {}


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def _load(model_name: str):
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(model_name)
    device = os.environ.get("VERITAS_MODEL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    mdl = mdl.to(device)
    mdl.eval()
    _MODEL_CACHE[model_name] = (tok, mdl, torch)
    return _MODEL_CACHE[model_name]


def compute_perplexity(text: str, model_name: str | None = None, max_tokens: int = 512) -> dict | None:
    """Per-sentence perplexity with a small causal LM (default GPT-2).

    Lower perplexity = more predictable = more AI-like. The risk mapping
    (20 -> 1.0, 70 -> 0.0) is a heuristic for GPT-2-style models: typical AI prose
    lands around 25-45, human prose well above 50. Refit once labelled data exists.
    """
    model_name = model_name or os.environ.get("VERITAS_PERPLEXITY_MODEL", "gpt2")
    try:
        import torch
        from ..core.text import split_sentences
    except Exception:
        return None

    sentences = split_sentences(text)
    if not sentences:
        return None
    try:
        tok, mdl, torch = _load(model_name)
    except Exception:
        return None

    sent_ppls: list[float] = []
    try:
        with torch.no_grad():
            for s in sentences:
                s = s.strip()
                if len(s) < 4:
                    continue
                enc = tok(s, return_tensors="pt", truncation=True, max_length=max_tokens)
                device = next(mdl.parameters()).device
                enc = {k: v.to(device) for k, v in enc.items()}
                ids = enc["input_ids"]
                if ids.shape[1] < 2:
                    continue
                logits = mdl(**enc).logits[:, :-1, :]
                target = ids[:, 1:]
                nll = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), target.reshape(-1), reduction="mean"
                )
                ppl = float(torch.exp(nll).item())
                if math.isfinite(ppl):
                    sent_ppls.append(ppl)
    except Exception:
        return None
    if not sent_ppls:
        return None
    mean_ppl = sum(sent_ppls) / len(sent_ppls)
    var = sum((p - mean_ppl) ** 2 for p in sent_ppls) / len(sent_ppls)
    cv = (var ** 0.5) / mean_ppl if mean_ppl else 0.0
    risk = max(0.0, min(1.0, (70.0 - mean_ppl) / (70.0 - 20.0)))
    return {
        "model": model_name,
        "mean_perplexity": round(mean_ppl, 2),
        "perplexity_cv": round(cv, 4),
        "sentence_count": len(sent_ppls),
        "perplexity_risk": round(risk, 4),
    }
