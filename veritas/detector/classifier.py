"""Optional pretrained transformer classifier (lazy; requires torch + transformers)."""
from __future__ import annotations

import os

DEFAULT_MODEL = "openai-community/roberta-base-openai-detector"
_CACHE: dict[str, tuple] = {}

_AI_LABEL_HINTS = ("fake", "ai", "machine", "generated", "chatgpt", "llm", "artificial")


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def _load(model_name: str):
    if model_name in _CACHE:
        return _CACHE[model_name]
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    try:
        # Local fine-tuned ModernBERT models: avoid remote-kernel fetch, use SDPA.
        mdl = AutoModelForSequenceClassification.from_pretrained(
            model_name, use_kernels=False, attn_implementation="sdpa"
        )
    except Exception:
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = os.environ.get("VERITAS_MODEL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    mdl = mdl.to(device)
    mdl.eval()
    _CACHE[model_name] = (tok, mdl, torch)
    return _CACHE[model_name]


def classify_text(text: str, model_name: str | None = None, max_length: int | None = None) -> dict | None:
    """Return {'ai_probability', 'label', 'model'} or None if unavailable/failed.

    `model_name` may be a comma-separated list of models/directories; the
    probabilities are averaged (a simple multi-detector ensemble).
    """
    model_name = model_name or os.environ.get("VERITAS_CLASSIFIER_MODEL", DEFAULT_MODEL)
    if max_length is None:
        max_length = int(os.environ.get("VERITAS_CLASSIFIER_MAXLEN", "512"))
    names = [n.strip() for n in model_name.split(",") if n.strip()]
    if len(names) > 1:
        results = [r for r in (_classify_single(text, n, max_length) for n in names) if r is not None]
        if not results:
            return None
        prob = sum(r["ai_probability"] for r in results) / len(results)
        return {
            "ai_probability": round(max(0.0, min(1.0, prob)), 4),
            "label": "AI" if prob >= 0.5 else "Human",
            "model": model_name,
        }
    return _classify_single(text, names[0] if names else DEFAULT_MODEL, max_length)


def _classify_single(text: str, model_name: str, max_length: int) -> dict | None:
    try:
        import torch
        tok, mdl, _ = _load(model_name)
    except Exception:
        return None
    try:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length)
        device = next(mdl.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = mdl(**enc).logits
        if logits.shape[-1] == 1:
            prob = float(torch.sigmoid(logits[0, 0]).item())
            label = "AI" if prob >= 0.5 else "Human"
        else:
            probs = torch.softmax(logits, dim=-1)[0]
            id2label = getattr(mdl.config, "id2label", {}) or {}
            ai_idx = None
            for k, name in id2label.items():
                if any(h in str(name).lower() for h in _AI_LABEL_HINTS):
                    ai_idx = int(k)
                    break
            if ai_idx is None:
                ai_idx = 0
            prob = float(probs[ai_idx].item())
            label = str(id2label.get(ai_idx, "AI"))
        if prob != prob:  # NaN guard
            return None
        return {"ai_probability": round(max(0.0, min(1.0, prob)), 4), "label": label, "model": model_name}
    except Exception:
        return None
