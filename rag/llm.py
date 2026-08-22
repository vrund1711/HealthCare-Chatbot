"""Groq chat helper with current model IDs and fallbacks.

llama-3.3-70b-versatile was shut down on Groq's free/developer tier
on 16 August 2026. Use gpt-oss-120b, then Qwen / gpt-oss-20b.
"""

from __future__ import annotations

from rag.config import GROQ_CHAT_MODEL, GROQ_CHAT_MODEL_FALLBACKS

_ACTIVE_MODEL = None


def groq_chat(client, messages, temperature=0.2, **kwargs):
    """Create a Groq chat completion, trying fallback models on 404."""
    global _ACTIVE_MODEL
    models = []
    if _ACTIVE_MODEL:
        models.append(_ACTIVE_MODEL)
    for name in (GROQ_CHAT_MODEL, *GROQ_CHAT_MODEL_FALLBACKS):
        if name not in models:
            models.append(name)

    last_error = None
    for model in models:
        try:
            completion = client.chat.completions.create(
                messages=messages,
                model=model,
                temperature=temperature,
                **kwargs,
            )
            if _ACTIVE_MODEL != model:
                print(f"[groq] using chat model: {model}")
                _ACTIVE_MODEL = model
            return completion
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            if "model_not_found" in message or "does not exist" in message or "404" in message:
                print(f"[groq] {model} unavailable, trying next: {exc}")
                if _ACTIVE_MODEL == model:
                    _ACTIVE_MODEL = None
                continue
            raise
    raise last_error
