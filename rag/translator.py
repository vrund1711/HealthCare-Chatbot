"""Translate-then-embed language layer.

PubMedBERT is English-only and clinically strong. Multilingual clinical
BERT models are weaker for Hindi/Gujarati, so we detect language, translate
the query to English *before* embedding, retrieve in English vector space,
generate in English, then translate the answer back.
"""

from __future__ import annotations

import re
from typing import Optional

LANGUAGE_NAMES = {
    "english": "English",
    "hindi": "Hindi",
    "gujarati": "Gujarati",
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
GUJARATI_RE = re.compile(r"[\u0A80-\u0AFF]")


def detect_language(text: str, fallback: str = "english") -> str:
    """Prefer script detection; fall back to the UI/session language."""
    sample = text or ""
    gujarati = len(GUJARATI_RE.findall(sample))
    hindi = len(DEVANAGARI_RE.findall(sample))
    if gujarati >= 8 and gujarati >= hindi:
        return "gujarati"
    if hindi >= 8 and hindi > gujarati:
        return "hindi"
    if fallback in LANGUAGE_NAMES:
        return fallback
    return "english"


def _chat_text(client, system_prompt: str, user_prompt: str) -> str:
    from rag.llm import groq_chat

    completion = groq_chat(
        client,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return (completion.choices[0].message.content or "").strip()


def translate_to_english(client, text: str, source_language: str) -> str:
    if source_language == "english" or not (text or "").strip():
        return text
    source = LANGUAGE_NAMES.get(source_language, source_language)
    translated = _chat_text(
        client,
        system_prompt=(
            "You are a medical translator. Translate the user's message into "
            "clear English for a biomedical search engine. Keep clinical terms, "
            "lab names, numbers, and units. Output translation only."
        ),
        user_prompt=f"Source language: {source}\n\n{text}",
    )
    return translated or text


def translate_from_english(client, text: str, target_language: str) -> str:
    if target_language == "english" or not (text or "").strip():
        return text
    target = LANGUAGE_NAMES.get(target_language, target_language)
    translated = _chat_text(
        client,
        system_prompt=(
            f"You are a medical translator. Translate English healthcare guidance "
            f"into {target}. Keep markdown headings, lists, numbers, units, and "
            "WHO names. Do not add new medical claims. Output translation only."
        ),
        user_prompt=text,
    )
    return translated or text
