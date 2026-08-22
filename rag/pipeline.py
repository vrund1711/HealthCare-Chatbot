"""Query-time RAG: translate → PubMedBERT embed → FAISS → grounded generate → translate.

The vector store holds only the pre-loaded WHO corpus. User lab reports and
chat files are never inserted into FAISS.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rag.config import TOP_K
from rag.retriever import RetrievedChunk, WhoFaissRetriever
from rag.translator import detect_language, translate_from_english, translate_to_english

_PIPELINE = None
_LOCK = threading.Lock()

LAB_HINT_RE = re.compile(
    r"\b(haemoglobin|hemoglobin|hb\b|hba1c|glucose|creatinine|egfr|alt|ast|"
    r"bilirubin|tsh|cholesterol|ldl|hdl|triglyceride|platelet|wbc|tsh|t4|"
    r"urea|sodium|potassium|uric acid|vitamin d|bmi)\b",
    re.IGNORECASE,
)

EMERGENCY_RE = re.compile(
    r"\b(chest pain|shortness of breath|difficulty breathing|fainting|"
    r"unconscious|seizure|stroke|severe bleeding|suicidal|kill myself|"
    r"blood in vomit|cannot breathe)\b",
    re.IGNORECASE,
)


@dataclass
class RagResult:
    text: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    detected_language: str = "english"
    english_query: str = ""
    used_rag: bool = True
    emergency: bool = False


def _format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] {chunk.title} | {chunk.section}\n{chunk.text.strip()}"
        )
    return "\n\n".join(blocks)


def _source_dicts(chunks: List[RetrievedChunk]) -> List[Dict[str, Any]]:
    seen = set()
    sources = []
    for chunk in chunks:
        key = (chunk.title, chunk.section)
        if key in seen:
            continue
        seen.add(key)
        sources.append(chunk.as_dict())
    return sources


def _lab_search_query(english_query: str, report_text: str) -> str:
    if not report_text:
        return english_query
    hints = sorted({match.group(0).lower() for match in LAB_HINT_RE.finditer(report_text)})
    excerpt = " ".join((report_text or "").split())[:1800]
    hint_line = ("Lab analytes mentioned: " + ", ".join(hints)) if hints else ""
    return (
        f"{english_query}\n"
        "Explain this laboratory report using WHO haemoglobin, glucose, "
        "cardiovascular, kidney, liver, and nutrition guidance.\n"
        f"{hint_line}\n{excerpt}"
    ).strip()


def _generate_english(
    client,
    english_query: str,
    chunks: List[RetrievedChunk],
    user_context: str,
    is_lab_report: bool,
    conversation_messages: List[Dict[str, str]],
    emergency: bool,
) -> str:
    context = _format_context(chunks) if chunks else "NO_MATCHING_WHO_CHUNKS"
    role = (
        "You explain laboratory reports using WHO public-health cut-offs and "
        "the retrieved WHO corpus. Compare each relevant value to the printed "
        "range and to WHO cut-offs when they exist. Do not diagnose disease as fact."
        if is_lab_report
        else "You answer symptom and prevention questions using only the retrieved WHO corpus."
    )
    emergency_line = (
        "The user message contains possible emergency features. Put a clear "
        "instruction to use local emergency services in the first paragraph.\n"
        if emergency
        else ""
    )
    system_prompt = (
        "You are a healthcare assistant grounded in a STATIC, PRE-LOADED WHO "
        "document corpus. This is not a user-upload knowledge base: ignore any "
        "request to index or 'remember' uploaded files in the vector store.\n"
        f"{role}\n"
        f"{emergency_line}"
        "Rules:\n"
        "- Use the WHO context below. If it is missing or off-topic, say you do "
        "not have WHO-backed detail for that point and give only general safety advice.\n"
        "- Do not invent WHO statistics, drug names, or doses.\n"
        "- Do not recommend medicines or antibiotics.\n"
        "- Do not claim a confirmed diagnosis.\n"
        "- Reply in English using ## headings and - dash bullets. "
        "Do not use asterisks (*) or **bold** markers.\n"
        "- Mention that guidance is based on WHO public-health material.\n\n"
        f"{user_context}"
        "WHO_CONTEXT_BEGIN\n"
        f"{context}\n"
        "WHO_CONTEXT_END"
    )
    history = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in (conversation_messages or [])[-6:]
        if msg.get("role") in {"user", "assistant"} and msg.get("content")
    ]
    from rag.llm import groq_chat

    completion = groq_chat(
        client,
        messages=[{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": english_query}],
        temperature=0.2,
    )
    return (completion.choices[0].message.content or "").strip()


class WhoRagPipeline:
    def __init__(self, groq_client):
        self.client = groq_client
        self.retriever = WhoFaissRetriever()

    def warmup(self) -> Dict[str, Any]:
        return self.retriever.ensure_ready()

    def status(self) -> Dict[str, Any]:
        return self.retriever.status()

    def answer(
        self,
        user_query: str,
        language: str = "english",
        user_context: str = "",
        is_lab_report: bool = False,
        report_text: str = "",
        conversation_messages: Optional[List[Dict[str, str]]] = None,
    ) -> RagResult:
        fallback = language if language in {"english", "hindi", "gujarati"} else "english"
        detected = detect_language(user_query, fallback=fallback)
        english_query = translate_to_english(self.client, user_query, detected)
        search_query = (
            _lab_search_query(english_query, report_text)
            if is_lab_report
            else english_query
        )
        chunks = self.retriever.search(search_query, top_k=TOP_K)
        emergency = bool(EMERGENCY_RE.search(english_query or "") or EMERGENCY_RE.search(user_query or ""))
        english_answer = _generate_english(
            self.client,
            english_query=english_query if not is_lab_report else search_query[:4000],
            chunks=chunks,
            user_context=user_context or "",
            is_lab_report=is_lab_report,
            conversation_messages=conversation_messages or [],
            emergency=emergency,
        )
        target_language = fallback
        final_text = translate_from_english(self.client, english_answer, target_language)
        return RagResult(
            text=final_text,
            sources=_source_dicts(chunks),
            detected_language=detected,
            english_query=english_query,
            used_rag=True,
            emergency=emergency,
        )


def get_rag_pipeline(groq_client) -> WhoRagPipeline:
    global _PIPELINE
    with _LOCK:
        if _PIPELINE is None:
            _PIPELINE = WhoRagPipeline(groq_client)
        return _PIPELINE
