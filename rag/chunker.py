"""Structure-aware WHO markdown chunking.

Splits on section headings first, then packs 300–500 tokens with
10–15% overlap. This keeps WHO section boundaries intact instead of
cutting mid-paragraph the way a naive fixed window would.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

from rag.config import CHUNK_MAX_TOKENS, CHUNK_MIN_TOKENS, CHUNK_OVERLAP_RATIO

TokenCounter = Callable[[str], int]

HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def estimate_tokens(text: str) -> int:
    """WordPiece-like estimate when the model tokenizer is not loaded yet."""
    pieces = re.findall(r"\w+|[^\s\w]", text or "")
    return max(1, len(pieces))


def count_tokens(text: str, tokenizer: Any = None) -> int:
    if tokenizer is None:
        return estimate_tokens(text)
    encoded = tokenizer.encode(text or "", add_special_tokens=False)
    return max(1, len(encoded))


def _make_counter(tokenizer: Any = None) -> TokenCounter:
    return lambda text: count_tokens(text, tokenizer)


def _split_sentences(text: str) -> List[str]:
    parts = [part.strip() for part in SENTENCE_RE.split(text or "") if part and part.strip()]
    return parts or ([text.strip()] if text and text.strip() else [])


def _parse_sections(markdown: str) -> List[Dict[str, str]]:
    """Turn markdown into heading-aware sections (h1 title + h2/h3 bodies)."""
    lines = (markdown or "").replace("\r\n", "\n").split("\n")
    title = "WHO guidance"
    sections: List[Dict[str, str]] = []
    current_h2 = "Overview"
    current_h3 = ""
    buffer: List[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if not body:
            return
        heading = current_h2 if not current_h3 else f"{current_h2} > {current_h3}"
        sections.append({"title": title, "section": heading, "text": body})

    for line in lines:
        match = HEADING_RE.match(line)
        if not match:
            buffer.append(line)
            continue
        level = len(match.group(1))
        heading_text = match.group(2).strip()
        if level == 1:
            flush()
            buffer = []
            title = heading_text
            current_h2 = "Overview"
            current_h3 = ""
            continue
        flush()
        buffer = []
        if level == 2:
            current_h2 = heading_text
            current_h3 = ""
        else:
            current_h3 = heading_text
    flush()
    return sections


def _window_with_overlap(sentences: List[str], counter: TokenCounter) -> List[str]:
    """Pack sentences into 300–500 token windows with ~12% overlap."""
    if not sentences:
        return []

    max_tokens = CHUNK_MAX_TOKENS
    min_tokens = CHUNK_MIN_TOKENS
    overlap_tokens = max(40, int(max_tokens * CHUNK_OVERLAP_RATIO))

    chunks: List[str] = []
    start = 0
    while start < len(sentences):
        piece: List[str] = []
        token_count = 0
        idx = start
        while idx < len(sentences):
            sentence = sentences[idx]
            sentence_tokens = counter(sentence)
            if piece and token_count + sentence_tokens > max_tokens:
                break
            piece.append(sentence)
            token_count += sentence_tokens
            idx += 1
            if token_count >= min_tokens and idx < len(sentences):
                # Prefer stopping at the upper half of the window once we have enough.
                if token_count >= int((min_tokens + max_tokens) / 2):
                    break
        if not piece:
            piece = [sentences[start]]
            idx = start + 1
        chunks.append(" ".join(piece).strip())
        if idx >= len(sentences):
            break
        # Step back so the next window reuses ~10–15% of tokens.
        overlap_acc = 0
        back = idx - 1
        while back > start and overlap_acc < overlap_tokens:
            overlap_acc += counter(sentences[back])
            back -= 1
        next_start = max(start + 1, back + 1)
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return [chunk for chunk in chunks if chunk]


def chunk_markdown(
    markdown: str,
    doc_id: str,
    source_file: str,
    tokenizer: Any = None,
) -> List[Dict[str, Any]]:
    """Return retrieval chunks with source metadata (never user-upload metadata)."""
    counter = _make_counter(tokenizer)
    sections = _parse_sections(markdown)
    merged: List[Dict[str, str]] = []
    pending: Optional[Dict[str, str]] = None

    for section in sections:
        candidate = dict(section)
        if pending:
            combined = f"{pending['text']}\n\n{candidate['text']}"
            combined_tokens = counter(combined)
            if combined_tokens <= CHUNK_MAX_TOKENS:
                pending = {
                    "title": pending["title"],
                    "section": f"{pending['section']}; {candidate['section']}",
                    "text": combined,
                }
                continue
            merged.append(pending)
            pending = None
        token_count = counter(candidate["text"])
        if token_count < CHUNK_MIN_TOKENS:
            pending = candidate
        else:
            merged.append(candidate)
    if pending:
        merged.append(pending)

    chunks: List[Dict[str, Any]] = []
    for section in merged:
        prefix = f"{section['title']} — {section['section']}\n\n"
        body = section["text"].strip()
        full = prefix + body
        if counter(full) <= CHUNK_MAX_TOKENS:
            windows = [full]
        else:
            windows = [
                prefix + window if not window.startswith(section["title"]) else window
                for window in _window_with_overlap(_split_sentences(body), counter)
            ]

        for window in windows:
            token_count = counter(window)
            if token_count < 40:
                continue
            chunks.append(
                {
                    "doc_id": doc_id,
                    "source_file": source_file,
                    "title": section["title"],
                    "section": section["section"],
                    "text": window,
                    "token_count": token_count,
                    "corpus": "who_static",
                }
            )
    return chunks
