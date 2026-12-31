"""Paragraph-aware chunking."""

from __future__ import annotations

import re


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving readable paragraph content."""
    return re.sub(r"\s+", " ", text).strip()


def split_long_text(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    """Split one long paragraph into overlapping character windows."""
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be non-negative")
    if overlap_chars >= target_chars:
        raise ValueError("overlap_chars must be smaller than target_chars")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    step = max(1, target_chars - overlap_chars)
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + target_chars)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def chunk_document(
    full_text: str,
    target_chars: int = 450,
    overlap_chars: int = 90,
    long_paragraph_ratio: float = 1.5,
) -> list[str]:
    """Split a paper into readable evidence chunks."""
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be non-negative")
    if overlap_chars >= target_chars:
        raise ValueError("overlap_chars must be smaller than target_chars")

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n+", full_text)
        if paragraph.strip()
    ]
    if not paragraphs:
        fallback = clean_text(full_text)
        return [fallback] if fallback else ["No document text available."]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush_current() -> None:
        nonlocal current, current_len
        if current:
            merged = clean_text("\n\n".join(current))
            if merged:
                chunks.append(merged)
        current = []
        current_len = 0

    for paragraph in paragraphs:
        paragraph_clean = clean_text(paragraph)
        if not paragraph_clean:
            continue

        if len(paragraph_clean) > int(target_chars * long_paragraph_ratio):
            flush_current()
            chunks.extend(split_long_text(paragraph_clean, target_chars, overlap_chars))
            continue

        projected_len = current_len + len(paragraph_clean) + (2 if current else 0)
        if current and projected_len > target_chars:
            flush_current()

        current.append(paragraph_clean)
        current_len += len(paragraph_clean) + (2 if current_len else 0)

    flush_current()
    if chunks:
        return chunks

    fallback = clean_text(full_text)
    return [fallback] if fallback else ["No document text available."]
