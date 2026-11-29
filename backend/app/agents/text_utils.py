"""Shared deterministic text cleanup helpers for titles and summaries."""

import html
import re

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")


def clean_text(text: str) -> str:
    """Decode HTML entities, drop zero-width chars, normalize NBSP/whitespace, and fix spacing before punctuation."""
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned.strip()
