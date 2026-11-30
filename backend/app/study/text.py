"""Sanitization and profile-building helpers for untrusted participant text."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional
import unicodedata

from ..rankers.base import UserProfile

MAX_NEED_TEXT_CHARS = 300

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")


def _strip_control_and_zero_width(text: str) -> str:
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    chars: List[str] = []
    for ch in cleaned:
        cat = unicodedata.category(ch)
        if ch in ("\n", "\r", "\t", "\v", "\f"):
            chars.append(" ")
        elif cat in ("Cc", "Cf"):
            # Drop C0/C1 control characters and invisible formatting characters.
            continue
        else:
            chars.append(ch)
    return "".join(chars)


def sanitize_need_text(
    text: Optional[str],
    max_chars: int = MAX_NEED_TEXT_CHARS,
) -> str:
    """Strip control/zero-width chars, collapse whitespace, and truncate to <= 300 chars."""
    if not text or not isinstance(text, str):
        return ""
    stripped = _strip_control_and_zero_width(text)
    collapsed = _WHITESPACE_RE.sub(" ", stripped.replace("\u00a0", " ")).strip()
    if max_chars <= 0:
        return ""
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[:max_chars].rstrip()


def sanitize_interests(interests: Optional[Iterable[str]]) -> List[str]:
    """Normalize participant interest strings using the same control-char cleanup."""
    if not interests:
        return []
    cleaned_list: List[str] = []
    for item in interests:
        cleaned = sanitize_need_text(item, max_chars=120)
        if cleaned:
            cleaned_list.append(cleaned)
    return cleaned_list


def build_participant_profile(
    interests: Optional[Iterable[str]],
    need_text: Optional[str],
) -> UserProfile:
    """Construct a UserProfile with sanitized untrusted participant input."""
    return UserProfile(
        interests=sanitize_interests(interests),
        need_text=sanitize_need_text(need_text),
    )
