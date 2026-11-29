"""Summary enrichment for live RSS candidates in STUDY_MODE.

Extraction precedence for short RSS summaries (< 200 characters):
1. Existing RSS summary (>= 200 chars after cleaning) -> ``"rss"``
2. Feed ``content:encoded`` / Atom ``content`` -> ``"content_encoded"``
3. Fetched article page ``og:description`` / ``meta[name=description]`` -> ``"page_meta"``
4. Fetched article page ``<article>`` / ``<p>`` paragraphs -> ``"page_text"``

Fetched pages are cached on disk under ``study/cache/`` (keyed by URL SHA-256),
fetched with concurrency <= 4, timeout 8s, redirect following, and <= 1 req/sec/domain.
"""

import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

from bs4 import BeautifulSoup
import httpx

from .text_utils import clean_text

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_CACHE_DIR = REPO_ROOT / "study" / "cache"

USER_AGENT = "InsightForge-StudyBot/1.0 (Academic Research Study)"

BOILERPLATE_PATTERNS = [
    re.compile(r"the post\b.*?\bappeared first on\b.*?(?:\.|$)", re.IGNORECASE),
    re.compile(r"\bappeared first on\b.*?(?:\.|$)", re.IGNORECASE),
    re.compile(r"(?:\bcontinue reading\b|\bread more\b|\bmore…|\bmore\.\.\.)\s*$", re.IGNORECASE),
    re.compile(r"\b(we use cookies|accept(?: all)? cookies|cookie policy|manage cookie preferences)\b[^.]*(?:\.|$)", re.IGNORECASE),
    re.compile(r"\b(subscribe to our newsletter|sign up for our newsletter|already a subscriber\?)\b[^.]*(?:\.|$)", re.IGNORECASE),
]

BLOCKED_MARKERS = (
    "before you continue to google",
    "attention required! | cloudflare",
    "just a moment...",
    "verify you are human",
    "please enable cookies",
    "enable javascript and cookies to continue",
    "are you a robot",
    "please complete the security check",
    "pardon our interruption",
    "403 forbidden",
    "access to this page has been denied",
)

BLOCKED_DOMAINS = (
    "consent.google.com",
    "consent.yahoo.com",
)


def clean_summary_text(raw_text: str, max_chars: int = 600) -> str:
    """Strip HTML tags, normalize whitespace, remove boilerplate, and trim cleanly."""
    if not raw_text:
        return ""
    if "<" in raw_text and ">" in raw_text:
        text = BeautifulSoup(raw_text, "html.parser").get_text(" ", strip=True)
    else:
        text = raw_text

    text = text.replace("\xa0", " ")
    for pat in BOILERPLATE_PATTERNS:
        text = pat.sub("", text)
    text = clean_text(text).strip(" \t\r\n-–—|")

    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > int(max_chars * 0.7):
        truncated = truncated[:last_space]
    return truncated.rstrip(" ,;:-")


def is_blocked_or_consent(status_code: int, final_url: str, html_text: str) -> bool:
    """Detect HTTP error blocks, CAPTCHA gates, and cookie consent walls."""
    if status_code >= 400:
        return True
    parsed = urlparse(final_url or "")
    if any(bdom in (parsed.netloc or "").lower() for bdom in BLOCKED_DOMAINS):
        return True

    low = (html_text or "")[:12000].lower()
    if any(marker in low for marker in BLOCKED_MARKERS):
        return True

    if len(low.strip()) < 150 and "consent" in low:
        return True
    return False


def extract_from_html(html_text: str, min_chars: int = 200, max_chars: int = 600) -> tuple[str, Optional[str]]:
    """Extract summary from og:description/meta description or article paragraphs."""
    soup = BeautifulSoup(html_text, "html.parser")

    meta_candidates: List[str] = []
    for attr_name, attr_val in (
        ("property", "og:description"),
        ("name", "description"),
        ("name", "twitter:description"),
    ):
        tag = soup.find("meta", attrs={attr_name: attr_val})
        if tag and tag.get("content"):
            meta_candidates.append(str(tag["content"]))

    for raw_meta in meta_candidates:
        cleaned_meta = clean_summary_text(raw_meta, max_chars=max_chars)
        if len(cleaned_meta) >= min_chars:
            return cleaned_meta, "page_meta"

    article_el = soup.find("article")
    paragraphs = article_el.find_all("p") if article_el else []
    collected_parts: List[str] = []
    total_len = 0

    for p_el in paragraphs:
        p_text = clean_summary_text(p_el.get_text(" ", strip=True), max_chars=max_chars)
        if len(p_text) < 40:
            continue
        collected_parts.append(p_text)
        total_len += len(p_text) + 1
        if total_len >= max_chars:
            break

    if total_len < min_chars:
        collected_parts = []
        total_len = 0
        for p_el in soup.find_all("p"):
            p_text = clean_summary_text(p_el.get_text(" ", strip=True), max_chars=max_chars)
            if len(p_text) < 40:
                continue
            collected_parts.append(p_text)
            total_len += len(p_text) + 1
            if total_len >= max_chars:
                break

    if collected_parts:
        joined = clean_summary_text(" ".join(collected_parts), max_chars=max_chars)
        if joined:
            return joined, "page_text"

    # Fall back to shorter meta if neither article nor p produced text
    for raw_meta in meta_candidates:
        cleaned_meta = clean_summary_text(raw_meta, max_chars=max_chars)
        if cleaned_meta:
            return cleaned_meta, "page_meta"

    return "", None


class _DomainRateLimiter:
    """Enforces at most 1 request per `min_interval` seconds per domain."""

    def __init__(self, min_interval: float = 1.0):
        self.min_interval = min_interval
        self._locks: Dict[str, asyncio.Lock] = {}
        self._last_request: Dict[str, float] = {}

    async def wait(self, url: str) -> None:
        domain = (urlparse(url).netloc or "default").lower()
        lock = self._locks.setdefault(domain, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            last = self._last_request.get(domain)
            if last is not None:
                delay = self.min_interval - (now - last)
                if delay > 0:
                    await asyncio.sleep(delay)
            self._last_request[domain] = time.monotonic()


class SummaryEnricher:
    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        min_summary_chars: int = 200,
        max_summary_chars: int = 600,
        max_concurrency: int = 4,
        min_domain_interval: float = 1.0,
        timeout: float = 8.0,
        client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.min_summary_chars = min_summary_chars
        self.max_summary_chars = max_summary_chars
        self.max_concurrency = min(4, max(1, max_concurrency))
        self.min_domain_interval = min_domain_interval
        self.timeout = timeout
        self.client_factory = client_factory

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, url: str) -> Optional[Dict[str, Any]]:
        path = self._cache_path(url)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None

    def _write_cache(self, url: str, payload: Dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_path(url)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)

    def _create_client(self) -> httpx.AsyncClient:
        if self.client_factory is not None:
            return self.client_factory()
        return httpx.AsyncClient(
            follow_redirects=True,
            timeout=self.timeout,
            headers={"User-Agent": USER_AGENT},
        )

    async def _fetch_page_summary(
        self,
        url: str,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        rate_limiter: _DomainRateLimiter,
    ) -> Dict[str, Any]:
        cached = self._read_cache(url)
        if cached is not None:
            return {**cached, "cache_hit": True}

        async with semaphore:
            await rate_limiter.wait(url)
            try:
                resp = await client.get(url, timeout=self.timeout, follow_redirects=True)
                final_url = str(resp.url) if getattr(resp, "url", None) else url
                html_text = resp.text or ""
                if is_blocked_or_consent(resp.status_code, final_url, html_text):
                    payload = {
                        "url": url,
                        "final_url": final_url,
                        "status_code": resp.status_code,
                        "blocked": True,
                        "summary": "",
                        "summary_source": None,
                        "cached_at": datetime.now(timezone.utc).isoformat(),
                    }
                    self._write_cache(url, payload)
                    return {**payload, "cache_hit": False}

                extracted, source_kind = extract_from_html(
                    html_text,
                    min_chars=self.min_summary_chars,
                    max_chars=self.max_summary_chars,
                )
                payload = {
                    "url": url,
                    "final_url": final_url,
                    "status_code": resp.status_code,
                    "blocked": False,
                    "summary": extracted,
                    "summary_source": source_kind,
                    "cached_at": datetime.now(timezone.utc).isoformat(),
                }
                self._write_cache(url, payload)
                return {**payload, "cache_hit": False}
            except Exception as exc:
                payload = {
                    "url": url,
                    "final_url": url,
                    "status_code": None,
                    "blocked": True,
                    "error": type(exc).__name__,
                    "summary": "",
                    "summary_source": None,
                    "cached_at": datetime.now(timezone.utc).isoformat(),
                }
                self._write_cache(url, payload)
                return {**payload, "cache_hit": False}

    async def enrich_articles(self, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Enrich articles whose RSS summary is shorter than min_summary_chars."""
        semaphore = asyncio.Semaphore(self.max_concurrency)
        rate_limiter = _DomainRateLimiter(min_interval=self.min_domain_interval)

        enriched: List[Dict[str, Any]] = [dict(art) for art in articles]
        to_fetch_indices: List[int] = []

        for idx, art in enumerate(enriched):
            cleaned_rss = clean_summary_text(art.get("summary") or "", max_chars=self.max_summary_chars)
            if len(cleaned_rss) >= self.min_summary_chars:
                art["summary"] = cleaned_rss
                art["summary_source"] = "rss"
                art["page_blocked"] = False
                continue

            content_encoded = clean_summary_text(
                art.get("content_encoded") or "",
                max_chars=self.max_summary_chars,
            )
            if len(content_encoded) >= self.min_summary_chars:
                art["summary"] = content_encoded
                art["summary_source"] = "content_encoded"
                art["page_blocked"] = False
                continue

            url = (art.get("url") or "").strip()
            if url.startswith(("http://", "https://")):
                to_fetch_indices.append(idx)
            else:
                art["summary"] = cleaned_rss
                art["summary_source"] = "rss" if cleaned_rss else None
                art["page_blocked"] = False

        if to_fetch_indices:
            async with self._create_client() as client:
                tasks = [
                    self._fetch_page_summary(
                        enriched[idx]["url"],
                        client=client,
                        semaphore=semaphore,
                        rate_limiter=rate_limiter,
                    )
                    for idx in to_fetch_indices
                ]
                results = await asyncio.gather(*tasks)

            for idx, res in zip(to_fetch_indices, results):
                art = enriched[idx]
                if res.get("blocked"):
                    art["page_blocked"] = True
                    art["summary"] = ""
                    art["summary_source"] = None
                else:
                    art["page_blocked"] = False
                    if res.get("summary"):
                        art["summary"] = res["summary"]
                        art["summary_source"] = res.get("summary_source")
                    else:
                        art["summary"] = clean_summary_text(
                            art.get("summary") or "",
                            max_chars=self.max_summary_chars,
                        )
                        art["summary_source"] = "rss" if art["summary"] else None

        return enriched
