"""Pointwise LLM-judge ranker for the research study."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Coroutine, Dict, List, Optional, Tuple, TypeVar
import uuid

import yaml

from .base import ArticleView, RankedItem, Ranker, UserProfile, register_ranker
from .llm_client import StudyLLMClient, get_study_env

logger = logging.getLogger(__name__)

EPOCH_UTC = datetime(1970, 1, 1)

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_LLM_CACHE_DIR = REPO_ROOT / "study" / "cache" / "llm"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_PRICES_PATH = Path(__file__).resolve().parent / "llm_prices.yaml"
PROMPT_VERSION = "v2"
DEFAULT_PROMPT_VERSION = "need_judge_v2"
DEFAULT_CONCURRENCY = 4

_PLACEHOLDER_RE = re.compile(
    r"\{(interests|need_text|title|industry|source|published_date|summary)\}"
)
_UNTRUSTED_TAG_RE = re.compile(r"</?(article|person)>", re.IGNORECASE)
_CODE_FENCE_START_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*")
_CODE_FENCE_END_RE = re.compile(r"\s*```\s*$")

_T = TypeVar("_T")


def _to_naive_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _sanitize_untrusted_text(value: str) -> str:
    """Prevent untrusted text from breaking out of <article> or <person> delimiters."""
    return _UNTRUSTED_TAG_RE.sub(lambda m: f"[{m.group(0)[1:-1]}]", value or "")


def _fallback_article_hash(article: ArticleView) -> str:
    payload = json.dumps(
        {
            "id": article.id,
            "title": article.title,
            "summary": article.summary,
            "source": article.source,
            "industry": article.industry,
            "published_date": article.published_date.isoformat() if article.published_date else "",
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _profile_hash(profile: UserProfile) -> str:
    payload = json.dumps(
        {
            "interests": list(profile.interests),
            "need_text": profile.need_text,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_key(
    *,
    provider: str,
    model: str,
    prompt_version: str,
    prof_hash: str,
    article_hash: str,
) -> str:
    raw = json.dumps(
        {
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "profile_hash": prof_hash,
            "content_hash": article_hash,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_prompt_template(
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    prompts_dir: Path = PROMPTS_DIR,
) -> Tuple[str, str]:
    """Load [SYSTEM] and [USER] templates from a versioned prompt file."""
    path = prompts_dir / f"{prompt_version}.txt"
    if not path.exists() and not prompt_version.startswith("need_judge_"):
        prefixed = prompts_dir / f"need_judge_{prompt_version}.txt"
        if prefixed.exists():
            path = prefixed
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    text = path.read_text(encoding="utf-8")
    if "[SYSTEM]" not in text or "[USER]" not in text:
        raise ValueError(f"Prompt template {path} must contain [SYSTEM] and [USER] sections.")
    after_sys = text.split("[SYSTEM]", 1)[1]
    system_part, user_part = after_sys.split("[USER]", 1)
    return system_part.strip(), user_part.strip()


def render_user_prompt(
    user_template: str,
    profile: UserProfile,
    article: ArticleView,
) -> str:
    """Substitute sanitized profile and untrusted article fields in a single pass."""
    published_str = article.published_date.isoformat() if article.published_date else "unknown"
    safe_interests = [_sanitize_untrusted_text(i) for i in (profile.interests or []) if i]
    safe_need = _sanitize_untrusted_text((profile.need_text or "").strip()) or "none stated"
    values = {
        "interests": ", ".join(safe_interests) if safe_interests else "none stated",
        "need_text": safe_need,
        "title": _sanitize_untrusted_text(article.title),
        "industry": _sanitize_untrusted_text(article.industry),
        "source": _sanitize_untrusted_text(article.source),
        "published_date": _sanitize_untrusted_text(published_str),
        "summary": _sanitize_untrusted_text(article.summary),
    }
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], user_template)


def parse_need_judge_response(raw_text: str) -> Tuple[int, str]:
    """Extract and validate {"need_score": int(0..100), "reason": str} from model output."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty LLM response")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_START_RE.sub("", cleaned, count=1)
        cleaned = _CODE_FENCE_END_RE.sub("", cleaned, count=1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        first_brace = cleaned.find("{")
        if first_brace == -1:
            raise ValueError("No JSON object found in LLM response") from None
        try:
            parsed, _ = json.JSONDecoder().raw_decode(cleaned, idx=first_brace)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON object in LLM response: {exc.msg}") from None

    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON is not an object")
    if "need_score" not in parsed:
        raise ValueError("Missing 'need_score' field")

    score = parsed["need_score"]
    if isinstance(score, bool) or not isinstance(score, int):
        raise ValueError(f"need_score must be an int, got {type(score).__name__}")
    if score < 0 or score > 100:
        raise ValueError(f"need_score out of 0..100 range: {score}")

    raw_reason = parsed.get("reason", "")
    if raw_reason is None:
        reason = ""
    elif isinstance(raw_reason, str):
        reason = " ".join(raw_reason.split())
    else:
        raise ValueError(f"reason must be a string, got {type(raw_reason).__name__}")

    return score, reason


def load_token_prices(
    prices_path: Path,
    model_requested: str,
    model_returned: Optional[str] = None,
    provider: Optional[str] = None,
) -> Optional[Tuple[float, float]]:
    """Return (input_usd_per_million, output_usd_per_million) or None if unconfigured."""
    if not prices_path.exists():
        return None
    data = yaml.safe_load(prices_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return None

    in_price = data.get("input_usd_per_million")
    out_price = data.get("output_usd_per_million")

    # 1) Support <provider>: { <model>: {input_usd_per_million, output_usd_per_million} }
    if provider and isinstance(data.get(provider), dict):
        prov_cfg = data[provider]
        if "input_usd_per_million" in prov_cfg:
            in_price = prov_cfg["input_usd_per_million"]
        if "output_usd_per_million" in prov_cfg:
            out_price = prov_cfg["output_usd_per_million"]
        for candidate in (model_returned, model_requested):
            if candidate and isinstance(prov_cfg.get(candidate), dict):
                entry = prov_cfg[candidate]
                if "input_usd_per_million" in entry:
                    in_price = entry["input_usd_per_million"]
                if "output_usd_per_million" in entry:
                    out_price = entry["output_usd_per_million"]
                break

    # 2) Also support models: { <model>: {input_usd_per_million, output_usd_per_million} }
    models_cfg = data.get("models")
    if isinstance(models_cfg, dict):
        for candidate in (model_returned, model_requested):
            if candidate and isinstance(models_cfg.get(candidate), dict):
                entry = models_cfg[candidate]
                if "input_usd_per_million" in entry:
                    in_price = entry["input_usd_per_million"]
                if "output_usd_per_million" in entry:
                    out_price = entry["output_usd_per_million"]
                break

    if in_price is None or out_price is None:
        return None
    return float(in_price), float(out_price)


def compute_cost_usd(
    tokens_in: int,
    tokens_out: int,
    prices: Optional[Tuple[float, float]],
) -> Optional[float]:
    if prices is None:
        return None
    in_per_m, out_per_m = prices
    return round((tokens_in * in_per_m + tokens_out * out_per_m) / 1_000_000.0, 6)


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class _RequestPacer:
    """Spaces live LLM request starts by min_interval_seconds without slowing cache hits."""

    def __init__(self, min_interval_seconds: float) -> None:
        self.min_interval = max(0.0, float(min_interval_seconds))
        self._lock = asyncio.Lock()
        self._next_ready = 0.0

    async def wait_turn(self) -> None:
        if self.min_interval <= 0.0:
            return
        async with self._lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            if now < self._next_ready:
                await asyncio.sleep(self._next_ready - now)
                now = loop.time()
            self._next_ready = now + self.min_interval


@dataclass
class _ArticleEvalOutcome:
    article: ArticleView
    score: Optional[int]
    reason: str
    flagged: bool
    tokens_in: int
    tokens_out: int
    call_latencies_ms: List[float]
    parse_failures: int
    cache_hit: bool
    model_returned: Optional[str]


class LLMRanker(Ranker):
    """Pointwise LLM-judge ranker pinned to one provider and model."""

    name = "llm"

    def __init__(
        self,
        client: Optional[StudyLLMClient] = None,
        *,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        cache_dir: Optional[Path] = None,
        prices_path: Optional[Path] = None,
        prompts_dir: Optional[Path] = None,
        concurrency: int = DEFAULT_CONCURRENCY,
        min_interval_seconds: Optional[float] = None,
    ) -> None:
        self._client = client if client is not None else StudyLLMClient()
        self.prompt_version = prompt_version
        self._cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_LLM_CACHE_DIR
        self._prices_path = Path(prices_path) if prices_path is not None else DEFAULT_PRICES_PATH
        self._prompts_dir = Path(prompts_dir) if prompts_dir is not None else PROMPTS_DIR
        self.concurrency = max(1, int(concurrency))
        if min_interval_seconds is not None:
            self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        else:
            raw_interval = get_study_env("STUDY_LLM_MIN_INTERVAL_SECONDS")
            self.min_interval_seconds = max(0.0, float(raw_interval)) if raw_interval else 0.0

        self._system_prompt, self._user_template = load_prompt_template(
            prompt_version=self.prompt_version,
            prompts_dir=self._prompts_dir,
        )

        self.metadata: Dict[str, Any] = {
            "provider": self._client.provider,
            "model_requested": self._client.model,
            "model_returned": None,
            "prompt_version": self.prompt_version,
        }
        self.last_stats: Dict[str, Any] = {}
        self.last_reasons: Dict[str, str] = {}
        self.flagged_article_ids: List[str] = []

    def _read_cache(
        self,
        *,
        key: str,
        prof_hash: str,
        art_hash: str,
    ) -> Optional[Dict[str, Any]]:
        path = self._cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        expected = {
            "provider": self._client.provider,
            "model_requested": self._client.model,
            "prompt_version": self.prompt_version,
            "profile_hash": prof_hash,
            "content_hash": art_hash,
        }
        if any(payload.get(k) != v for k, v in expected.items()):
            return None
        score = payload.get("need_score")
        if isinstance(score, bool) or not isinstance(score, int) or score < 0 or score > 100:
            return None
        return payload

    def _write_cache(self, *, key: str, payload: Dict[str, Any]) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        target = self._cache_dir / f"{key}.json"
        tmp = self._cache_dir / f"{key}.{uuid.uuid4().hex}.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)

    async def _evaluate_article(
        self,
        semaphore: asyncio.Semaphore,
        pacer: _RequestPacer,
        profile: UserProfile,
        prof_hash: str,
        article: ArticleView,
    ) -> _ArticleEvalOutcome:
        art_hash = article.content_hash or _fallback_article_hash(article)
        key = _cache_key(
            provider=self._client.provider,
            model=self._client.model,
            prompt_version=self.prompt_version,
            prof_hash=prof_hash,
            article_hash=art_hash,
        )

        cached = self._read_cache(key=key, prof_hash=prof_hash, art_hash=art_hash)
        if cached is not None:
            return _ArticleEvalOutcome(
                article=article,
                score=int(cached["need_score"]),
                reason=str(cached.get("reason") or ""),
                flagged=False,
                tokens_in=int(cached.get("tokens_in") or 0),
                tokens_out=int(cached.get("tokens_out") or 0),
                call_latencies_ms=[],
                parse_failures=0,
                cache_hit=True,
                model_returned=(
                    str(cached["model_returned"]) if cached.get("model_returned") else None
                ),
            )

        user_prompt = render_user_prompt(self._user_template, profile, article)
        total_in = 0
        total_out = 0
        latencies: List[float] = []
        parse_failures = 0
        model_returned: Optional[str] = None

        for attempt in range(2):
            await pacer.wait_turn()
            async with semaphore:
                res = await self._client.complete(system=self._system_prompt, user=user_prompt)
            total_in += int(res.tokens_in or 0)
            total_out += int(res.tokens_out or 0)
            latencies.append(float(res.latency_ms))
            if res.model_returned:
                model_returned = res.model_returned
            try:
                score, reason = parse_need_judge_response(res.text)
                payload = {
                    "provider": self._client.provider,
                    "model_requested": self._client.model,
                    "model_returned": model_returned or self._client.model,
                    "prompt_version": self.prompt_version,
                    "profile_hash": prof_hash,
                    "content_hash": art_hash,
                    "need_score": score,
                    "reason": reason,
                    "tokens_in": total_in,
                    "tokens_out": total_out,
                    "latency_ms": round(sum(latencies), 2),
                }
                self._write_cache(key=key, payload=payload)
                return _ArticleEvalOutcome(
                    article=article,
                    score=score,
                    reason=reason,
                    flagged=False,
                    tokens_in=total_in,
                    tokens_out=total_out,
                    call_latencies_ms=latencies,
                    parse_failures=parse_failures,
                    cache_hit=False,
                    model_returned=model_returned,
                )
            except ValueError:
                parse_failures += 1
                if attempt == 0:
                    continue

        logger.warning(
            "LLMRanker parse failure persisted after retry for article_id=%s; flagging score=None",
            article.id,
        )
        return _ArticleEvalOutcome(
            article=article,
            score=None,
            reason="",
            flagged=True,
            tokens_in=total_in,
            tokens_out=total_out,
            call_latencies_ms=latencies,
            parse_failures=parse_failures,
            cache_hit=False,
            model_returned=model_returned,
        )

    async def rank_async(
        self,
        profile: UserProfile,
        articles: List[ArticleView],
        *,
        semaphore: Optional[Any] = None,
        pacer: Optional[_RequestPacer] = None,
        close_client: bool = True,
    ) -> List[RankedItem]:
        """Score and rank all articles asynchronously, optionally sharing semaphore/pacer."""
        started = time.perf_counter()
        if not articles:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            prices = load_token_prices(
                self._prices_path,
                self._client.model,
                provider=self._client.provider,
            )
            self.metadata["model_returned"] = None
            self.last_reasons = {}
            self.flagged_article_ids = []
            self.last_stats = {
                "latency_ms": elapsed_ms,
                "per_call_latency_ms_mean": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": compute_cost_usd(0, 0, prices),
                "parse_failures": 0,
                "failures": 0,
                "cache_hits": 0,
                "cache_misses": 0,
                "distinct_scores": 0,
            }
            return []

        prof_hash = _profile_hash(profile)
        active_sem = semaphore if semaphore is not None else asyncio.Semaphore(self.concurrency)
        active_pacer = pacer if pacer is not None else _RequestPacer(self.min_interval_seconds)
        try:
            tasks = [
                self._evaluate_article(active_sem, active_pacer, profile, prof_hash, article)
                for article in articles
            ]
            outcomes = list(await asyncio.gather(*tasks))
        finally:
            if close_client:
                aclose = getattr(self._client, "aclose", None)
                if callable(aclose):
                    await aclose()

        return self._finalize_outcomes(outcomes, started)

    def _finalize_outcomes(
        self,
        outcomes: List[_ArticleEvalOutcome],
        started: float,
    ) -> List[RankedItem]:
        outcomes.sort(
            key=lambda out: (
                out.score is None,
                -(out.score if out.score is not None else 0),
                -(
                    (_to_naive_utc(out.article.published_date) or EPOCH_UTC) - EPOCH_UTC
                ).total_seconds(),
                out.article.id,
            )
        )

        ranked: List[RankedItem] = []
        reasons: Dict[str, str] = {}
        flagged_ids: List[str] = []
        all_call_latencies: List[float] = []
        tokens_in = 0
        tokens_out = 0
        parse_failures = 0
        failures = 0
        cache_hits = 0
        cache_misses = 0
        returned_models: List[str] = []

        for idx, out in enumerate(outcomes, start=1):
            score_val: Optional[float] = float(out.score) if out.score is not None else None
            ranked.append(RankedItem(article_id=out.article.id, score=score_val, rank=idx))
            reasons[out.article.id] = out.reason
            if out.flagged:
                flagged_ids.append(out.article.id)
                failures += 1
            tokens_in += out.tokens_in
            tokens_out += out.tokens_out
            parse_failures += out.parse_failures
            all_call_latencies.extend(out.call_latencies_ms)
            if out.cache_hit:
                cache_hits += 1
            else:
                cache_misses += 1
            if out.model_returned and out.model_returned not in returned_models:
                returned_models.append(out.model_returned)

        model_returned = ", ".join(returned_models) if returned_models else None
        self.metadata["model_returned"] = model_returned
        self.last_reasons = reasons
        self.flagged_article_ids = flagged_ids

        prices = load_token_prices(
            self._prices_path,
            self._client.model,
            model_returned=returned_models[0] if returned_models else None,
            provider=self._client.provider,
        )
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        per_call_mean = (
            round(sum(all_call_latencies) / len(all_call_latencies), 2)
            if all_call_latencies
            else 0.0
        )
        distinct_scores = len({item.score for item in ranked if item.score is not None})

        self.last_stats = {
            "latency_ms": total_ms,
            "per_call_latency_ms_mean": per_call_mean,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": compute_cost_usd(tokens_in, tokens_out, prices),
            "parse_failures": parse_failures,
            "failures": failures,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "distinct_scores": distinct_scores,
        }
        return ranked

    def rank(self, profile: UserProfile, articles: List[ArticleView]) -> List[RankedItem]:
        return _run_coro_sync(self.rank_async(profile, articles))


register_ranker("llm", LLMRanker)
