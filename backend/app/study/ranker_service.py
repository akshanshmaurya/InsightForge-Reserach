"""Singleton ranker orchestration service for study participant preparation."""

from __future__ import annotations

import asyncio
from datetime import datetime
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from sqlalchemy.orm import Session

from ..database import SessionLocal
from ..models.db_models import RankerOutput, RankerRun, StudyParticipant
from ..rankers.base import ArticleView, RankedItem, UserProfile, load_pool_articles
from ..rankers.embedding_ranker import DEFAULT_EMBEDDING_CACHE_DIR, EmbeddingRanker
from ..rankers.llm_client import PROVIDER_API_KEY_ENV, get_study_env
from ..rankers.llm_ranker import DEFAULT_LLM_CACHE_DIR, LLMRanker, _RequestPacer
from ..rankers.rules_ranker import RulesRanker
from .review_set import build_review_set
from .text import build_participant_profile

logger = logging.getLogger(__name__)

DEFAULT_STUDY_SNAPSHOT_ID = "pool_dev"
DEFAULT_LLM_MAX_CONCURRENCY = 4

_SECRET_PATTERN_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{8,}|Bearer\s+\S+)",
    re.IGNORECASE,
)


def _sanitize_error_detail(exc: BaseException) -> str:
    """Produce a short diagnostic message without exposing provider API keys."""
    msg = f"{type(exc).__name__}: {exc}".strip()
    for env_name in set(PROVIDER_API_KEY_ENV.values()) | {"JWT_SECRET_KEY", "DEMO_USER_PASSWORD"}:
        secret = get_study_env(env_name)
        if secret:
            msg = msg.replace(secret, "[REDACTED]")
    msg = _SECRET_PATTERN_RE.sub("[REDACTED]", msg)
    collapsed = " ".join(msg.split())
    return collapsed[:500]


class _CountingSemaphore:
    """Async semaphore wrapper that records peak concurrent acquisitions cleanly."""

    def __init__(self, inner: asyncio.Semaphore, service: "RankerService") -> None:
        self._inner = inner
        self._service = service

    async def __aenter__(self) -> "_CountingSemaphore":
        await self._inner.acquire()
        self._service._on_llm_slot_enter()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self._service._on_llm_slot_exit()
        finally:
            self._inner.release()


class RankerService:
    """Singleton service coordinating snapshot caching, model preloading, and participant prep."""

    def __init__(
        self,
        *,
        session_factory: Optional[Callable[[], Session]] = None,
        snapshot_id: Optional[str] = None,
        max_concurrency: Optional[int] = None,
        min_interval_seconds: Optional[float] = None,
        embedding_cache_dir: Optional[Path] = None,
        llm_cache_dir: Optional[Path] = None,
        rules_ranker_factory: Optional[Callable[[], Any]] = None,
        embedding_ranker_factory: Optional[Callable[[], Any]] = None,
        llm_ranker_factory: Optional[Callable[[], Any]] = None,
        llm_client: Optional[Any] = None,
    ) -> None:
        self._session_factory = session_factory
        self._configured_snapshot_id = snapshot_id
        self._configured_max_concurrency = max_concurrency
        self._configured_min_interval = min_interval_seconds
        self._embedding_cache_dir = embedding_cache_dir or DEFAULT_EMBEDDING_CACHE_DIR
        self._llm_cache_dir = llm_cache_dir or DEFAULT_LLM_CACHE_DIR
        self._rules_ranker_factory = rules_ranker_factory
        self._embedding_ranker_factory = embedding_ranker_factory
        self._llm_ranker_factory = llm_ranker_factory
        self._injected_llm_client = llm_client

        self._snapshots: Dict[str, List[ArticleView]] = {}
        self.default_snapshot_id: Optional[str] = None
        self._embedding_encoder: Any = None
        self._embedding_lock = threading.Lock()

        self._sem_loop: Optional[asyncio.AbstractEventLoop] = None
        self._raw_semaphore: Optional[asyncio.Semaphore] = None
        self._pacer_loop: Optional[asyncio.AbstractEventLoop] = None
        self._shared_pacer: Optional[_RequestPacer] = None

        self._active_llm_calls = 0
        self.peak_llm_concurrency = 0
        self._background_tasks: set[asyncio.Task[Any]] = set()

    def _open_session(self) -> Session:
        factory = self._session_factory or SessionLocal
        return factory()

    def _resolve_snapshot_id(self, snapshot_id: Optional[str] = None) -> str:
        raw = (
            snapshot_id
            or self._configured_snapshot_id
            or os.getenv("STUDY_SNAPSHOT_ID", "")
            or DEFAULT_STUDY_SNAPSHOT_ID
        )
        return raw.strip() or DEFAULT_STUDY_SNAPSHOT_ID

    def _resolve_max_concurrency(self) -> int:
        if self._configured_max_concurrency is not None:
            return max(1, int(self._configured_max_concurrency))
        raw = os.getenv("STUDY_LLM_MAX_CONCURRENCY", "").strip()
        if raw:
            return max(1, int(raw))
        return DEFAULT_LLM_MAX_CONCURRENCY

    def _resolve_min_interval(self) -> float:
        if self._configured_min_interval is not None:
            return max(0.0, float(self._configured_min_interval))
        raw = get_study_env("STUDY_LLM_MIN_INTERVAL_SECONDS")
        return max(0.0, float(raw)) if raw else 0.0

    def _on_llm_slot_enter(self) -> None:
        self._active_llm_calls += 1
        if self._active_llm_calls > self.peak_llm_concurrency:
            self.peak_llm_concurrency = self._active_llm_calls

    def _on_llm_slot_exit(self) -> None:
        self._active_llm_calls = max(0, self._active_llm_calls - 1)

    def reset_concurrency_metrics(self) -> None:
        self._active_llm_calls = 0
        self.peak_llm_concurrency = 0

    def _get_llm_semaphore(self) -> _CountingSemaphore:
        loop = asyncio.get_running_loop()
        if self._raw_semaphore is None or self._sem_loop is not loop:
            self._sem_loop = loop
            self._raw_semaphore = asyncio.Semaphore(self._resolve_max_concurrency())
        return _CountingSemaphore(self._raw_semaphore, self)

    def _get_llm_pacer(self) -> Optional[_RequestPacer]:
        interval = self._resolve_min_interval()
        if interval <= 0.0:
            return None
        loop = asyncio.get_running_loop()
        if self._shared_pacer is None or self._pacer_loop is not loop:
            self._pacer_loop = loop
            self._shared_pacer = _RequestPacer(interval)
        return self._shared_pacer

    def startup(
        self,
        *,
        snapshot_id: Optional[str] = None,
        db: Optional[Session] = None,
        preload_embedding: bool = True,
    ) -> None:
        """Load configured snapshot into memory and preload embedding model once."""
        target_snapshot = self._resolve_snapshot_id(snapshot_id)
        owns_db = db is None
        session = db if db is not None else self._open_session()
        try:
            articles = load_pool_articles(session, target_snapshot)
        except Exception as exc:
            raise RuntimeError(
                f"RankerService startup failed: snapshot '{target_snapshot}' is missing or empty ({exc})."
            ) from exc
        finally:
            if owns_db:
                session.close()

        self._snapshots[target_snapshot] = articles
        self.default_snapshot_id = target_snapshot

        if preload_embedding and self._embedding_encoder is None:
            if self._embedding_ranker_factory is not None:
                emb = self._embedding_ranker_factory()
                getter = getattr(emb, "_get_encoder", None)
                if callable(getter):
                    self._embedding_encoder, _ = getter()
            else:
                emb = EmbeddingRanker(cache_dir=self._embedding_cache_dir)
                self._embedding_encoder, _ = emb._get_encoder()

        logger.info(
            "RankerService startup complete: snapshot=%s articles=%d embedding_preloaded=%s",
            target_snapshot,
            len(articles),
            self._embedding_encoder is not None,
        )

    def _get_snapshot_articles(self, db: Session, snapshot_id: str) -> List[ArticleView]:
        cached = self._snapshots.get(snapshot_id)
        if cached is not None:
            return cached
        articles = load_pool_articles(db, snapshot_id)
        self._snapshots[snapshot_id] = articles
        return articles

    def _run_rules_sync(
        self,
        profile: UserProfile,
        articles: List[ArticleView],
    ) -> Tuple[List[RankedItem], Dict[str, Any]]:
        t0 = time.perf_counter()
        ranker = (
            self._rules_ranker_factory()
            if self._rules_ranker_factory is not None
            else RulesRanker()
        )
        ranked = ranker.rank(profile, articles)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        distinct_scores = len({r.score for r in ranked if r.score is not None})
        cfg = dict(getattr(ranker, "config", {}) or {})
        meta = dict(getattr(ranker, "metadata", {}) or {})
        if not meta:
            meta = {"config": cfg}
        return ranked, {
            "latency_ms": float(
                getattr(ranker, "last_stats", {}).get("latency_ms", latency_ms)
                if hasattr(ranker, "last_stats")
                else latency_ms
            ),
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd": None,
            "provider": None,
            "model_name": None,
            "model_returned": None,
            "prompt_version": None,
            "model_revision": None,
            "parse_failures": 0,
            "distinct_scores": distinct_scores,
            "run_metadata": meta,
        }

    def _run_embedding_sync(
        self,
        profile: UserProfile,
        articles: List[ArticleView],
    ) -> Tuple[List[RankedItem], Dict[str, Any]]:
        with self._embedding_lock:
            if self._embedding_ranker_factory is not None:
                ranker = self._embedding_ranker_factory()
            else:
                ranker = EmbeddingRanker(
                    encoder=self._embedding_encoder,
                    cache_dir=self._embedding_cache_dir,
                )
            ranked = ranker.rank(profile, articles)
            if self._embedding_encoder is None and getattr(ranker, "_encoder", None) is not None:
                self._embedding_encoder = ranker._encoder

        stats = dict(getattr(ranker, "last_stats", {}) or {})
        meta = dict(getattr(ranker, "metadata", {}) or {})
        distinct_scores = len({r.score for r in ranked if r.score is not None})
        return ranked, {
            "latency_ms": float(stats.get("latency_ms", 0.0)),
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd": None,
            "provider": None,
            "model_name": meta.get("model_name"),
            "model_returned": None,
            "prompt_version": None,
            "model_revision": meta.get("model_revision"),
            "parse_failures": 0,
            "distinct_scores": distinct_scores,
            "run_metadata": {**meta, **stats},
        }

    async def _run_llm_async(
        self,
        profile: UserProfile,
        articles: List[ArticleView],
    ) -> Tuple[List[RankedItem], Dict[str, Any]]:
        semaphore = self._get_llm_semaphore()
        pacer = self._get_llm_pacer()
        close_client = True

        if self._llm_ranker_factory is not None:
            ranker = self._llm_ranker_factory()
        elif self._injected_llm_client is not None:
            ranker = LLMRanker(
                client=self._injected_llm_client,
                cache_dir=self._llm_cache_dir,
            )
            close_client = False
        else:
            ranker = LLMRanker(cache_dir=self._llm_cache_dir)

        rank_async_fn = getattr(ranker, "rank_async", None)
        if callable(rank_async_fn):
            ranked = await rank_async_fn(
                profile,
                articles,
                semaphore=semaphore,
                pacer=pacer,
                close_client=close_client,
            )
        else:
            async with semaphore:
                ranked = await asyncio.to_thread(ranker.rank, profile, articles)

        stats = dict(getattr(ranker, "last_stats", {}) or {})
        meta = dict(getattr(ranker, "metadata", {}) or {})
        distinct_scores = int(
            stats.get(
                "distinct_scores",
                len({r.score for r in ranked if r.score is not None}),
            )
        )
        return ranked, {
            "latency_ms": float(stats.get("latency_ms", 0.0)),
            "tokens_in": int(stats.get("tokens_in", 0)),
            "tokens_out": int(stats.get("tokens_out", 0)),
            "cost_usd": stats.get("cost_usd"),
            "provider": meta.get("provider"),
            "model_name": meta.get("model_requested") or meta.get("model_name"),
            "model_returned": meta.get("model_returned"),
            "prompt_version": meta.get("prompt_version"),
            "model_revision": None,
            "parse_failures": int(stats.get("parse_failures", 0)),
            "distinct_scores": distinct_scores,
            "run_metadata": {
                **meta,
                **stats,
                "flagged_article_ids": list(getattr(ranker, "flagged_article_ids", ()) or ()),
            },
        }

    async def prepare_participant(self, participant_id: str) -> StudyParticipant:
        """Prepare rules/embedding/llm rankings and build review items for a participant."""
        db = self._open_session()
        try:
            participant = (
                db.query(StudyParticipant)
                .filter(StudyParticipant.id == participant_id)
                .first()
            )
            if participant is None:
                raise ValueError(f"Participant '{participant_id}' not found.")

            snapshot_id = participant.snapshot_id
            profile = build_participant_profile(participant.interests, participant.need_text)
            participant.status = "preparing"
            participant.status_detail = None
            db.commit()

            articles = self._get_snapshot_articles(db, snapshot_id)
        except ValueError:
            db.close()
            raise
        except Exception as exc:
            detail = _sanitize_error_detail(exc)
            try:
                p = (
                    db.query(StudyParticipant)
                    .filter(StudyParticipant.id == participant_id)
                    .first()
                )
                if p is not None:
                    p.status = "failed"
                    p.status_detail = detail
                    db.commit()
                    db.refresh(p)
                    db.expunge(p)
                    return p
            finally:
                db.close()
            raise
        finally:
            try:
                db.close()
            except Exception:
                pass

        try:
            results = await asyncio.gather(
                asyncio.to_thread(self._run_rules_sync, profile, articles),
                asyncio.to_thread(self._run_embedding_sync, profile, articles),
                self._run_llm_async(profile, articles),
                return_exceptions=True,
            )
            for item in results:
                if isinstance(item, BaseException):
                    raise item

            rules_ranked, rules_info = results[0]
            emb_ranked, emb_info = results[1]
            llm_ranked, llm_info = results[2]

            all_runs = [
                ("rules", rules_ranked, rules_info),
                ("embedding", emb_ranked, emb_info),
                ("llm", llm_ranked, llm_info),
            ]
        except Exception as exc:
            detail = _sanitize_error_detail(exc)
            logger.error("prepare_participant failed participant_id=%s detail=%s", participant_id, detail)
            fail_db = self._open_session()
            try:
                p = (
                    fail_db.query(StudyParticipant)
                    .filter(StudyParticipant.id == participant_id)
                    .first()
                )
                if p is None:
                    raise ValueError(f"Participant '{participant_id}' not found.") from exc
                p.status = "failed"
                p.status_detail = detail
                fail_db.commit()
                fail_db.refresh(p)
                fail_db.expunge(p)
                return p
            finally:
                fail_db.close()

        write_db = self._open_session()
        try:
            participant = (
                write_db.query(StudyParticipant)
                .filter(StudyParticipant.id == participant_id)
                .first()
            )
            if participant is None:
                raise ValueError(f"Participant '{participant_id}' not found.")

            for ranker_name, ranked_list, info in all_runs:
                write_db.add(
                    RankerRun(
                        id=f"rrun_{uuid.uuid4().hex[:12]}",
                        participant_id=participant_id,
                        ranker=ranker_name,
                        latency_ms=info["latency_ms"],
                        tokens_in=info["tokens_in"],
                        tokens_out=info["tokens_out"],
                        cost_usd=info["cost_usd"],
                        provider=info["provider"],
                        model_name=info["model_name"],
                        model_returned=info["model_returned"],
                        prompt_version=info["prompt_version"],
                        model_revision=info["model_revision"],
                        parse_failures=info["parse_failures"],
                        distinct_scores=info["distinct_scores"],
                        run_metadata=info["run_metadata"],
                    )
                )
                for item in ranked_list:
                    write_db.add(
                        RankerOutput(
                            id=f"rout_{uuid.uuid4().hex[:12]}",
                            participant_id=participant_id,
                            ranker=ranker_name,
                            article_id=item.article_id,
                            score=item.score,
                            rank=item.rank,
                        )
                    )

            write_db.flush()
            build_review_set(participant_id, db=write_db, commit=False)

            participant.status = "ready"
            participant.status_detail = None
            participant.ready_at = datetime.utcnow()
            write_db.commit()
            write_db.refresh(participant)
            write_db.expunge(participant)
            return participant
        except Exception as exc:
            write_db.rollback()
            detail = _sanitize_error_detail(exc)
            logger.error("prepare_participant persist failed participant_id=%s detail=%s", participant_id, detail)
            p = (
                write_db.query(StudyParticipant)
                .filter(StudyParticipant.id == participant_id)
                .first()
            )
            if p is not None:
                p.status = "failed"
                p.status_detail = detail
                write_db.commit()
                write_db.refresh(p)
                write_db.expunge(p)
                return p
            raise
        finally:
            write_db.close()

    def schedule_prepare_participant(self, participant_id: str) -> asyncio.Task[StudyParticipant]:
        """Schedule participant preparation on the active event loop without blocking it."""
        task = asyncio.create_task(self.prepare_participant(participant_id))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task


ranker_service = RankerService()
