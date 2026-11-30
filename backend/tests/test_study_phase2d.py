"""Unit tests for Phase 2D: study tables, ReviewSet builder, and RankerService."""

import asyncio
from datetime import datetime
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import Base
import app.main as app_main
from app.models.db_models import (
    Article,
    RankerOutput,
    RankerRun,
    Rating,
    ResearchRun,
    ReviewItem,
    StudyParticipant,
    StudyPool,
)
from app.rankers.base import RankedItem
from app.rankers.llm_client import LLMResult
from app.study.ranker_service import RankerService
from app.study.review_set import build_review_set, compute_overlap_counts, get_review_payload
from scripts.reset_db import reset_database


def _make_memory_session_factory():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=eng)
    return eng, sessionmaker(autocommit=False, autoflush=False, bind=eng)


def _seed_pool(db, count: int = 90, snapshot_id: str = "pool_dev") -> List[str]:
    run_id = "run_study_test"
    db.add(ResearchRun(id=run_id, industry="Artificial Intelligence", status="completed", total_articles=count))
    ids: List[str] = []
    for idx in range(1, count + 1):
        aid = f"art_{idx:03d}"
        ids.append(aid)
        db.add(
            Article(
                id=aid,
                run_id=run_id,
                title=f"Article Title {idx:03d}",
                url=f"https://example.com/{aid}",
                source=f"Source {idx % 5}",
                published_date=f"2026-11-{(idx % 28) + 1:02d}T12:00:00Z",
                summary=f"Summary text for article {idx:03d} about technology and markets.",
                industry="Artificial Intelligence",
                credibility_score=0.9,
                is_verified=True,
                tags=["AI"],
                source_type="live",
            )
        )
        db.add(
            StudyPool(
                id=f"sp_{idx:03d}",
                snapshot_id=snapshot_id,
                article_id=aid,
            )
        )
    db.commit()
    return ids


def test_reset_db_creates_all_phase2d_study_tables_and_constraints(tmp_path: Path) -> None:
    db_file = tmp_path / "phase2d_schema.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    eng = create_engine(db_url, connect_args={"check_same_thread": False})
    try:
        reset_database(seed=False, target_engine=eng, database_url=db_url)
        insp = inspect(eng)
        tables = set(insp.get_table_names())
        assert {
            "study_participants",
            "ranker_runs",
            "ranker_outputs",
            "review_items",
            "ratings",
        }.issubset(tables)

        part_cols = {c["name"] for c in insp.get_columns("study_participants")}
        assert {
            "id", "code", "snapshot_id", "interests", "need_text",
            "consent_at", "status", "status_detail", "created_at", "ready_at",
        }.issubset(part_cols)

        run_cols = {c["name"] for c in insp.get_columns("ranker_runs")}
        assert {
            "id", "participant_id", "ranker", "latency_ms", "tokens_in", "tokens_out",
            "cost_usd", "provider", "model_name", "model_returned", "prompt_version",
            "model_revision", "parse_failures", "distinct_scores", "metadata", "created_at",
        }.issubset(run_cols)

        out_cols = {c["name"] for c in insp.get_columns("ranker_outputs")}
        assert {"id", "participant_id", "ranker", "article_id", "score", "rank", "created_at"}.issubset(out_cols)

        rev_cols = {c["name"] for c in insp.get_columns("review_items")}
        assert {
            "id", "participant_id", "article_id", "displayed_position",
            "source_rankers", "is_random_control", "created_at",
        }.issubset(rev_cols)

        rat_cols = {c["name"] for c in insp.get_columns("ratings")}
        assert {
            "id", "participant_id", "article_id", "click_intent",
            "need_score", "headline_seen_at", "rated_at", "created_at",
        }.issubset(rat_cols)

        # Verify all foreign key columns are indexed
        for tbl in ("ranker_runs", "ranker_outputs", "review_items", "ratings"):
            fk_cols = {fk["constrained_columns"][0] for fk in insp.get_foreign_keys(tbl)}
            idx_cols = {idx["column_names"][0] for idx in insp.get_indexes(tbl)}
            assert fk_cols.issubset(idx_cols), f"Unindexed FK in {tbl}: {fk_cols - idx_cols}"

        # Enforce unique(participant_id, article_id) on review_items and ratings
        Session = sessionmaker(bind=eng)
        db = Session()
        try:
            _seed_pool(db, count=2)
            db.add(
                StudyParticipant(
                    id="p1",
                    code="CODE1",
                    snapshot_id="pool_dev",
                    interests=["AI"],
                    need_text="policy",
                    status="created",
                )
            )
            db.commit()

            db.add(
                ReviewItem(
                    id="ri1",
                    participant_id="p1",
                    article_id="art_001",
                    displayed_position=1,
                    source_rankers=["rules"],
                    is_random_control=False,
                )
            )
            db.commit()
            db.add(
                ReviewItem(
                    id="ri2",
                    participant_id="p1",
                    article_id="art_001",
                    displayed_position=2,
                    source_rankers=["llm"],
                    is_random_control=False,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

            db.add(Rating(id="rat1", participant_id="p1", article_id="art_001", need_score=80))
            db.commit()
            db.add(Rating(id="rat2", participant_id="p1", article_id="art_001", need_score=50))
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()
        finally:
            db.close()
    finally:
        eng.dispose()


def _seed_synthetic_outputs(db, pid: str, article_ids: List[str]) -> Dict[str, List[str]]:
    # Known top-10 lists with exact overlaps:
    # 2 items in all 3 (art_001, art_002)
    # 3 items in 2 (art_003 rules+emb, art_004 emb+llm, art_005 rules+llm)
    # 18 items in 1 (6 exclusive per ranker) -> Union size = 2 + 3 + 18 = 23
    tops = {
        "rules": ["art_001", "art_002", "art_003", "art_005", "art_006", "art_007", "art_008", "art_009", "art_010", "art_011"],
        "embedding": ["art_001", "art_002", "art_003", "art_004", "art_012", "art_013", "art_014", "art_015", "art_016", "art_017"],
        "llm": ["art_001", "art_002", "art_004", "art_005", "art_018", "art_019", "art_020", "art_021", "art_022", "art_023"],
    }
    for rname, top_ids in tops.items():
        rest = [aid for aid in article_ids if aid not in top_ids]
        full_order = top_ids + rest
        for pos, aid in enumerate(full_order, start=1):
            db.add(
                RankerOutput(
                    id=f"ro_{pid}_{rname}_{pos}",
                    participant_id=pid,
                    ranker=rname,
                    article_id=aid,
                    score=float(1000 - pos),
                    rank=pos,
                )
            )
    db.commit()
    return tops


def test_build_review_set_union_controls_shuffle_idempotency_and_payload() -> None:
    eng, Session = _make_memory_session_factory()
    db = Session()
    try:
        article_ids = _seed_pool(db, count=90)
        db.add(StudyParticipant(id="pA", code="ALPHA123", snapshot_id="pool_dev", interests=["AI"], need_text="llms"))
        db.add(StudyParticipant(id="pB", code="BETA999", snapshot_id="pool_dev", interests=["AI"], need_text="llms"))
        db.commit()

        tops = _seed_synthetic_outputs(db, "pA", article_ids)
        _seed_synthetic_outputs(db, "pB", article_ids)

        expected_union = set(tops["rules"]) | set(tops["embedding"]) | set(tops["llm"])
        assert len(expected_union) == 23

        items_a = build_review_set("pA", db=db)
        assert len(items_a) == 28  # 23 union + 5 controls
        assert [it.displayed_position for it in items_a] == list(range(1, 29))
        assert len({it.article_id for it in items_a}) == 28

        controls = [it for it in items_a if it.is_random_control]
        assert len(controls) == 5
        assert all(it.article_id not in expected_union for it in controls)
        assert all(it.source_rankers == [] for it in controls)

        by_art = {it.article_id: it for it in items_a}
        assert by_art["art_001"].source_rankers == ["rules", "embedding", "llm"]
        assert by_art["art_003"].source_rankers == ["rules", "embedding"]
        assert by_art["art_004"].source_rankers == ["embedding", "llm"]
        assert by_art["art_005"].source_rankers == ["rules", "llm"]
        assert by_art["art_006"].source_rankers == ["rules"]
        assert compute_overlap_counts(items_a) == {1: 18, 2: 3, 3: 2}

        # Idempotent: calling again returns the exact same items unchanged
        items_a_again = build_review_set("pA", db=db)
        assert [it.id for it in items_a_again] == [it.id for it in items_a]
        assert [it.article_id for it in items_a_again] == [it.article_id for it in items_a]

        # Distinct order across different participant codes
        items_b = build_review_set("pB", db=db)
        assert [it.article_id for it in items_a] != [it.article_id for it in items_b]

        # Deterministic order for the same participant code
        db.query(ReviewItem).filter(ReviewItem.participant_id == "pA").delete()
        db.commit()
        items_a_rebuilt = build_review_set("pA", db=db)
        assert [it.article_id for it in items_a_rebuilt] == [it.article_id for it in items_a]

        # Blind payload strictly exposes only 5 safe fields
        payload = get_review_payload("pA", db=db)
        assert len(payload) == 28
        assert [row["displayed_position"] for row in payload] == list(range(1, 29))
        for row in payload:
            assert set(row.keys()) == {"article_id", "title", "source", "summary", "displayed_position"}

        # Edge case: fewer than 5 remaining non-union articles
        small_ids = [f"art_{i:03d}" for i in range(1, 13)]
        db.add(StudyParticipant(id="pSmall", code="SMALL1", snapshot_id="small_snap", interests=["AI"], need_text="llms"))
        for idx, aid in enumerate(small_ids, start=1):
            db.add(StudyPool(id=f"sp_small_{idx}", snapshot_id="small_snap", article_id=aid))
        db.commit()
        for rname in ("rules", "embedding", "llm"):
            for pos, aid in enumerate(small_ids, start=1):
                db.add(RankerOutput(id=f"ro_s_{rname}_{pos}", participant_id="pSmall", ranker=rname, article_id=aid, score=float(20 - pos), rank=pos))
        db.commit()
        small_items = build_review_set("pSmall", db=db)
        assert len(small_items) == 12
        assert sum(1 for it in small_items if it.is_random_control) == 2
    finally:
        db.close()
        eng.dispose()


class _FakeEncoder:
    def encode(self, texts: List[str], normalize_embeddings: bool = True, batch_size: int = 32):
        return [[1.0, 0.0, 0.0] for _ in texts]


def test_ranker_service_prepare_participant_lifecycle_startup_and_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, Session = _make_memory_session_factory()
    db = Session()
    try:
        _seed_pool(db, count=90, snapshot_id="pool_dev")
        db.add(
            StudyParticipant(
                id="p_ok",
                code="OK111",
                snapshot_id="pool_dev",
                interests=["Artificial Intelligence"],
                need_text="AI\x00 policy\u200b updates",
                status="created",
            )
        )
        db.add(
            StudyParticipant(
                id="p_fail",
                code="FAIL222",
                snapshot_id="pool_dev",
                interests=["Cybersecurity"],
                need_text="ransomware",
                status="created",
            )
        )
        db.commit()
    finally:
        db.close()

    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-value-999")
    observed_preparing_status: List[str] = []

    class RecordingLLMClient:
        provider = "gemini"
        model = "fake-gemini-study"

        async def complete(self, system: str, user: str) -> LLMResult:
            # Verify DB status was already persisted as 'preparing' before rankers finish
            check_db = Session()
            try:
                p = check_db.query(StudyParticipant).filter(StudyParticipant.id == "p_ok").first()
                if p is not None and not observed_preparing_status:
                    observed_preparing_status.append(p.status)
            finally:
                check_db.close()
            assert "\x00" not in user and "\u200b" not in user
            return LLMResult(
                text='{"need_score": 77, "reason": "Relevant article"}',
                tokens_in=120,
                tokens_out=15,
                latency_ms=4.0,
                model_returned="fake-gemini-study-001",
            )

    service = RankerService(
        session_factory=Session,
        snapshot_id="pool_dev",
        embedding_cache_dir=tmp_path / "emb_cache",
        llm_cache_dir=tmp_path / "llm_cache",
        llm_client=RecordingLLMClient(),
    )
    # Missing snapshot fails startup with clear message
    with pytest.raises(RuntimeError, match="missing_snap"):
        service.startup(snapshot_id="missing_snap", preload_embedding=False)

    service._embedding_encoder = _FakeEncoder()
    service.startup(snapshot_id="pool_dev", preload_embedding=True)

    res = asyncio.run(service.prepare_participant("p_ok"))
    assert observed_preparing_status == ["preparing"]
    assert res.status == "ready"
    assert res.ready_at is not None

    verify_db = Session()
    try:
        runs = verify_db.query(RankerRun).filter(RankerRun.participant_id == "p_ok").all()
        assert {r.ranker for r in runs} == {"rules", "embedding", "llm"}
        llm_run = next(r for r in runs if r.ranker == "llm")
        assert llm_run.tokens_in == 90 * 120
        assert llm_run.tokens_out == 90 * 15
        assert llm_run.model_returned == "fake-gemini-study-001"
        assert llm_run.latency_ms >= 0.0

        for rname in ("rules", "embedding", "llm"):
            cnt = (
                verify_db.query(RankerOutput)
                .filter(RankerOutput.participant_id == "p_ok", RankerOutput.ranker == rname)
                .count()
            )
            assert cnt == 90

        rev_cnt = verify_db.query(ReviewItem).filter(ReviewItem.participant_id == "p_ok").count()
        assert 15 <= rev_cnt <= 35
    finally:
        verify_db.close()

    # Failing ranker marks participant failed and redacts secrets cleanly
    class FailingLLMClient:
        provider = "gemini"
        model = "fake-gemini"

        async def complete(self, system: str, user: str) -> LLMResult:
            raise RuntimeError("Upstream error for key super-secret-gemini-value-999 and sk-secret12345678")

    fail_service = RankerService(
        session_factory=Session,
        snapshot_id="pool_dev",
        embedding_cache_dir=tmp_path / "emb_cache_2",
        llm_cache_dir=tmp_path / "llm_cache_2",
        llm_client=FailingLLMClient(),
    )
    fail_service._embedding_encoder = _FakeEncoder()
    fail_res = asyncio.run(fail_service.prepare_participant("p_fail"))
    assert fail_res.status == "failed"
    assert fail_res.status_detail is not None
    assert "super-secret-gemini-value-999" not in fail_res.status_detail
    assert "sk-secret12345678" not in fail_res.status_detail
    assert "[REDACTED]" in fail_res.status_detail
    eng.dispose()


def test_ranker_service_global_semaphore_and_nonblocking_event_loop(tmp_path: Path) -> None:
    eng, Session = _make_memory_session_factory()
    db = Session()
    try:
        _seed_pool(db, count=15, snapshot_id="pool_dev")
        for idx in range(1, 4):
            db.add(
                StudyParticipant(
                    id=f"p_sim_{idx}",
                    code=f"SIM{idx:03d}",
                    snapshot_id="pool_dev",
                    interests=["Artificial Intelligence"],
                    need_text=f"Unique query text {idx}",
                    status="created",
                )
            )
        db.commit()
    finally:
        db.close()

    in_flight = 0
    observed_peak = 0

    class SlowFakeClient:
        provider = "openai"
        model = "fake-slow"

        async def complete(self, system: str, user: str) -> LLMResult:
            nonlocal in_flight, observed_peak
            in_flight += 1
            observed_peak = max(observed_peak, in_flight)
            try:
                await asyncio.sleep(0.02)
                return LLMResult(
                    text='{"need_score": 60, "reason": "Slow ok"}',
                    tokens_in=50,
                    tokens_out=10,
                    latency_ms=20.0,
                    model_returned="fake-slow",
                )
            finally:
                in_flight -= 1

    service = RankerService(
        session_factory=Session,
        snapshot_id="pool_dev",
        max_concurrency=3,
        embedding_cache_dir=tmp_path / "emb_sem",
        llm_cache_dir=tmp_path / "llm_sem",
        llm_client=SlowFakeClient(),
    )
    service._embedding_encoder = _FakeEncoder()
    service.startup(snapshot_id="pool_dev", preload_embedding=True)

    async def _run_three_concurrent() -> tuple[List[StudyParticipant], int]:
        ticks = 0
        stop_ticks = False

        async def _heartbeat() -> None:
            nonlocal ticks
            while not stop_ticks:
                ticks += 1
                await asyncio.sleep(0.005)

        hb = asyncio.create_task(_heartbeat())
        try:
            tasks = [
                service.schedule_prepare_participant(f"p_sim_{idx}")
                for idx in range(1, 4)
            ]
            participants = await asyncio.gather(*tasks)
        finally:
            stop_ticks = True
            await hb
        return list(participants), ticks

    parts, heartbeat_ticks = asyncio.run(_run_three_concurrent())
    assert all(p.status == "ready" for p in parts)
    assert observed_peak == 3  # Reached limit 3 across 3 simultaneous participants without exceeding it
    assert service.peak_llm_concurrency <= 3
    assert heartbeat_ticks >= 3  # Event loop remained unblocked
    eng.dispose()


def test_fastapi_lifespan_runs_ranker_startup_only_when_study_mode_on(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[str] = []

    class SpyService:
        def startup(self) -> None:
            calls.append("startup")

    monkeypatch.setattr(app_main, "ranker_service", SpyService())
    monkeypatch.setattr(app_main.scheduler_service, "start", lambda: None)
    monkeypatch.setattr(app_main.scheduler_service, "shutdown", lambda: None)

    eng, Session = _make_memory_session_factory()
    monkeypatch.setattr(app_main, "engine", eng)
    monkeypatch.setattr(app_main, "SessionLocal", Session)

    # STUDY_MODE off -> startup hook NOT called
    monkeypatch.setattr(app_main.settings, "STUDY_MODE", False)
    monkeypatch.setenv("STUDY_MODE", "false")
    with TestClient(app_main.app):
        pass
    assert calls == []

    # STUDY_MODE on -> startup hook IS called inside lifespan
    monkeypatch.setattr(app_main.settings, "STUDY_MODE", True)
    monkeypatch.setenv("STUDY_MODE", "true")
    with TestClient(app_main.app):
        pass
    assert calls == ["startup"]

    # Missing snapshot raises through lifespan startup when STUDY_MODE is on
    real_svc = RankerService(session_factory=Session, snapshot_id="nonexistent_snap")
    monkeypatch.setattr(app_main, "ranker_service", real_svc)
    with pytest.raises(RuntimeError, match="nonexistent_snap"):
        with TestClient(app_main.app):
            pass
    eng.dispose()
