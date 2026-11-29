import asyncio
from datetime import datetime
from pathlib import Path
import sys
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.collector_agent import CollectorAgent
from app.agents.verifier_agent import VerifierAgent
from app.config import BACKEND_DIR as CONFIG_BACKEND_DIR, DEFAULT_DB_PATH, _parse_bool_env, settings
from app.database import Base, get_db
from app.main import app
from app.models.db_models import Article, ResearchRun
from app.orchestrator.pipeline import MultiAgentPipeline
from app.services.llm_service import LLMService, LLMUnavailableError
from scripts.reset_db import reset_database


SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8" ?>
<rss version="2.0">
  <channel>
    <title>TechCrunch AI</title>
    <item>
      <title>Enterprise AI Growth Surges 40% With $5B Capital Breakthrough</title>
      <link>https://techcrunch.com/2026/11/enterprise-ai-growth</link>
      <description>&lt;p&gt;Enterprise AI adoption rose 40% with $5B invested across sovereign cloud deployments.&lt;/p&gt;</description>
      <pubDate>Sun, 29 Nov 2026 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>You won't believe this shocking truth about secret revealed</title>
      <link>https://spam.example.com/clickbait</link>
      <description>&lt;p&gt;THIS ONE TRICK WILL BLOW YOUR MIND IN CAPITAL LETTERS.&lt;/p&gt;</description>
      <pubDate>Sun, 29 Nov 2026 09:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""


def _patch_httpx_async_client(monkeypatch, status_code: int, body: str = "", raise_exc: Exception | None = None):
    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, **kwargs):
            if raise_exc is not None:
                raise raise_exc
            req = httpx.Request("GET", url)
            return httpx.Response(status_code=status_code, text=body, request=req)

        async def post(self, url, **kwargs):
            if raise_exc is not None:
                raise raise_exc
            req = httpx.Request("POST", url)
            return httpx.Response(status_code=status_code, text=body, request=req)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)


def test_config_db_path_is_absolute_and_study_mode_parses(monkeypatch):
    assert DEFAULT_DB_PATH.is_absolute()
    assert DEFAULT_DB_PATH == CONFIG_BACKEND_DIR / "data" / "insightforge.db"
    assert settings.DATABASE_URL.startswith("sqlite:///")
    assert isinstance(settings.STUDY_MODE, bool)

    monkeypatch.setenv("STUDY_MODE", "true")
    assert _parse_bool_env("STUDY_MODE") is True
    monkeypatch.setenv("STUDY_MODE", "false")
    assert _parse_bool_env("STUDY_MODE") is False


def test_collector_study_mode_blocks_fallback_articles(monkeypatch):
    _patch_httpx_async_client(monkeypatch, status_code=503, body="Service Unavailable")
    collector = CollectorAgent()

    study_state = asyncio.run(
        collector.run({"industry": "Artificial Intelligence", "max_articles": 5}, study_mode=True)
    )
    assert study_state["collected_articles"] == []

    demo_state = asyncio.run(
        collector.run({"industry": "Artificial Intelligence", "max_articles": 5}, study_mode=False)
    )
    assert len(demo_state["collected_articles"]) > 0
    assert all(a["source_type"] == "fallback" for a in demo_state["collected_articles"])
    assert all(a["feed_url"] is None and a["http_status"] is None for a in demo_state["collected_articles"])


def test_collector_live_rss_records_provenance(monkeypatch):
    _patch_httpx_async_client(monkeypatch, status_code=200, body=SAMPLE_RSS_XML)
    collector = CollectorAgent()

    state = asyncio.run(
        collector.run({"industry": "Artificial Intelligence", "max_articles": 5}, study_mode=True)
    )
    articles = state["collected_articles"]
    assert len(articles) == 2
    for art in articles:
        assert art["source_type"] == "live"
        assert art["http_status"] == 200
        assert art["feed_url"].startswith("https://")
        assert datetime.fromisoformat(art["fetched_at"])


def test_verifier_filters_unverified_articles_and_exposes_filter_method():
    verifier = VerifierAgent()
    raw = [
        {
            "id": "promo_1",
            "title": "Sponsored giveaway! Buy now",
            "summary": "Use discount code today",
            "raw_content": "",
            "source": "AdNet",
        },
        {
            "id": "low_1",
            "title": "You won't believe this shocking truth",
            "summary": "Secret revealed with zero evidence here.",
            "raw_content": "",
            "source": "RandomBlog",
        },
        {
            "id": "ok_1",
            "title": "Semiconductor Efficiency Gains Reach 35%",
            "summary": "Cloud demand grew 35% with $2B in new fab investments.",
            "raw_content": "Enterprise deployment accelerated across major datacenters.",
            "source": "Reuters",
        },
    ]

    # Default behavior (verified_only=True) excludes promotional and unverified articles
    default_state = asyncio.run(verifier.run({"collected_articles": [dict(a) for a in raw]}))
    assert [a["id"] for a in default_state["verified_articles"]] == ["ok_1"]
    assert default_state["verified_articles"][0]["is_verified"] is True
    assert len(default_state["verified_articles"][0]["key_stats"]) > 0
    assert [a["id"] for a in default_state["assessed_articles"]] == ["low_1", "ok_1"]

    # Opt-out keeps is_verified == False in verified_articles, filter_verified filters it cleanly
    unfiltered_state = asyncio.run(
        verifier.run({"collected_articles": [dict(a) for a in raw]}, verified_only=False)
    )
    assert [a["id"] for a in unfiltered_state["verified_articles"]] == ["low_1", "ok_1"]
    assert unfiltered_state["verified_articles"][0]["is_verified"] is False
    assert [a["id"] for a in verifier.filter_verified(unfiltered_state["verified_articles"])] == ["ok_1"]


def test_llm_service_raises_in_study_mode_instead_of_heuristic(monkeypatch):
    svc = LLMService(openai_key="", gemini_key="", groq_key="")

    fallback_text = asyncio.run(svc.generate_completion("Summarize AI news", study_mode=False))
    assert "Strategic synthesis" in fallback_text

    with pytest.raises(LLMUnavailableError):
        asyncio.run(svc.generate_completion("Summarize AI news", study_mode=True))

    # Also raise without leaking API key when provider returns HTTP error
    _patch_httpx_async_client(monkeypatch, status_code=500, body="Server error")
    secret_sentinel = "dummy-secret-sentinel-key"
    svc_fail = LLMService(openai_key="", gemini_key=secret_sentinel, groq_key="")
    with pytest.raises(LLMUnavailableError) as exc_info:
        asyncio.run(svc_fail.generate_completion("Summarize AI news", study_mode=True))
    assert secret_sentinel not in str(exc_info.value)


def test_pipeline_study_mode_persists_only_live_verified_articles_with_provenance(monkeypatch, tmp_path):
    _patch_httpx_async_client(monkeypatch, status_code=200, body=SAMPLE_RSS_XML)
    db_file = tmp_path / "pipeline_study.db"
    test_engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    Session = sessionmaker(bind=test_engine)

    db = Session()
    try:
        pipeline = MultiAgentPipeline()
        asyncio.run(
            pipeline.execute_run(
                run_id="run_study_1",
                industry="Artificial Intelligence",
                db=db,
                max_articles=10,
                study_mode=True,
                verified_only=True,
            )
        )

        rows = db.query(Article).filter(Article.run_id == "run_study_1").all()
        assert len(rows) == 1
        art = rows[0]
        assert art.source_type == "live"
        assert art.is_verified is True
        assert art.http_status == 200
        assert art.feed_url is not None and art.feed_url.startswith("https://")
        assert art.fetched_at is not None
        assert len(art.key_stats) > 0
        assert "positive_indicators" in art.sentiment_signals
        assert "negative_indicators" in art.sentiment_signals
    finally:
        db.close()
        test_engine.dispose()


def test_reset_db_recreates_schema_with_provenance_columns(tmp_path):
    db_file = tmp_path / "reset_check.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    test_engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)

    Session = sessionmaker(bind=test_engine)
    db = Session()
    db.add(ResearchRun(id="run_old", industry="Artificial Intelligence", status="completed"))
    db.commit()
    db.close()

    reset_database(seed=False, target_engine=test_engine, database_url=db_url)

    inspector = inspect(test_engine)
    article_cols = {col["name"] for col in inspector.get_columns("articles")}
    assert {"feed_url", "fetched_at", "http_status", "source_type", "key_stats", "sentiment_signals"}.issubset(
        article_cols
    )

    db = Session()
    try:
        assert db.query(ResearchRun).count() == 0
    finally:
        db.close()
        test_engine.dispose()


def test_existing_endpoints_work_with_updated_article_schema(tmp_path):
    db_file = tmp_path / "api_smoke.db"
    test_engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    Session = sessionmaker(bind=test_engine)

    db = Session()
    db.add(ResearchRun(id="run_smoke", industry="Artificial Intelligence", status="completed", total_articles=1))
    db.add(
        Article(
            id="art_smoke",
            run_id="run_smoke",
            title="Live AI Smoke Article",
            url="https://example.com/ai-smoke",
            source="Reuters",
            industry="Artificial Intelligence",
            credibility_score=0.95,
            is_verified=True,
            sentiment_label="Positive",
            sentiment_score=0.5,
            key_facts=["Fact 1"],
            key_stats=["40%"],
            entities=["Reuters"],
            tags=["AI"],
            sentiment_signals={"positive_indicators": ["growth"], "negative_indicators": []},
            feed_url="https://example.com/rss",
            fetched_at=datetime.utcnow(),
            http_status=200,
            source_type="live",
        )
    )
    db.commit()
    db.close()

    def override_get_db():
        session = Session()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        assert client.get("/").status_code == 200
        assert client.get("/api/pipeline/industries").status_code == 200
        assert client.get("/api/analytics/overview").status_code == 200
        assert client.get("/api/reports").status_code == 200
        articles_resp = client.get("/api/articles")
        assert articles_resp.status_code == 200
        payload = articles_resp.json()
        assert len(payload) == 1
        assert payload[0]["source_type"] == "live"
        assert payload[0]["http_status"] == 200
        assert payload[0]["feed_url"] == "https://example.com/rss"
        assert payload[0]["key_stats"] == ["40%"]
        assert payload[0]["sentiment_signals"] == {"positive_indicators": ["growth"], "negative_indicators": []}
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def test_verifier_flags_black_friday_and_pct_off_but_allows_pct_increase():
    verifier = VerifierAgent()
    assert verifier._is_promotional("Malwarebytes Antivirus: Get 50% off during Black Friday 2026") is True
    assert verifier._is_promotional("Cyber Monday deal alert: save up to 40% discount with coupon") is True
    assert verifier._is_promotional("Enterprise AI deployments reported a 50% increase in efficiency") is False

