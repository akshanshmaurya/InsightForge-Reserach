from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import httpx
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.collector_agent import CollectorAgent, INDUSTRY_RSS_FEEDS
from app.models.db_models import Article, StudyPool
from scripts.build_pool import (
    build_pool,
    filter_and_dedup_candidates,
    normalize_summary,
    select_balanced,
    stratify_select,
)
from scripts.reset_db import reset_database

LONG_SUMMARY = (
    "Enterprise adoption of sovereign AI compute platforms expanded 42% year-over-year as "
    "financial and healthcare institutions deployed verifiable governance controls across "
    "multi-region cloud infrastructure with significant latency and unit-cost reductions."
)


def _make_article(
    idx: int,
    industry: str = "Artificial Intelligence",
    source: str = "Reuters",
    source_type: str = "live",
    title: str | None = None,
    url: str | None = None,
    summary: str = LONG_SUMMARY,
    published_date: str | None = None,
    credibility_score: float = 0.95,
):
    now = datetime(2026, 11, 29, 12, 0, 0)
    return {
        "id": f"art_t_{idx}",
        "title": title or f"Market Breakthrough Story {idx} Drives 25% Efficiency Gain",
        "url": url or f"https://reuters.com/tech/story-{idx}",
        "source": source,
        "published_date": published_date if published_date is not None else (now - timedelta(days=1)).strftime("%a, %d Nov 2026 10:00:00 GMT"),
        "summary": summary,
        "raw_content": summary,
        "industry": industry,
        "credibility_score": credibility_score,
        "feed_url": "https://reuters.com/rss",
        "fetched_at": now.isoformat(),
        "http_status": 200,
        "source_type": source_type,
    }


def test_filter_and_dedup_drops_all_invalid_categories():
    now = datetime(2026, 11, 29, 12, 0, 0)
    valid = _make_article(1)
    dup_title = _make_article(2, title="Market Breakthrough Story 1 Drives 25% Efficiency Gain - Reuters", url="https://other.example.com/1")
    dup_url = _make_article(3, title="Unique Title For Duplicate URL Test", url="https://reuters.com/tech/story-1?utm_source=rss")

    candidates = [
        _make_article(10, source_type="fallback"),
        _make_article(11, title="Sponsored giveaway! Buy now"),
        _make_article(12, title="You won't believe this shocking truth about secret revealed", source="RandomBlog"),
        _make_article(13, summary="Too short summary under 200 chars."),
        {**_make_article(14), "published_date": None},
        _make_article(15, published_date="not-a-valid-date"),
        _make_article(16, published_date=(now - timedelta(days=10)).strftime("%Y-%m-%d")),
        valid,
        dup_title,
        dup_url,
    ]

    eligible, dropped = filter_and_dedup_candidates(candidates, max_age_days=7, min_summary_chars=200, now=now)
    assert [a["id"] for a in eligible] == ["art_t_1"]
    assert len(eligible[0]["content_hash"]) == 64
    assert dropped == {
        "non_live": 1,
        "missing_published_date": 1,
        "invalid_published_date": 1,
        "too_old": 1,
        "duplicate": 2,
        "page_blocked": 0,
        "promotional": 1,
        "unverified": 1,
        "short_summary": 1,
    }


def test_select_balanced_round_robin_final_25_cap_and_warnings():
    now = datetime(2026, 11, 29, 12, 0, 0)
    pool = []
    idx = 1
    for ind, count in [
        ("Artificial Intelligence", 18),
        ("Cybersecurity", 6),
        ("Fintech & Banking", 6),
        ("Clean Energy & EV", 6),
    ]:
        for j in range(count):
            art = _make_article(idx, industry=ind)
            art["_parsed_published_dt"] = now - timedelta(hours=j)
            art["credibility_score"] = 0.95 - (j * 0.01 if j < 10 else 0.1)
            pool.append(art)
            idx += 1

    # Round-robin up to size=36 yields [18, 6, 6, 6], then final 25% cap trims AI down to 6 (total 24, 6/24 = 25%)
    selected, warnings = select_balanced(
        pool,
        size=36,
        max_industry_share=0.25,
        target_industries=["Artificial Intelligence", "Cybersecurity", "Fintech & Banking", "Clean Energy & EV"],
    )
    counts = Counter(a["industry"] for a in selected)
    assert len(selected) == 24
    assert all(c <= len(selected) * 0.25 for c in counts.values())
    assert any("Shortfall industries:" in w and "Artificial Intelligence (6)" in w for w in warnings)

    # Confirm within-industry ordering picks highest credibility then most recent
    ai_pool = [
        {**_make_article(101, industry="Artificial Intelligence"), "credibility_score": 0.80, "_parsed_published_dt": now},
        {**_make_article(102, industry="Artificial Intelligence"), "credibility_score": 0.95, "_parsed_published_dt": now - timedelta(hours=5)},
        {**_make_article(103, industry="Artificial Intelligence"), "credibility_score": 0.95, "_parsed_published_dt": now - timedelta(hours=1)},
    ]
    ordered, _ = stratify_select(ai_pool, size=3)
    assert [a["id"] for a in ordered] == ["art_t_103", "art_t_102", "art_t_101"]


def test_build_pool_writes_full_and_public_json_db_and_refuses_overwrite(tmp_path):
    now = datetime(2026, 11, 29, 12, 0, 0)
    db_file = tmp_path / "pool_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    test_engine = create_engine(db_url, connect_args={"check_same_thread": False})
    reset_database(seed=False, target_engine=test_engine, database_url=db_url)

    inspector = inspect(test_engine)
    assert "study_pool" in inspector.get_table_names()

    Session = sessionmaker(bind=test_engine)
    session = Session()
    study_dir = tmp_path / "study"

    def fake_collector(industries):
        items = []
        idx = 1
        for ind in industries:
            for _ in range(3):
                items.append(_make_article(idx, industry=ind))
                idx += 1
        return items

    try:
        stats = build_pool(
            snapshot_id="pool_test",
            industries=["Artificial Intelligence", "Cybersecurity", "Fintech & Banking", "Clean Energy & EV"],
            size=12,
            max_age_days=7,
            force=False,
            study_dir=study_dir,
            db=session,
            collector_fn=fake_collector,
            skip_enrichment=True,
            now=now,
        )

        full_path = study_dir / "data" / "pool_test.json"
        public_path = study_dir / "pool_test_public.json"
        assert full_path.exists()
        assert public_path.exists()

        full_saved = json.loads(full_path.read_text(encoding="utf-8"))
        public_saved = json.loads(public_path.read_text(encoding="utf-8"))
        assert len(full_saved) == 12
        assert len(public_saved) == 12

        expected_full_keys = {
            "id", "title", "source", "url", "published_date", "summary",
            "summary_original_chars", "industry", "credibility_score", "content_hash", "summary_source",
        }
        expected_public_keys = {
            "id", "title", "source", "url", "published_date",
            "summary_original_chars", "industry", "content_hash", "summary_source",
        }
        assert set(full_saved[0].keys()) == expected_full_keys
        assert set(public_saved[0].keys()) == expected_public_keys
        assert "summary" not in public_saved[0]

        assert session.query(StudyPool).filter(StudyPool.snapshot_id == "pool_test").count() == 12
        assert session.query(Article).count() == 12
        assert stats["selected_count"] == 12

        # Refuse overwrite without --force
        with pytest.raises(FileExistsError):
            build_pool(
                snapshot_id="pool_test",
                industries=["Artificial Intelligence"],
                size=4,
                force=False,
                study_dir=study_dir,
                db=session,
                collector_fn=fake_collector,
                skip_enrichment=True,
                now=now,
            )

        # Allow overwrite when force=True
        stats_forced = build_pool(
            snapshot_id="pool_test",
            industries=["Artificial Intelligence", "Cybersecurity", "Fintech & Banking", "Clean Energy & EV"],
            size=8,
            force=True,
            study_dir=study_dir,
            db=session,
            collector_fn=fake_collector,
            skip_enrichment=True,
            now=now,
        )
        assert stats_forced["selected_count"] == 8
        assert session.query(StudyPool).filter(StudyPool.snapshot_id == "pool_test").count() == 8
    finally:
        session.close()
        test_engine.dispose()


def test_collector_feeds_cover_all_7_industries_without_google_news():
    assert len(INDUSTRY_RSS_FEEDS) == 7
    for ind, urls in INDUSTRY_RSS_FEEDS.items():
        assert len(urls) >= 3, f"{ind} has fewer than 3 feeds"
        assert all("news.google.com" not in u for u in urls)


def test_collector_study_mode_keeps_missing_pubdate_as_none(monkeypatch):
    rss_missing_date = f"""<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0">
      <channel>
        <title>Test Feed</title>
        <item>
          <title>Undated Article Should Not Get Synthetic Date</title>
          <link>https://example.com/undated</link>
          <description>{LONG_SUMMARY}</description>
        </item>
      </channel>
    </rss>"""

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, **kwargs):
            return httpx.Response(status_code=200, text=rss_missing_date, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    state = __import__("asyncio").run(
        CollectorAgent().run({"industry": "Artificial Intelligence", "max_articles": 5}, study_mode=True)
    )
    assert len(state["collected_articles"]) == 1
    assert state["collected_articles"][0]["published_date"] is None


def test_normalize_summary_sentence_boundary_word_cut_short_and_idempotent():
    # Short text unchanged except whitespace cleanup
    short = "  Cloud   infrastructure grew rapidly.  "
    assert normalize_summary(short, max_chars=500) == "Cloud infrastructure grew rapidly."

    # Sentence boundary cut at or before max_chars
    two_sentences = (
        "AI labs released new reasoning benchmarks this quarter. "
        "Meanwhile semiconductor foundries expanded wafer output across multiple regions worldwide."
    )
    cut_sentence = normalize_summary(two_sentences, max_chars=90)
    assert cut_sentence == "AI labs released new reasoning benchmarks this quarter."
    assert len(cut_sentence) <= 90

    # No sentence boundary <= max_chars -> word boundary + ellipsis, never mid-word
    single_sentence = "Sovereign datacenter compute capacity expanded sharply across regional cloud providers today."
    cut_word = normalize_summary(single_sentence, max_chars=45)
    assert len(cut_word) <= 45
    assert cut_word.endswith("…")
    assert cut_word == "Sovereign datacenter compute capacity…"

    # Idempotent
    assert normalize_summary(cut_sentence, max_chars=90) == cut_sentence
    assert normalize_summary(cut_word, max_chars=45) == cut_word
    assert normalize_summary(two_sentences, max_chars=500) == two_sentences

