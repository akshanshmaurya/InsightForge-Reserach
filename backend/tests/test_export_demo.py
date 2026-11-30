"""Offline unit tests for the cache-only demo HTML exporter."""

import asyncio
import json
from pathlib import Path
import re
import sys

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import Base
from app.models.db_models import Article, ResearchRun, StudyPool
from app.rankers.llm_ranker import LLMRanker, _cache_key, _profile_hash
from app.study.text import build_participant_profile
from scripts.export_demo_data import CacheOnlyLLMClient, DEMO_PROFILES, export_demo_html


class _FakeEncoder:
    def encode(self, texts, normalize_embeddings: bool = True, batch_size: int = 32):
        out = []
        for idx, _ in enumerate(texts):
            out.append([1.0 if idx % 2 == 0 else 0.7, 0.5, 0.2])
        return out


def _seed_pool(db, count: int = 12) -> list[str]:
    db.add(ResearchRun(id="run_demo_test", industry="Artificial Intelligence", status="completed", total_articles=count))
    ids = []
    for idx in range(1, count + 1):
        aid = f"art_demo_{idx:02d}"
        ids.append(aid)
        # Include </script> & HTML chars in article #1 to verify safe JSON/HTML escaping
        title = f"</script><script>alert(1)</script> Article {idx}" if idx == 1 else f"Article Title {idx} on AI policy"
        summary = f"Summary {idx} covering cybersecurity, AI policy, and clinical drug trials."
        db.add(
            Article(
                id=aid,
                run_id="run_demo_test",
                title=title,
                url=f"https://example.com/{aid}",
                source="Reuters",
                published_date=f"2026-11-{10 + idx:02d}T12:00:00Z",
                summary=summary,
                industry="Artificial Intelligence",
                credibility_score=0.9,
                is_verified=True,
                tags=["AI"],
                source_type="live",
            )
        )
        db.add(StudyPool(id=f"sp_demo_{idx:02d}", snapshot_id="pool_dev", article_id=aid))
    db.commit()
    return ids


def test_cache_only_client_raises_on_call() -> None:
    client = CacheOnlyLLMClient("gemini", "fake-model")
    with pytest.raises(RuntimeError, match="forbidden"):
        asyncio.run(client.complete("sys", "user"))


def test_export_demo_prefers_v2_falls_back_to_v1_handles_missing_and_escapes_html(tmp_path: Path) -> None:
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = Session()
    try:
        _seed_pool(db, count=12)
        llm_cache = tmp_path / "llm_cache"
        emb_cache = tmp_path / "emb_cache"

        from app.rankers.base import load_pool_articles

        articles = load_pool_articles(db, "pool_dev")

        # Profile (a): partial v2 cache (8 of 12 scored) -> uses v2 cleanly, rest score None
        prof_a = build_participant_profile(DEMO_PROFILES[0]["interests"], DEMO_PROFILES[0]["need_text"])
        writer_v2 = LLMRanker(client=CacheOnlyLLMClient("gemini", "fake-m"), prompt_version="need_judge_v2", cache_dir=llm_cache)
        p_hash_a = _profile_hash(prof_a)
        for idx, art in enumerate(articles[:8]):
            key = _cache_key(
                provider="gemini",
                model="fake-m",
                prompt_version="need_judge_v2",
                prof_hash=p_hash_a,
                article_hash=art.content_hash,
            )
            writer_v2._write_cache(
                key=key,
                payload={
                    "provider": "gemini",
                    "model_requested": "fake-m",
                    "model_returned": "fake-m-ret",
                    "prompt_version": "need_judge_v2",
                    "profile_hash": p_hash_a,
                    "content_hash": art.content_hash,
                    "need_score": 90 - idx * 5,
                    "reason": "Cached v2",
                    "tokens_in": 100,
                    "tokens_out": 20,
                    "latency_ms": 200.0,
                },
            )

        # Profile (b): zero v2 hits, 12 v1 hits -> falls back cleanly to v1
        prof_b = build_participant_profile(DEMO_PROFILES[1]["interests"], DEMO_PROFILES[1]["need_text"])
        writer_v1 = LLMRanker(client=CacheOnlyLLMClient("gemini", "fake-m"), prompt_version="need_judge_v1", cache_dir=llm_cache)
        p_hash_b = _profile_hash(prof_b)
        for idx, art in enumerate(articles):
            key = _cache_key(
                provider="gemini",
                model="fake-m",
                prompt_version="need_judge_v1",
                prof_hash=p_hash_b,
                article_hash=art.content_hash,
            )
            writer_v1._write_cache(
                key=key,
                payload={
                    "provider": "gemini",
                    "model_requested": "fake-m",
                    "model_returned": "fake-m-ret",
                    "prompt_version": "need_judge_v1",
                    "profile_hash": p_hash_b,
                    "content_hash": art.content_hash,
                    "need_score": 80 - idx * 3,
                    "reason": "Cached v1",
                    "tokens_in": 90,
                    "tokens_out": 15,
                    "latency_ms": 150.0,
                },
            )

        out_html = tmp_path / "demo_out.html"
        result_path, payload = export_demo_html(
            output_path=out_html,
            db=db,
            snapshot_id="pool_dev",
            embedding_cache_dir=emb_cache,
            llm_cache_dir=llm_cache,
            encoder=_FakeEncoder(),
            provider="gemini",
            model="fake-m",
        )
        assert result_path.exists()
        html_text = result_path.read_text(encoding="utf-8")

        # XSS breakout protection inside injected <script id="data">
        assert "</script><script>alert(1)</script>" not in html_text

        match = re.search(
            r'<script id="data" type="application/json">(.*?)</script>',
            html_text,
            flags=re.DOTALL,
        )
        assert match is not None
        parsed = json.loads(match.group(1))
        assert parsed["article_count"] == 12

        pa, pb, pc = parsed["profiles"]
        assert pa["llm_prompt_version_used"] == "need_judge_v2"
        assert pa["llm_coverage"] == 8
        assert pa["rankings"]["llm"][-1]["score"] is None
        assert pa["combined"]["demo_only"] is True
        assert pa["combined"]["k"] == 60

        assert pb["llm_prompt_version_used"] == "need_judge_v1"
        assert pb["llm_coverage"] == 12
        assert pb["agreement"]["spearman_llm_vs_embedding"]["n"] == 12

        assert pc["llm_coverage"] == 0
        assert all(item["score"] is None for item in pc["rankings"]["llm"])
    finally:
        db.close()
        eng.dispose()
