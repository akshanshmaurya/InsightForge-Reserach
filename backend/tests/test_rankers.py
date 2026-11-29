from datetime import datetime, timedelta
from pathlib import Path
import sys
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import Base
from app.models.db_models import Article, ResearchRun, StudyPool
from app.rankers import (
    ArticleView,
    Ranker,
    RankedItem,
    RulesRanker,
    UserProfile,
    get_ranker,
    load_pool_articles,
    register_ranker,
)
from app.rankers.rules_ranker import load_rules_weights, tokenize


def _art(
    art_id: str,
    title: str = "Cloud Infrastructure Update",
    summary: str = "Enterprise computing adoption expanded globally across regions.",
    source: str = "Reuters",
    industry: str = "Cloud & Enterprise Software",
    tags: list[str] | None = None,
    credibility_score: float = 0.90,
    published_date: datetime | None = datetime(2026, 11, 29, 12, 0, 0),
) -> ArticleView:
    return ArticleView(
        id=art_id,
        title=title,
        summary=summary,
        source=source,
        industry=industry,
        tags=tags if tags is not None else [],
        credibility_score=credibility_score,
        published_date=published_date,
        content_hash=f"hash_{art_id}",
    )


def test_rules_weights_load_and_sum_to_one(tmp_path):
    weights = load_rules_weights()
    assert weights == {"w_interest": 0.5, "w_cred": 0.3, "w_recency": 0.2}
    assert sum(weights.values()) == pytest.approx(1.0)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("w_interest: 0.6\nw_cred: 0.3\nw_recency: 0.3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_rules_weights(config_path=bad_yaml)


def test_tokenizer_lowercases_splits_and_drops_stopwords_and_short_tokens():
    tokens = tokenize("I follow AI/ML ransomware-news & bank fraud for my 2d security course!")
    assert tokens == ["follow", "ransomware", "news", "bank", "fraud", "security", "course"]


def test_industry_match_outranks_identical_non_matching_article():
    ranker = get_ranker("rules")
    profile = UserProfile(interests=["Cybersecurity"], need_text="security")
    matching = _art("a_match", industry="Cybersecurity")
    non_matching = _art("a_other", industry="Clean Energy & EV")

    ranked = ranker.rank(profile, [non_matching, matching])
    assert [r.article_id for r in ranked] == ["a_match", "a_other"]
    assert ranked[0].score > ranked[1].score


def test_recency_ordering_and_missing_date():
    ranker = RulesRanker()
    profile = UserProfile(interests=[], need_text="compute")
    newest = datetime(2026, 11, 29, 12, 0, 0)

    art_newest = _art("a_0d", published_date=newest)
    art_mid = _art("a_3d", published_date=newest - timedelta(days=3))
    art_old = _art("a_10d", published_date=newest - timedelta(days=10))
    art_none = _art("a_none", published_date=None)

    ranked = ranker.rank(profile, [art_none, art_old, art_mid, art_newest])
    by_id = {r.article_id: r for r in ranked}
    assert [r.article_id for r in ranked[:2]] == ["a_0d", "a_3d"]
    assert by_id["a_10d"].score == pytest.approx(by_id["a_none"].score)
    # Between equal scores, dated >7d outranks missing date in tie-breaker (published_date desc)
    assert [r.article_id for r in ranked[2:]] == ["a_10d", "a_none"]


def test_ties_deterministic_all_articles_once_ranks_1_to_n_and_repeatable():
    ranker = RulesRanker()
    profile = UserProfile(interests=["Artificial Intelligence"], need_text="reasoning models")
    d_newer = datetime(2026, 11, 29, 10, 0, 0)
    d_older = datetime(2026, 11, 28, 10, 0, 0)

    # Identical score for b and a (same date -> id asc puts a before b), c has older date -> lower recency
    articles = [
        _art("id_b", published_date=d_newer),
        _art("id_a", published_date=d_newer),
        _art("id_c", published_date=d_older),
    ]

    first = ranker.rank(profile, articles)
    second = ranker.rank(profile, articles)
    assert first == second
    assert [r.rank for r in first] == [1, 2, 3]
    assert [r.article_id for r in first] == ["id_a", "id_b", "id_c"]
    assert len({r.article_id for r in first}) == len(articles)


def test_registry_and_load_pool_articles(tmp_path):
    class DummyRanker(Ranker):
        name = "dummy_test"

        def rank(self, profile: UserProfile, articles: list[ArticleView]) -> list[RankedItem]:
            return [RankedItem(article_id=a.id, score=0.0, rank=i) for i, a in enumerate(articles, 1)]

    from app.rankers import RANKER_REGISTRY

    register_ranker("dummy_test", DummyRanker)
    try:
        assert isinstance(get_ranker("dummy_test"), DummyRanker)
        with pytest.raises(ValueError):
            get_ranker("nonexistent_ranker")
    finally:
        RANKER_REGISTRY.pop("dummy_test", None)

    db_file = tmp_path / "ranker_pool.db"
    eng = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng)
    db = Session()
    try:
        with pytest.raises(ValueError, match="does not exist"):
            load_pool_articles(db, "missing_snapshot")

        db.add(ResearchRun(id="run_1", industry="Artificial Intelligence", status="completed"))
        db.add(
            Article(
                id="art_1",
                run_id="run_1",
                title="AI Reasoning Breakthrough",
                url="https://example.com/1",
                source="TechCrunch",
                published_date="Sat, 28 Nov 2026 12:00:00 +0000",
                summary="Reasoning systems advance.",
                industry="Artificial Intelligence",
                credibility_score=0.95,
                tags=["AI"],
            )
        )
        db.add(StudyPool(id="sp_1", snapshot_id="snap_1", article_id="art_1"))
        db.commit()

        loaded = load_pool_articles(db, "snap_1")
        assert len(loaded) == 1
        assert loaded[0].id == "art_1"
        assert loaded[0].published_date == datetime(2026, 11, 28, 12, 0, 0)
        assert loaded[0].tags == ["AI"]
    finally:
        db.close()
        eng.dispose()
