from datetime import datetime, timedelta
import math
from pathlib import Path
import sys
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rankers import ArticleView, EmbeddingRanker, UserProfile, get_ranker
from app.rankers.embedding_ranker import MODEL_NAME


def _unit_vec(v0: float, v1: float, v2: float) -> list[float]:
    norm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2) or 1.0
    return [v0 / norm, v1 / norm, v2 / norm]


class FakeEncoder:
    def __init__(self):
        self.calls: list[list[str]] = []
        self.kwargs_seen: list[dict] = []

    def encode(self, texts, normalize_embeddings=True, batch_size=32, **kwargs):
        self.calls.append(list(texts))
        self.kwargs_seen.append({"normalize_embeddings": normalize_embeddings, "batch_size": batch_size})
        vecs = []
        for t in texts:
            low = t.lower()
            if "ransomware" in low:
                vecs.append(_unit_vec(1.0, 0.0, 0.0))
            elif "fraud" in low:
                vecs.append(_unit_vec(0.7, 0.7, 0.0))
            else:
                vecs.append(_unit_vec(0.0, 0.0, 1.0))
        return vecs


def _art(art_id: str, title: str, summary: str, dt: datetime, content_hash: str) -> ArticleView:
    return ArticleView(
        id=art_id,
        title=title,
        summary=summary,
        source="TestSource",
        industry="Cybersecurity",
        tags=[],
        credibility_score=0.9,
        published_date=dt,
        content_hash=content_hash,
    )


def test_embedding_ranker_registered_and_exposes_metadata(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("STUDY_OFFLINE_MODELS", "1")
    fake = FakeEncoder()
    ranker = EmbeddingRanker(encoder=fake, model_name="nonexistent/fake-model-for-test")
    assert ranker.metadata["model_name"] == "nonexistent/fake-model-for-test"
    assert ranker.metadata["model_revision"] == "unknown"
    assert "sentence_transformers_version" in ranker.metadata
    assert "torch_version" in ranker.metadata
    import os
    assert os.environ.get("HF_HUB_OFFLINE") == "1"

    reg_ranker = get_ranker("embedding")
    assert isinstance(reg_ranker, EmbeddingRanker)
    assert reg_ranker.metadata["model_name"] == MODEL_NAME
    assert "model_revision" in reg_ranker.metadata


def test_embedding_ranker_formatting_cosine_ties_and_cache(tmp_path):
    fake = FakeEncoder()
    ranker = EmbeddingRanker(encoder=fake, cache_dir=tmp_path / "emb_cache")
    profile = UserProfile(interests=["Cybersecurity"], need_text="ransomware attacks")

    assert ranker.format_profile_text(profile) == "Interests: Cybersecurity. Needs: ransomware attacks"

    now = datetime(2026, 11, 29, 12, 0, 0)
    a_ransom = _art("id_r", "Ransomware Hits Hospitals", "Ransomware actors encrypted clinic files.", now, "hash_r")
    a_tie_b = _art("id_b", "Solar Plant", "Solar capacity grew.", now, "hash_b")
    a_tie_a = _art("id_a", "Wind Grid", "Wind capacity grew.", now, "hash_a")
    a_older = _art("id_old", "EV News", "Battery demand rose.", now - timedelta(days=1), "hash_old")

    assert ranker.format_article_text(a_ransom) == "Ransomware Hits Hospitals. Ransomware actors encrypted clinic files."

    first = ranker.rank(profile, [a_older, a_tie_b, a_tie_a, a_ransom])
    assert [r.article_id for r in first] == ["id_r", "id_a", "id_b", "id_old"]
    assert [r.rank for r in first] == [1, 2, 3, 4]
    assert first[0].score == pytest.approx(1.0)
    assert first[1].score == pytest.approx(0.0)
    assert ranker.last_stats["cache_hits"] == 0
    assert ranker.last_stats["cache_misses"] == 4
    assert ranker.last_stats["latency_ms"] >= 0.0
    assert all(kw["normalize_embeddings"] is True and kw["batch_size"] == 32 for kw in fake.kwargs_seen)

    # Second run: all 4 articles hit disk cache; ONLY profile is encoded
    fake.calls.clear()
    second = ranker.rank(profile, [a_older, a_tie_b, a_tie_a, a_ransom])
    assert second == first
    assert ranker.last_stats["cache_hits"] == 4
    assert ranker.last_stats["cache_misses"] == 0
    assert len(fake.calls) == 1
    assert fake.calls[0] == ["Interests: Cybersecurity. Needs: ransomware attacks"]

    # Mutating one content_hash causes exactly 1 miss + 3 hits
    fake.calls.clear()
    a_ransom_v2 = _art("id_r", "Ransomware Hits Hospitals", "Updated summary.", now, "hash_r_v2")
    ranker.rank(profile, [a_older, a_tie_b, a_tie_a, a_ransom_v2])
    assert ranker.last_stats["cache_hits"] == 3
    assert ranker.last_stats["cache_misses"] == 1
    assert len(fake.calls) == 2
    assert len(fake.calls[1]) == 1


@pytest.mark.slow
def test_embedding_ranker_real_model_semantic_relevance(tmp_path):
    ranker = EmbeddingRanker(cache_dir=tmp_path / "slow_emb_cache")
    profile = UserProfile(interests=[], need_text="ransomware attack on hospital")
    now = datetime(2026, 11, 29, 12, 0, 0)

    hospital_ransom = _art(
        "art_ransom",
        "Healthcare Network Faces Ransomware Disruption",
        "A ransomware attack forced regional hospital clinics offline and disrupted patient care systems.",
        now,
        "slow_hash_1",
    )
    recipe_art = _art(
        "art_recipe",
        "Classic Homemade Tomato Soup Recipe",
        "Simmer roasted tomatoes with garlic, basil, and olive oil for twenty minutes before blending.",
        now,
        "slow_hash_2",
    )

    ranked = ranker.rank(profile, [recipe_art, hospital_ransom])
    assert [r.article_id for r in ranked] == ["art_ransom", "art_recipe"]
    assert ranked[0].score > ranked[1].score
    assert ranker.metadata["sentence_transformers_version"] != "unknown"
    assert ranker.metadata["torch_version"] != "unknown"
