from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

from .base import ArticleView, RankedItem, Ranker, UserProfile, register_ranker

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EPOCH_UTC = datetime(1970, 1, 1)

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_EMBEDDING_CACHE_DIR = REPO_ROOT / "study" / "cache" / "embeddings"


def _package_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _to_naive_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _to_float_list(vec: Any) -> List[float]:
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    return [float(x) for x in vec]


def _dot(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    return float(sum(a * b for a, b in zip(vec_a, vec_b)))


def _apply_offline_models_env() -> None:
    if os.getenv("STUDY_OFFLINE_MODELS", "").strip().lower() in ("1", "true", "yes", "on"):
        os.environ["HF_HUB_OFFLINE"] = "1"


def _resolve_model_revision(model_name: str, encoder: Any = None) -> str:
    """Return local HuggingFace snapshot commit hash if available, otherwise 'unknown'."""
    if encoder is not None:
        try:
            first_mod = encoder._first_module()
            auto_model = getattr(first_mod, "auto_model", None)
            commit_hash = getattr(getattr(auto_model, "config", None), "_commit_hash", None)
            if commit_hash:
                return str(commit_hash)
        except Exception:
            pass

    try:
        from huggingface_hub import snapshot_download

        snapshot_path = snapshot_download(model_name, local_files_only=True)
        rev = Path(snapshot_path).name
        if rev:
            return rev
    except Exception:
        pass
    return "unknown"


class EmbeddingRanker(Ranker):
    name = "embedding"

    def __init__(
        self,
        encoder: Any = None,
        cache_dir: Optional[Path] = None,
        model_name: str = MODEL_NAME,
        batch_size: int = 32,
    ):
        _apply_offline_models_env()
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_EMBEDDING_CACHE_DIR
        self._encoder = encoder
        self.metadata: Dict[str, Any] = {
            "model_name": self.model_name,
            "model_revision": _resolve_model_revision(self.model_name, encoder=encoder),
            "sentence_transformers_version": _package_version("sentence-transformers"),
            "torch_version": _package_version("torch"),
        }
        self.last_stats: Dict[str, Any] = {
            "latency_ms": 0.0,
            "encode_ms": 0.0,
            "model_load_ms": 0.0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    def _get_encoder(self) -> tuple[Any, float]:
        if self._encoder is not None:
            return self._encoder, 0.0
        _apply_offline_models_env()
        t0 = time.perf_counter()
        from sentence_transformers import SentenceTransformer

        self._encoder = SentenceTransformer(self.model_name, device="cpu")
        load_ms = (time.perf_counter() - t0) * 1000.0
        if self.metadata.get("model_revision") == "unknown":
            self.metadata["model_revision"] = _resolve_model_revision(
                self.model_name, encoder=self._encoder
            )
        return self._encoder, load_ms

    def _cache_path(self, content_hash: str) -> Path:
        key = hashlib.sha256(f"{self.model_name}{content_hash}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.json"

    def _read_cached_embedding(self, content_hash: str) -> Optional[List[float]]:
        path = self._cache_path(content_hash)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list) and data:
                return [float(x) for x in data]
        except Exception:
            return None
        return None

    def _write_cached_embedding(self, content_hash: str, vector: List[float]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_path(content_hash)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(vector, fh)

    @staticmethod
    def format_profile_text(profile: UserProfile) -> str:
        interests_str = ", ".join(profile.interests)
        return f"Interests: {interests_str}. Needs: {profile.need_text}"

    @staticmethod
    def format_article_text(article: ArticleView) -> str:
        return f"{article.title}. {article.summary}"

    def rank(self, profile: UserProfile, articles: List[ArticleView]) -> List[RankedItem]:
        t_start = time.perf_counter()
        if not articles:
            self.last_stats = {
                "latency_ms": 0.0,
                "encode_ms": 0.0,
                "model_load_ms": 0.0,
                "cache_hits": 0,
                "cache_misses": 0,
            }
            return []

        article_vectors: List[Optional[List[float]]] = [None] * len(articles)
        miss_indices: List[int] = []
        miss_texts: List[str] = []
        cache_hits = 0

        for idx, art in enumerate(articles):
            cached = self._read_cached_embedding(art.content_hash)
            if cached is not None:
                article_vectors[idx] = cached
                cache_hits += 1
            else:
                miss_indices.append(idx)
                miss_texts.append(self.format_article_text(art))

        cache_misses = len(miss_indices)
        encoder, model_load_ms = self._get_encoder()

        # Encode profile fresh on every call + only cache-miss articles
        profile_text = self.format_profile_text(profile)
        t_enc_start = time.perf_counter()
        profile_raw = encoder.encode(
            [profile_text],
            normalize_embeddings=True,
            batch_size=self.batch_size,
        )
        profile_vec = _to_float_list(profile_raw[0])

        if miss_texts:
            miss_raw = encoder.encode(
                miss_texts,
                normalize_embeddings=True,
                batch_size=self.batch_size,
            )
            for idx, vec_raw in zip(miss_indices, miss_raw):
                vec = _to_float_list(vec_raw)
                article_vectors[idx] = vec
                self._write_cached_embedding(articles[idx].content_hash, vec)

        encode_ms = (time.perf_counter() - t_enc_start) * 1000.0

        scored = []
        for idx, art in enumerate(articles):
            vec = article_vectors[idx] or []
            sim = _dot(profile_vec, vec)
            art_dt = _to_naive_utc(art.published_date)
            tie_ts = (art_dt - EPOCH_UTC).total_seconds() if art_dt is not None else float("-inf")
            scored.append((art.id, sim, tie_ts))

        scored.sort(key=lambda item: (-item[1], -item[2], item[0]))

        total_ms = (time.perf_counter() - t_start) * 1000.0
        self.last_stats = {
            "latency_ms": round(total_ms, 2),
            "encode_ms": round(encode_ms, 2),
            "model_load_ms": round(model_load_ms, 2),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
        }

        return [
            RankedItem(article_id=art_id, score=score, rank=rank_idx)
            for rank_idx, (art_id, score, _) in enumerate(scored, start=1)
        ]


register_ranker("embedding", EmbeddingRanker)
