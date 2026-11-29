from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from typing import Dict, List, Optional, Type

from sqlalchemy.orm import Session

from ..models.db_models import Article, StudyPool


@dataclass(frozen=True)
class UserProfile:
    interests: List[str]
    need_text: str


@dataclass(frozen=True)
class ArticleView:
    id: str
    title: str
    summary: str
    source: str
    industry: str
    tags: List[str]
    credibility_score: float
    published_date: Optional[datetime]
    content_hash: str


@dataclass(frozen=True)
class RankedItem:
    article_id: str
    score: Optional[float]
    rank: int


class Ranker(ABC):
    name: str

    @abstractmethod
    def rank(self, profile: UserProfile, articles: List[ArticleView]) -> List[RankedItem]:
        """Rank all articles for a user profile, returning one RankedItem per article sorted by rank (1..N)."""
        raise NotImplementedError


RANKER_REGISTRY: Dict[str, Type[Ranker]] = {}


def register_ranker(name: str, cls: Type[Ranker]) -> Type[Ranker]:
    RANKER_REGISTRY[name] = cls
    return cls


def get_ranker(name: str) -> Ranker:
    if name not in RANKER_REGISTRY:
        available = ", ".join(sorted(RANKER_REGISTRY.keys())) or "none"
        raise ValueError(f"Unknown ranker '{name}'. Registered rankers: {available}")
    return RANKER_REGISTRY[name]()


def _parse_article_datetime(value: Optional[str]) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except (TypeError, ValueError):
        pass
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def _compute_content_hash(title: str, url: str, summary: str) -> str:
    return hashlib.sha256(f"{title}\n{url}\n{summary}".encode("utf-8")).hexdigest()


def load_pool_articles(db: Session, snapshot_id: str) -> List[ArticleView]:
    """Load ArticleView items for a frozen/dev snapshot by joining study_pool with articles."""
    rows = (
        db.query(Article)
        .join(StudyPool, StudyPool.article_id == Article.id)
        .filter(StudyPool.snapshot_id == snapshot_id)
        .order_by(Article.id.asc())
        .all()
    )
    if not rows:
        raise ValueError(f"Study pool snapshot '{snapshot_id}' does not exist or has no articles.")

    articles: List[ArticleView] = []
    for art in rows:
        summary = art.summary or ""
        articles.append(
            ArticleView(
                id=art.id,
                title=art.title,
                summary=summary,
                source=art.source,
                industry=art.industry,
                tags=list(art.tags or []),
                credibility_score=float(art.credibility_score if art.credibility_score is not None else 0.0),
                published_date=_parse_article_datetime(art.published_date),
                content_hash=_compute_content_hash(art.title, art.url, summary),
            )
        )
    return articles
