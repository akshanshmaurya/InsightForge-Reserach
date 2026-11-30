"""Deterministic per-participant review-set builder and blind payload helper."""

from __future__ import annotations

import hashlib
import logging
import random
from typing import Any, Dict, List, Optional, Set
import uuid

from sqlalchemy.orm import Session

from ..database import SessionLocal
from ..models.db_models import Article, RankerOutput, ReviewItem, StudyParticipant, StudyPool

logger = logging.getLogger(__name__)

REVIEW_RANKERS = ("rules", "embedding", "llm")
TOP_K_PER_RANKER = 10
RANDOM_CONTROL_COUNT = 5


def _seed_from_sha256(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")


def compute_overlap_counts(items: List[ReviewItem]) -> Dict[int, int]:
    """Return {1: count, 2: count, 3: count} across union items (excludes random controls)."""
    counts = {1: 0, 2: 0, 3: 0}
    for item in items:
        if item.is_random_control:
            continue
        k = len(item.source_rankers or [])
        if k in counts:
            counts[k] += 1
        else:
            counts[k] = counts.get(k, 0) + 1
    return counts


def build_review_set(
    participant_id: str,
    db: Optional[Session] = None,
    *,
    commit: bool = True,
) -> List[ReviewItem]:
    """Build or return the participant's blind review_items set deterministically."""
    owns_db = db is None
    session = db if db is not None else SessionLocal()
    try:
        existing = (
            session.query(ReviewItem)
            .filter(ReviewItem.participant_id == participant_id)
            .order_by(ReviewItem.displayed_position.asc())
            .all()
        )
        if existing:
            if owns_db:
                session.expunge_all()
            return existing

        participant = (
            session.query(StudyParticipant)
            .filter(StudyParticipant.id == participant_id)
            .first()
        )
        if participant is None:
            raise ValueError(f"Participant '{participant_id}' not found.")

        source_rankers_by_article: Dict[str, List[str]] = {}
        for ranker_name in REVIEW_RANKERS:
            top_rows = (
                session.query(RankerOutput)
                .filter(
                    RankerOutput.participant_id == participant_id,
                    RankerOutput.ranker == ranker_name,
                )
                .order_by(RankerOutput.rank.asc(), RankerOutput.article_id.asc())
                .limit(TOP_K_PER_RANKER)
                .all()
            )
            if not top_rows:
                raise ValueError(
                    f"Missing ranker_outputs for participant '{participant_id}', ranker '{ranker_name}'."
                )
            for row in top_rows:
                source_rankers_by_article.setdefault(row.article_id, []).append(ranker_name)

        union_ids: Set[str] = set(source_rankers_by_article.keys())

        pool_rows = (
            session.query(StudyPool.article_id)
            .filter(StudyPool.snapshot_id == participant.snapshot_id)
            .order_by(StudyPool.article_id.asc())
            .all()
        )
        if pool_rows:
            all_candidate_ids = {row[0] for row in pool_rows}
        else:
            out_rows = (
                session.query(RankerOutput.article_id)
                .filter(RankerOutput.participant_id == participant_id)
                .distinct()
                .all()
            )
            all_candidate_ids = {row[0] for row in out_rows}

        remaining_ids = sorted(all_candidate_ids - union_ids)
        control_k = min(RANDOM_CONTROL_COUNT, len(remaining_ids))
        control_rng = random.Random(_seed_from_sha256(participant.code))
        control_ids = control_rng.sample(remaining_ids, control_k) if control_k > 0 else []
        control_set = set(control_ids)

        combined_ids = sorted(union_ids | control_set)
        if len(combined_ids) != len(union_ids) + len(control_set):
            raise RuntimeError("Duplicate article_id detected while building review set.")

        order_rng = random.Random(_seed_from_sha256(f"{participant.code}order"))
        order_rng.shuffle(combined_ids)

        created_items: List[ReviewItem] = []
        for pos, article_id in enumerate(combined_ids, start=1):
            item = ReviewItem(
                id=f"rev_{uuid.uuid4().hex[:12]}",
                participant_id=participant_id,
                article_id=article_id,
                displayed_position=pos,
                source_rankers=list(source_rankers_by_article.get(article_id, [])),
                is_random_control=(article_id in control_set),
            )
            session.add(item)
            created_items.append(item)

        if commit:
            session.commit()
        else:
            session.flush()

        overlaps = compute_overlap_counts(created_items)
        logger.info(
            "Built review_set participant_id=%s size=%d random_controls=%d overlaps(1/2/3)=%d/%d/%d",
            participant_id,
            len(created_items),
            len(control_set),
            overlaps[1],
            overlaps[2],
            overlaps[3],
        )

        if owns_db:
            session.expunge_all()
        return created_items
    finally:
        if owns_db:
            session.close()


def get_review_payload(
    participant_id: str,
    db: Optional[Session] = None,
) -> List[Dict[str, Any]]:
    """Return strictly participant-blind review articles sorted by displayed_position."""
    owns_db = db is None
    session = db if db is not None else SessionLocal()
    try:
        rows = (
            session.query(ReviewItem, Article)
            .join(Article, Article.id == ReviewItem.article_id)
            .filter(ReviewItem.participant_id == participant_id)
            .order_by(ReviewItem.displayed_position.asc())
            .all()
        )
        return [
            {
                "article_id": rev.article_id,
                "title": art.title,
                "source": art.source,
                "summary": art.summary or "",
                "displayed_position": rev.displayed_position,
            }
            for rev, art in rows
        ]
    finally:
        if owns_db:
            session.close()
