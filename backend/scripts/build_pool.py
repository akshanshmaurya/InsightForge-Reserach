"""Build a reproducible, quality-filtered article pool snapshot for the study.

Runs CollectorAgent in STUDY_MODE across target industries, applies strict
provenance, verification, length, recency, and deduplication filters, selects a
stratified subset (max 25% per industry), writes ``study/<snapshot_id>.json``,
and persists corresponding rows in ``research_runs``, ``articles``, and
``study_pool``.
"""

import argparse
import asyncio
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
import uuid

from sqlalchemy.orm import Session

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.collector_agent import CollectorAgent
from app.agents.verifier_agent import VerifierAgent
from app.config import settings
from app.database import Base, SessionLocal, engine
from app.models.db_models import Article, ResearchRun, StudyPool


def normalize_title(title: str) -> str:
    cleaned = re.sub(r"\s*-\s*[A-Za-z0-9\.\s]+$", "", title or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return re.sub(r"[^a-z0-9]", "", cleaned.lower())


def normalize_url(url: str) -> str:
    return (url or "").split("?")[0].split("#")[0].strip().rstrip("/").lower()


def compute_content_hash(title: str, url: str, summary: str) -> str:
    payload = f"{title}\n{url}\n{summary}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_published_datetime(value: Optional[str]) -> Optional[datetime]:
    """Parse RFC-2822 or ISO-8601 publish date strings into naive UTC datetimes."""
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
        iso_candidate = raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def _parse_fetched_at(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    return parse_published_datetime(value)


def filter_and_dedup_candidates(
    candidates: List[Dict[str, Any]],
    max_age_days: int = 7,
    min_summary_chars: int = 200,
    now: Optional[datetime] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Apply study quality filters and deduplicate by normalized title and URL."""
    verifier = VerifierAgent()
    ref_now = now or datetime.utcnow()
    cutoff = ref_now - timedelta(days=max_age_days)

    dropped: Dict[str, int] = {
        "non_live": 0,
        "promotional": 0,
        "unverified": 0,
        "short_summary": 0,
        "missing_published_date": 0,
        "invalid_published_date": 0,
        "too_old": 0,
        "duplicate": 0,
    }

    eligible: List[Dict[str, Any]] = []
    seen_titles = set()
    seen_urls = set()

    for raw in candidates:
        art = dict(raw)

        if art.get("source_type") != "live":
            dropped["non_live"] += 1
            continue

        title = art.get("title", "")
        summary = (art.get("summary") or "").strip()
        raw_content = art.get("raw_content") or ""
        combined_text = f"{summary} {raw_content}".strip()

        if verifier._is_promotional(title) or verifier._is_promotional(combined_text):
            dropped["promotional"] += 1
            continue

        cred_score = verifier._calculate_credibility(art.get("source", ""), title, combined_text)
        extractions = verifier._extract_facts_and_entities(title, combined_text)
        art["credibility_score"] = cred_score
        art["is_verified"] = cred_score >= 0.65
        art["key_facts"] = extractions["facts"]
        art["key_stats"] = extractions["stats"]
        art["entities"] = extractions["entities"]
        art["tags"] = extractions["tags"]

        if art["is_verified"] is not True:
            dropped["unverified"] += 1
            continue

        if len(summary) < min_summary_chars:
            dropped["short_summary"] += 1
            continue

        raw_pub = art.get("published_date")
        if not raw_pub or not str(raw_pub).strip():
            dropped["missing_published_date"] += 1
            continue

        pub_dt = parse_published_datetime(str(raw_pub))
        if pub_dt is None:
            dropped["invalid_published_date"] += 1
            continue

        if pub_dt < cutoff:
            dropped["too_old"] += 1
            continue

        norm_t = normalize_title(art.get("clean_title") or title)
        norm_u = normalize_url(art.get("url", ""))
        if (norm_t and norm_t in seen_titles) or (norm_u and norm_u in seen_urls):
            dropped["duplicate"] += 1
            continue

        if norm_t:
            seen_titles.add(norm_t)
        if norm_u:
            seen_urls.add(norm_u)

        art["_parsed_published_dt"] = pub_dt
        art["id"] = art.get("id") or f"art_{uuid.uuid4().hex[:8]}"
        art["content_hash"] = compute_content_hash(
            art.get("clean_title") or title,
            art.get("url", ""),
            summary,
        )
        eligible.append(art)

    return eligible, dropped


def stratify_select(
    articles: List[Dict[str, Any]],
    size: int = 90,
    max_industry_share: float = 0.25,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Select up to `size` articles round-robin across industries, capping any single industry at 25%."""
    if size <= 0 or not articles:
        warning = (
            f"Warning: 0 articles selected (requested {size})." if size > 0 else None
        )
        return [], warning

    cap = max(1, math.floor(size * max_industry_share)) if size >= 4 else 1

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for art in articles:
        buckets[art.get("industry", "Unknown")].append(art)

    for ind in buckets:
        buckets[ind].sort(
            key=lambda a: (
                a.get("_parsed_published_dt") or datetime.min,
                a.get("credibility_score", 0.0),
            ),
            reverse=True,
        )

    selected: List[Dict[str, Any]] = []
    counts_per_ind: Counter = Counter()
    ordered_industries = list(buckets.keys())

    while len(selected) < size:
        progressed = False
        for ind in ordered_industries:
            if len(selected) >= size:
                break
            if counts_per_ind[ind] >= cap:
                continue
            if buckets[ind]:
                selected.append(buckets[ind].pop(0))
                counts_per_ind[ind] += 1
                progressed = True
        if not progressed:
            break

    warning_msg: Optional[str] = None
    if len(selected) < size:
        warning_msg = (
            f"Warning: Only {len(selected)} articles met criteria under the "
            f"{int(max_industry_share * 100)}% per-industry cap ({cap}/industry); requested {size}."
        )

    return selected, warning_msg


def format_pool_record(art: Dict[str, Any]) -> Dict[str, Any]:
    title = art.get("clean_title") or art.get("title", "")
    summary = (art.get("summary") or "").strip()
    url = art.get("url", "")
    return {
        "id": art["id"],
        "title": title,
        "source": art.get("source", ""),
        "url": url,
        "published_date": art.get("published_date"),
        "summary": summary,
        "industry": art.get("industry", ""),
        "credibility_score": art.get("credibility_score", 0.0),
        "content_hash": art.get("content_hash") or compute_content_hash(title, url, summary),
    }


def compute_stats_report(
    selected: List[Dict[str, Any]],
    total_raw: int,
    eligible_count: int,
    dropped: Dict[str, int],
    snapshot_id: str,
    target_size: int,
    warning_msg: Optional[str],
) -> Dict[str, Any]:
    industry_counts = dict(Counter(a.get("industry", "Unknown") for a in selected))
    source_counts = dict(Counter(a.get("source", "Unknown") for a in selected))

    parsed_dates = [
        a.get("_parsed_published_dt") or parse_published_datetime(a.get("published_date"))
        for a in selected
    ]
    valid_dates = [d for d in parsed_dates if d is not None]
    date_range = (
        {
            "min": min(valid_dates).isoformat(),
            "max": max(valid_dates).isoformat(),
        }
        if valid_dates
        else {"min": None, "max": None}
    )

    return {
        "snapshot_id": snapshot_id,
        "target_size": target_size,
        "selected_count": len(selected),
        "total_raw_candidates": total_raw,
        "eligible_before_cap": eligible_count,
        "dropped_by_filter": dropped,
        "counts_per_industry": industry_counts,
        "counts_per_source": source_counts,
        "date_range": date_range,
        "warning": warning_msg,
    }


def print_stats_report(stats: Dict[str, Any]) -> None:
    print(f"\n=== Study Pool Report ({stats['snapshot_id']}) ===")
    print(
        f"Raw candidates: {stats['total_raw_candidates']} | "
        f"Eligible: {stats['eligible_before_cap']} | "
        f"Selected: {stats['selected_count']} / {stats['target_size']}"
    )
    if stats.get("warning"):
        print(stats["warning"])

    print("\nDropped by filter:")
    for key, val in stats["dropped_by_filter"].items():
        print(f"  - {key}: {val}")

    print("\nCounts per industry:")
    for ind, count in sorted(stats["counts_per_industry"].items()):
        print(f"  - {ind}: {count}")

    print("\nCounts per source:")
    for src, count in sorted(stats["counts_per_source"].items()):
        print(f"  - {src}: {count}")

    dr = stats["date_range"]
    print(f"\nPublished date range (UTC): {dr['min']} .. {dr['max']}")


def check_snapshot_conflict(
    snapshot_id: str,
    output_path: Path,
    db: Session,
    force: bool = False,
) -> None:
    existing_rows = db.query(StudyPool).filter(StudyPool.snapshot_id == snapshot_id).count()
    file_exists = output_path.exists()
    if (existing_rows > 0 or file_exists) and not force:
        reasons = []
        if existing_rows > 0:
            reasons.append(f"{existing_rows} rows in study_pool")
        if file_exists:
            reasons.append(f"file {output_path}")
        raise FileExistsError(
            f"Snapshot '{snapshot_id}' already exists ({', '.join(reasons)}). "
            "Pass --force to overwrite."
        )


async def collect_candidates_study_mode(
    industries: List[str],
    per_industry_limit: int = 50,
    per_feed_limit: int = 25,
) -> List[Dict[str, Any]]:
    collector = CollectorAgent()
    all_candidates: List[Dict[str, Any]] = []
    for industry in industries:
        state = await collector.run(
            {"industry": industry, "max_articles": per_industry_limit},
            study_mode=True,
            max_per_feed=per_feed_limit,
        )
        all_candidates.extend(state.get("collected_articles", []))
    return all_candidates


def build_pool(
    snapshot_id: str = "pool_dev",
    industries: Optional[List[str]] = None,
    size: int = 90,
    max_age_days: int = 7,
    min_summary_chars: int = 200,
    force: bool = False,
    study_dir: Optional[Path] = None,
    db: Optional[Session] = None,
    collector_fn=None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    target_industries = industries or list(settings.DEFAULT_INDUSTRIES)
    out_dir = study_dir or (REPO_ROOT / "study")
    output_path = out_dir / f"{snapshot_id}.json"

    owns_session = db is None
    if db is None:
        Base.metadata.create_all(bind=engine)
        db = SessionLocal()

    try:
        check_snapshot_conflict(snapshot_id, output_path, db, force=force)

        if collector_fn is not None:
            raw_candidates = collector_fn(target_industries)
        else:
            raw_candidates = asyncio.run(collect_candidates_study_mode(target_industries))

        eligible, dropped = filter_and_dedup_candidates(
            raw_candidates,
            max_age_days=max_age_days,
            min_summary_chars=min_summary_chars,
            now=now,
        )
        selected, warning_msg = stratify_select(eligible, size=size)

        if force:
            db.query(StudyPool).filter(StudyPool.snapshot_id == snapshot_id).delete()
            db.commit()

        run_id = f"run_pool_{snapshot_id}_{uuid.uuid4().hex[:6]}"
        run_rec = ResearchRun(
            id=run_id,
            industry=", ".join(target_industries)[:100],
            status="completed",
            completed_at=datetime.utcnow(),
            total_articles=len(selected),
            trigger_type="pool_build",
            sentiment_summary={},
            execution_log=[],
        )
        db.add(run_rec)
        db.flush()

        json_records: List[Dict[str, Any]] = []
        for art in selected:
            record = format_pool_record(art)
            json_records.append(record)

            db_article = Article(
                id=art["id"],
                run_id=run_id,
                title=record["title"],
                url=record["url"],
                source=record["source"] or "Online Source",
                published_date=record["published_date"],
                summary=record["summary"],
                raw_content=art.get("raw_content", ""),
                industry=record["industry"],
                credibility_score=record["credibility_score"],
                is_verified=True,
                sentiment_label=art.get("sentiment_label", "Neutral"),
                sentiment_score=art.get("sentiment_score", 0.0),
                key_facts=art.get("key_facts", []),
                key_stats=art.get("key_stats", []),
                entities=art.get("entities", []),
                tags=art.get("tags", []),
                sentiment_signals=art.get("sentiment_signals", {}),
                feed_url=art.get("feed_url"),
                fetched_at=_parse_fetched_at(art.get("fetched_at")),
                http_status=art.get("http_status"),
                source_type="live",
            )
            db.merge(db_article)
            db.flush()

            pool_row = StudyPool(
                id=f"sp_{uuid.uuid4().hex[:10]}",
                snapshot_id=snapshot_id,
                article_id=db_article.id,
            )
            db.add(pool_row)

        db.commit()

        out_dir.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(json_records, fh, indent=2, ensure_ascii=False)

        stats = compute_stats_report(
            selected=selected,
            total_raw=len(raw_candidates),
            eligible_count=len(eligible),
            dropped=dropped,
            snapshot_id=snapshot_id,
            target_size=size,
            warning_msg=warning_msg,
        )
        stats["output_path"] = str(output_path)
        return stats
    finally:
        if owns_session:
            db.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a reproducible live RSS article pool snapshot for the study."
    )
    parser.add_argument(
        "--snapshot-id",
        default="pool_dev",
        help="Snapshot identifier (default: pool_dev). Writes study/<snapshot-id>.json.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=90,
        help="Maximum pool size (default: 90; stratified max 25%% per industry).",
    )
    parser.add_argument(
        "--max-age-days",
        type=int,
        default=7,
        help="Maximum article age in days (default: 7).",
    )
    parser.add_argument(
        "--industries",
        nargs="+",
        default=None,
        help="Optional list of industries (default: all DEFAULT_INDUSTRIES).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing snapshot_id in study_pool and study/<snapshot-id>.json.",
    )
    args = parser.parse_args()

    try:
        stats = build_pool(
            snapshot_id=args.snapshot_id,
            industries=args.industries,
            size=args.size,
            max_age_days=args.max_age_days,
            force=args.force,
        )
    except FileExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print_stats_report(stats)
    print(f"Saved snapshot JSON: {stats['output_path']}")


if __name__ == "__main__":
    main()
