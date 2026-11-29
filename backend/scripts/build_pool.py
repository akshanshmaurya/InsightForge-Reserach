"""Build a reproducible, quality-filtered article pool snapshot for the study.

Runs CollectorAgent in STUDY_MODE across target industries, enriches short RSS
summaries via ``SummaryEnricher`` (with ``study/cache/`` disk caching), applies
verification, length, recency, and deduplication filters, selects a balanced
round-robin subset (<= 25% of the final selected count per industry), writes:
- Full snapshot (with summaries): ``study/data/<snapshot_id>.json`` (git-ignored)
- Public manifest (no summaries): ``study/<snapshot_id>_public.json`` (tracked)
and persists rows in ``research_runs``, ``articles``, and ``study_pool``.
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
import random
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple
import uuid

from sqlalchemy.orm import Session

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.collector_agent import CollectorAgent, INDUSTRY_RSS_FEEDS
from app.agents.summary_enricher import SummaryEnricher
from app.agents.text_utils import clean_text
from app.agents.verifier_agent import VerifierAgent
from app.config import settings
from app.database import Base, SessionLocal, engine
from app.models.db_models import Article, ResearchRun, StudyPool


def normalize_title(title: str, source: Optional[str] = None) -> str:
    cleaned = clean_text(title or "")
    if source:
        src_norm = clean_text(source).lower()
        match = re.match(r"^(.*?)\s+(?:-|\|)\s+([^|\-]+)$", cleaned)
        if match and match.group(2).strip().lower() == src_norm and match.group(1).strip():
            cleaned = match.group(1).strip()
    return re.sub(r"[^a-z0-9]", "", cleaned.lower())


def normalize_url(url: str) -> str:
    return (url or "").split("?")[0].split("#")[0].strip().rstrip("/").lower()


def compute_content_hash(title: str, url: str, summary: str) -> str:
    payload = f"{title}\n{url}\n{summary}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalize_summary(text: str, max_chars: int = 500) -> str:
    """Clean text, trim to last sentence boundary <= max_chars (or word boundary + '…'), and ensure clean ending."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""

    if len(cleaned) <= max_chars:
        result = cleaned
    else:
        window = cleaned[: max_chars + 1]
        sentence_matches = [
            m for m in re.finditer(r"[.!?][\"'”’\)]?(?=\s|$)", window) if m.end() <= max_chars
        ]
        if sentence_matches:
            result = cleaned[: sentence_matches[-1].end()].strip()
        else:
            limit = max(1, max_chars - 1)
            if limit < len(cleaned) and cleaned[limit].isspace():
                prefix = cleaned[:limit].rstrip(" ,;:-")
            else:
                last_space = cleaned.rfind(" ", 0, limit + 1)
                if last_space > 0:
                    prefix = cleaned[:last_space].rstrip(" ,;:-")
                else:
                    prefix = cleaned[:limit]
            result = f"{prefix}…"

    if not result.endswith((".", "!", "?", '"', "”", "…")):
        sentence_matches = list(re.finditer(r"[.!?][\"'”’\)]?(?=\s|$)", result))
        if sentence_matches and sentence_matches[-1].end() >= 150:
            result = result[: sentence_matches[-1].end()].strip()
        else:
            if len(result) >= max_chars:
                limit = max(1, max_chars - 1)
                if limit < len(result) and result[limit].isspace():
                    result = result[:limit].rstrip(" ,;:-")
                else:
                    last_space = result.rfind(" ", 0, limit + 1)
                    if last_space > 0:
                        result = result[:last_space].rstrip(" ,;:-")
                    else:
                        result = result[:limit]
            else:
                result = result.rstrip(" ,;:-")
            result = f"{result}…"

    return result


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


def _new_dropped_counts() -> Dict[str, int]:
    return {
        "non_live": 0,
        "missing_published_date": 0,
        "invalid_published_date": 0,
        "too_old": 0,
        "duplicate": 0,
        "page_blocked": 0,
        "promotional": 0,
        "unverified": 0,
        "short_summary": 0,
    }


def prefilter_and_dedup(
    candidates: List[Dict[str, Any]],
    max_age_days: int = 7,
    now: Optional[datetime] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filter live/date/dedup criteria prior to HTTP page enrichment."""
    ref_now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    cutoff = ref_now - timedelta(days=max_age_days)
    dropped = _new_dropped_counts()

    kept: List[Dict[str, Any]] = []
    seen_titles = set()
    seen_urls = set()

    for raw in candidates:
        art = dict(raw)
        if art.get("source_type") != "live":
            dropped["non_live"] += 1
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

        title = art.get("title", "")
        norm_t = normalize_title(art.get("clean_title") or title, source=art.get("source"))
        norm_u = normalize_url(art.get("url", ""))
        if (norm_t and norm_t in seen_titles) or (norm_u and norm_u in seen_urls):
            dropped["duplicate"] += 1
            continue

        if norm_t:
            seen_titles.add(norm_t)
        if norm_u:
            seen_urls.add(norm_u)

        art["_parsed_published_dt"] = pub_dt
        kept.append(art)

    return kept, dropped


def filter_post_enrichment(
    candidates: List[Dict[str, Any]],
    dropped: Optional[Dict[str, int]] = None,
    min_summary_chars: int = 200,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Apply blocked-page, promotional, verification, and summary-length filters after enrichment."""
    verifier = VerifierAgent()
    counts = dict(dropped) if dropped is not None else _new_dropped_counts()
    eligible: List[Dict[str, Any]] = []

    for raw in candidates:
        art = dict(raw)
        if art.get("page_blocked"):
            counts["page_blocked"] += 1
            continue

        title = art.get("title", "")
        summary = (art.get("summary") or "").strip()
        raw_content = art.get("raw_content") or ""
        combined_text = f"{summary} {raw_content}".strip()

        if verifier._is_promotional(title) or verifier._is_promotional(combined_text):
            counts["promotional"] += 1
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
            counts["unverified"] += 1
            continue

        if len(summary) < min_summary_chars:
            counts["short_summary"] += 1
            continue

        if not art.get("summary_source"):
            art["summary_source"] = "rss"

        art["id"] = art.get("id") or f"art_{uuid.uuid4().hex[:8]}"
        art["content_hash"] = compute_content_hash(
            art.get("clean_title") or title,
            art.get("url", ""),
            summary,
        )
        eligible.append(art)

    return eligible, counts


def filter_and_dedup_candidates(
    candidates: List[Dict[str, Any]],
    max_age_days: int = 7,
    min_summary_chars: int = 200,
    now: Optional[datetime] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Apply all study quality filters and deduplicate by normalized title and URL."""
    pre_kept, dropped = prefilter_and_dedup(candidates, max_age_days=max_age_days, now=now)
    return filter_post_enrichment(pre_kept, dropped=dropped, min_summary_chars=min_summary_chars)


def select_balanced(
    articles: List[Dict[str, Any]],
    size: int = 90,
    max_industry_share: float = 0.25,
    max_per_source: Optional[int] = 4,
    target_industries: Optional[List[str]] = None,
    min_industries_with_8: int = 6,
    min_per_industry_target: int = 8,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Select articles round-robin (best credibility then newest) with per-source cap and <=25% final share."""
    warnings: List[str] = []
    if size <= 0 or not articles:
        if size > 0:
            warnings.append(f"Warning: 0 articles selected (requested {size}).")
        return [], warnings

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for art in articles:
        buckets[art.get("industry", "Unknown")].append(art)

    for ind in buckets:
        buckets[ind].sort(
            key=lambda a: (
                a.get("credibility_score", 0.0),
                a.get("_parsed_published_dt") or datetime.min,
            ),
            reverse=True,
        )

    initial_eligible_counts = {ind: len(items) for ind, items in buckets.items()}

    ordered_industries: List[str] = []
    if target_industries:
        for ind in target_industries:
            if ind in buckets and ind not in ordered_industries:
                ordered_industries.append(ind)
    for ind in buckets:
        if ind not in ordered_industries:
            ordered_industries.append(ind)

    selected: List[Dict[str, Any]] = []
    source_counts: Dict[str, Counter] = defaultdict(Counter)
    skipped_for_source_cap: Dict[str, Counter] = defaultdict(Counter)

    while len(selected) < size:
        progressed = False
        for ind in ordered_industries:
            if len(selected) >= size:
                break
            while buckets[ind]:
                candidate = buckets[ind].pop(0)
                src = candidate.get("source") or "Online Source"
                if max_per_source is not None and source_counts[ind][src] >= max_per_source:
                    skipped_for_source_cap[ind][src] += 1
                    continue
                selected.append(candidate)
                source_counts[ind][src] += 1
                progressed = True
                break
        if not progressed:
            break

    # Enforce that no single industry exceeds 25% of the FINAL selected count
    trimmed_for_25_cap: Counter = Counter()
    while selected:
        counts = Counter(a.get("industry", "Unknown") for a in selected)
        if len(counts) < 4:
            warnings.append(
                f"Warning: Only {len(counts)} industries represented; cannot strictly enforce "
                f"<= {int(max_industry_share * 100)}% per industry without emptying the pool."
            )
            break

        cap = max(1, math.floor(len(selected) * max_industry_share))
        over = [(ind, c) for ind, c in counts.items() if c > cap]
        if not over:
            break

        # Drop the lowest-priority (last selected) article from the most over-represented industry
        over.sort(key=lambda pair: pair[1], reverse=True)
        worst_ind = over[0][0]
        for idx in range(len(selected) - 1, -1, -1):
            if selected[idx].get("industry", "Unknown") == worst_ind:
                selected.pop(idx)
                trimmed_for_25_cap[worst_ind] += 1
                break

    all_industries = list(target_industries or ordered_industries)
    final_counts = Counter(a.get("industry", "Unknown") for a in selected)
    quota = math.floor(size / max(1, len(all_industries))) if size >= len(all_industries) else 1

    # Report explicit shortfalls (never silently relax --max-per-source)
    for ind in all_industries:
        got = final_counts.get(ind, 0)
        if got < quota:
            reasons = []
            if skipped_for_source_cap[ind]:
                capped_desc = ", ".join(
                    f"{src}: {cnt} skipped" for src, cnt in skipped_for_source_cap[ind].most_common()
                )
                reasons.append(f"hit --max-per-source={max_per_source} ({capped_desc})")
            avail = initial_eligible_counts.get(ind, 0)
            if avail < quota:
                reasons.append(f"only {avail} eligible articles")
            if trimmed_for_25_cap[ind]:
                reasons.append(f"trimmed {trimmed_for_25_cap[ind]} by final 25% balance cap")
            reason_str = "; ".join(reasons) or "round-robin limit"
            warnings.append(
                f"Warning: Industry '{ind}' reached {got}/{quota} quota ({reason_str})."
            )

    if len(selected) < size:
        warnings.append(
            f"Warning: Only {len(selected)} articles available after quality filters, "
            f"source diversity cap (--max-per-source={max_per_source}), and final "
            f"{int(max_industry_share * 100)}% balance cap (requested {size})."
        )

    rich_industries = [ind for ind in all_industries if final_counts.get(ind, 0) >= min_per_industry_target]
    if len(rich_industries) < min_industries_with_8:
        shortfall = [
            f"{ind} ({final_counts.get(ind, 0)})"
            for ind in all_industries
            if final_counts.get(ind, 0) < min_per_industry_target
        ]
        warnings.append(
            f"Warning: Only {len(rich_industries)} industries have >= {min_per_industry_target} articles "
            f"(target >= {min_industries_with_8}). Shortfall industries: {', '.join(shortfall)}."
        )

    return selected, warnings


# Backwards-compatible alias for any external caller
def stratify_select(
    articles: List[Dict[str, Any]],
    size: int = 90,
    max_industry_share: float = 0.25,
    max_per_source: Optional[int] = 4,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    selected, warnings = select_balanced(
        articles,
        size=size,
        max_industry_share=max_industry_share,
        max_per_source=max_per_source,
    )
    return selected, (warnings[0] if warnings else None)


def format_full_record(art: Dict[str, Any]) -> Dict[str, Any]:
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
        "summary_original_chars": art.get("summary_original_chars", len(summary)),
        "industry": art.get("industry", ""),
        "credibility_score": art.get("credibility_score", 0.0),
        "content_hash": art.get("content_hash") or compute_content_hash(title, url, summary),
        "summary_source": art.get("summary_source") or "rss",
    }


def format_public_record(full_record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": full_record["id"],
        "title": full_record["title"],
        "source": full_record["source"],
        "url": full_record["url"],
        "published_date": full_record["published_date"],
        "summary_original_chars": full_record["summary_original_chars"],
        "industry": full_record["industry"],
        "content_hash": full_record["content_hash"],
        "summary_source": full_record["summary_source"],
    }


def _length_stats(lengths: List[int]) -> Dict[str, Any]:
    if not lengths:
        return {"min": 0, "median": 0, "max": 0}
    return {
        "min": min(lengths),
        "median": statistics.median(lengths),
        "max": max(lengths),
    }


def compute_stats_report(
    selected: List[Dict[str, Any]],
    total_raw: int,
    eligible_count: int,
    dropped: Dict[str, int],
    snapshot_id: str,
    target_size: int,
    warnings: List[str],
) -> Dict[str, Any]:
    industry_counts = dict(Counter(a.get("industry", "Unknown") for a in selected))
    source_counts = dict(Counter(a.get("source", "Unknown") for a in selected))
    per_industry_source_counts: Dict[str, Dict[str, int]] = {}
    for ind in sorted(industry_counts.keys()):
        ind_items = [a for a in selected if a.get("industry", "Unknown") == ind]
        per_industry_source_counts[ind] = dict(Counter(a.get("source", "Unknown") for a in ind_items))

    titles_differ_from_raw = sum(
        1
        for a in selected
        if a.get("raw_title") is not None
        and (a.get("clean_title") or a.get("title", "")) != a.get("raw_title")
    )
    summary_source_counts = dict(Counter(a.get("summary_source") or "rss" for a in selected))

    before_lengths = [
        int(a.get("summary_original_chars", len((a.get("summary") or "").strip())))
        for a in selected
    ]
    after_lengths = [len((a.get("summary") or "").strip()) for a in selected]

    by_source_lengths: Dict[str, Dict[str, Any]] = {}
    for ssrc in sorted(summary_source_counts.keys()):
        items = [a for a in selected if (a.get("summary_source") or "rss") == ssrc]
        b_lens = [int(a.get("summary_original_chars", len((a.get("summary") or "").strip()))) for a in items]
        a_lens = [len((a.get("summary") or "").strip()) for a in items]
        by_source_lengths[ssrc] = {
            "count": len(items),
            "before": _length_stats(b_lens),
            "after": _length_stats(a_lens),
        }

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
        "per_industry_source_counts": per_industry_source_counts,
        "titles_differ_from_raw": titles_differ_from_raw,
        "counts_per_summary_source": summary_source_counts,
        "summary_lengths": {
            "before": _length_stats(before_lengths),
            "after": _length_stats(after_lengths),
            "by_summary_source": by_source_lengths,
        },
        "date_range": date_range,
        "warnings": warnings,
        "warning": warnings[0] if warnings else None,
    }


def print_stats_report(stats: Dict[str, Any]) -> None:
    print(f"\n=== Study Pool Report ({stats['snapshot_id']}) ===")
    print(
        f"Raw candidates: {stats['total_raw_candidates']} | "
        f"Eligible: {stats['eligible_before_cap']} | "
        f"Selected: {stats['selected_count']} / {stats['target_size']}"
    )
    for w in stats.get("warnings", []):
        print(w)

    print("\nDropped by filter:")
    for key, val in stats["dropped_by_filter"].items():
        print(f"  - {key}: {val}")

    print("\nCounts per industry:")
    for ind, count in sorted(stats["counts_per_industry"].items()):
        print(f"  - {ind}: {count}")

    print("\nPer-industry per-source count table:")
    for ind, src_map in sorted(stats.get("per_industry_source_counts", {}).items()):
        total_ind = sum(src_map.values())
        print(f"  {ind} (total={total_ind}):")
        for src, cnt in sorted(src_map.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"    - {src}: {cnt}")

    print("\nCounts per source:")
    for src, count in sorted(stats["counts_per_source"].items()):
        print(f"  - {src}: {count}")

    print(
        f"\nTitles differing from raw RSS title: "
        f"{stats.get('titles_differ_from_raw', 0)} / {stats['selected_count']}"
    )

    print("\nCounts per summary_source:")
    for ssrc, count in sorted(stats["counts_per_summary_source"].items()):
        print(f"  - {ssrc}: {count}")

    sl = stats.get("summary_lengths", {})
    if sl:
        b = sl["before"]
        a = sl["after"]
        print(
            f"\nSummary length (chars): "
            f"before(min={b['min']}, median={b['median']}, max={b['max']}) -> "
            f"after(min={a['min']}, median={a['median']}, max={a['max']})"
        )
        for ssrc, info in sl.get("by_summary_source", {}).items():
            sb, sa = info["before"], info["after"]
            print(
                f"  - {ssrc} (n={info['count']}): "
                f"before({sb['min']}/{sb['median']}/{sb['max']}) -> "
                f"after({sa['min']}/{sa['median']}/{sa['max']})"
            )

    dr = stats["date_range"]
    print(f"\nPublished date range (UTC): {dr['min']} .. {dr['max']}")


def check_snapshot_conflict(
    snapshot_id: str,
    full_path: Path,
    public_path: Path,
    db: Session,
    force: bool = False,
) -> None:
    existing_rows = db.query(StudyPool).filter(StudyPool.snapshot_id == snapshot_id).count()
    full_exists = full_path.exists()
    public_exists = public_path.exists()
    if (existing_rows > 0 or full_exists or public_exists) and not force:
        reasons = []
        if existing_rows > 0:
            reasons.append(f"{existing_rows} rows in study_pool")
        if full_exists:
            reasons.append(f"file {full_path}")
        if public_exists:
            reasons.append(f"file {public_path}")
        raise FileExistsError(
            f"Snapshot '{snapshot_id}' already exists ({', '.join(reasons)}). "
            "Pass --force to overwrite."
        )


async def collect_candidates_study_mode(
    industries: List[str],
    per_industry_limit: int = 120,
    per_feed_limit: int = 20,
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
    per_feed_limit: int = 20,
    max_per_source: Optional[int] = 4,
    force: bool = False,
    study_dir: Optional[Path] = None,
    db: Optional[Session] = None,
    collector_fn=None,
    enricher: Optional[SummaryEnricher] = None,
    skip_enrichment: bool = False,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    target_industries = industries or list(settings.DEFAULT_INDUSTRIES)
    base_study_dir = study_dir or (REPO_ROOT / "study")
    full_path = base_study_dir / "data" / f"{snapshot_id}.json"
    public_path = base_study_dir / f"{snapshot_id}_public.json"
    cache_dir = base_study_dir / "cache"

    owns_session = db is None
    if db is None:
        Base.metadata.create_all(bind=engine)
        db = SessionLocal()

    try:
        check_snapshot_conflict(snapshot_id, full_path, public_path, db, force=force)

        if collector_fn is not None:
            raw_candidates = collector_fn(target_industries)
        else:
            raw_candidates = asyncio.run(
                collect_candidates_study_mode(target_industries, per_feed_limit=per_feed_limit)
            )

        pre_kept, dropped = prefilter_and_dedup(raw_candidates, max_age_days=max_age_days, now=now)

        if not skip_enrichment:
            active_enricher = enricher or SummaryEnricher(
                cache_dir=cache_dir,
                min_summary_chars=min_summary_chars,
            )
            enriched_candidates = asyncio.run(active_enricher.enrich_articles(pre_kept))
        else:
            enriched_candidates = pre_kept

        eligible, dropped = filter_post_enrichment(
            enriched_candidates,
            dropped=dropped,
            min_summary_chars=min_summary_chars,
        )

        selected, warnings = select_balanced(
            eligible,
            size=size,
            max_per_source=max_per_source,
            target_industries=target_industries,
        )

        for art in selected:
            orig_summary = (art.get("summary") or "").strip()
            art["summary_original_chars"] = len(orig_summary)
            normalized = normalize_summary(orig_summary, max_chars=500)
            art["summary"] = normalized
            art["content_hash"] = compute_content_hash(
                art.get("clean_title") or art.get("title", ""),
                art.get("url", ""),
                normalized,
            )

        if force:
            db.query(StudyPool).filter(StudyPool.snapshot_id == snapshot_id).delete()
            db.commit()

        run_id = f"run_pool_{snapshot_id}_{uuid.uuid4().hex[:6]}"
        run_rec = ResearchRun(
            id=run_id,
            industry=", ".join(target_industries)[:100],
            status="completed",
            completed_at=datetime.now(timezone.utc).replace(tzinfo=None),
            total_articles=len(selected),
            trigger_type="pool_build",
            sentiment_summary={},
            execution_log=[],
        )
        db.add(run_rec)
        db.flush()

        full_records: List[Dict[str, Any]] = []
        public_records: List[Dict[str, Any]] = []
        for art in selected:
            full_rec = format_full_record(art)
            pub_rec = format_public_record(full_rec)
            full_records.append(full_rec)
            public_records.append(pub_rec)

            db_article = Article(
                id=art["id"],
                run_id=run_id,
                title=full_rec["title"],
                url=full_rec["url"],
                source=full_rec["source"] or "Online Source",
                published_date=full_rec["published_date"],
                summary=full_rec["summary"],
                raw_content=art.get("raw_content", ""),
                industry=full_rec["industry"],
                credibility_score=full_rec["credibility_score"],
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

        full_path.parent.mkdir(parents=True, exist_ok=True)
        with full_path.open("w", encoding="utf-8") as fh:
            json.dump(full_records, fh, indent=2, ensure_ascii=False)

        public_path.parent.mkdir(parents=True, exist_ok=True)
        with public_path.open("w", encoding="utf-8") as fh:
            json.dump(public_records, fh, indent=2, ensure_ascii=False)

        stats = compute_stats_report(
            selected=selected,
            total_raw=len(raw_candidates),
            eligible_count=len(eligible),
            dropped=dropped,
            snapshot_id=snapshot_id,
            target_size=size,
            warnings=warnings,
        )
        stats["full_output_path"] = str(full_path)
        stats["public_output_path"] = str(public_path)
        stats["output_path"] = str(full_path)
        return stats
    finally:
        if owns_session:
            db.close()


async def diagnose_feeds(
    industries: Optional[List[str]] = None,
    per_feed_limit: int = 20,
    min_summary_chars: int = 200,
) -> None:
    """Fetch feeds in STUDY_MODE and print per-industry/per-feed summary length diagnostics."""
    import httpx

    target_industries = industries or list(settings.DEFAULT_INDUSTRIES)
    collector = CollectorAgent()

    print("\n=== RSS Feed Diagnosis (STUDY_MODE, pre-enrichment) ===")
    async with httpx.AsyncClient(follow_redirects=True) as client:
        for industry in target_industries:
            feed_urls = list(
                INDUSTRY_RSS_FEEDS.get(
                    industry,
                    [f"https://news.google.com/rss/search?q={industry}&hl=en-US&gl=US&ceid=US:en"],
                )
            )
            print(f"\n[Industry] {industry}")
            for feed_url in feed_urls:
                items = await collector._fetch_rss(
                    feed_url,
                    client,
                    study_mode=True,
                    max_per_feed=per_feed_limit,
                )
                short_items = [
                    it for it in items if len((it.get("summary") or "").strip()) < min_summary_chars
                ]
                usable = len(items) - len(short_items)
                print(
                    f"  Feed: {feed_url}\n"
                    f"    raw={len(items)} | dropped_short_summary={len(short_items)} | usable(>={min_summary_chars}ch)={usable}"
                )
                for idx, sample in enumerate(short_items[:3], start=1):
                    snippet = (sample.get("summary") or "").replace("\r", " ").replace("\n", " ").strip()[:80]
                    print(f"      sample[{idx}] ({len((sample.get('summary') or '').strip())}ch): {snippet!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a reproducible live RSS article pool snapshot for the study."
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Inspect per-industry and per-feed raw counts and short-summary drops without writing outputs.",
    )
    parser.add_argument(
        "--snapshot-id",
        default="pool_dev",
        help="Snapshot identifier (default: pool_dev). Writes study/data/<id>.json and study/<id>_public.json.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=90,
        help="Maximum pool size (default: 90; max 25%% per industry of final count).",
    )
    parser.add_argument(
        "--max-age-days",
        type=int,
        default=7,
        help="Maximum article age in days (default: 7).",
    )
    parser.add_argument(
        "--per-feed-limit",
        type=int,
        default=20,
        help="Maximum RSS entries fetched per feed (default: 20).",
    )
    parser.add_argument(
        "--max-per-source",
        type=int,
        default=4,
        help="Maximum articles any single source may contribute per industry (default: 4).",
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
        help="Overwrite an existing snapshot_id in study_pool and output files.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="Print N random normalized summaries (title + summary) after building.",
    )
    parser.add_argument(
        "--sample-titles",
        type=int,
        default=0,
        help="Print N random titles (ensuring at least 3 containing hyphens when available).",
    )
    args = parser.parse_args()

    if args.diagnose:
        asyncio.run(diagnose_feeds(industries=args.industries, per_feed_limit=args.per_feed_limit))
        return

    try:
        stats = build_pool(
            snapshot_id=args.snapshot_id,
            industries=args.industries,
            size=args.size,
            max_age_days=args.max_age_days,
            per_feed_limit=args.per_feed_limit,
            max_per_source=args.max_per_source,
            force=args.force,
        )
    except FileExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print_stats_report(stats)
    print(f"Saved full snapshot JSON (git-ignored): {stats['full_output_path']}")
    print(f"Saved public snapshot JSON (tracked):   {stats['public_output_path']}")

    if args.sample_titles > 0:
        records = json.loads(Path(stats["full_output_path"]).read_text(encoding="utf-8"))
        hyphenated = [r for r in records if "-" in r["title"]]
        non_hyphen = [r for r in records if "-" not in r["title"]]
        pick_hyphen = random.sample(hyphenated, min(max(3, 0), len(hyphenated), args.sample_titles))
        remaining_need = max(0, min(args.sample_titles, len(records)) - len(pick_hyphen))
        remaining_pool = [r for r in (non_hyphen + hyphenated) if r not in pick_hyphen]
        picked_titles = pick_hyphen + random.sample(remaining_pool, min(remaining_need, len(remaining_pool)))
        random.shuffle(picked_titles)
        print(f"\n=== {len(picked_titles)} Random Titles (hyphenated={sum(1 for r in picked_titles if '-' in r['title'])}) ===")
        for idx, rec in enumerate(picked_titles, start=1):
            print(f"  [{idx}] ({rec['industry']} | {rec['source']}) {rec['title']}")

    if args.samples > 0:
        records = json.loads(Path(stats["full_output_path"]).read_text(encoding="utf-8"))
        sample_count = min(args.samples, len(records))
        print(f"\n=== {sample_count} Random Normalized Summaries ===")
        for idx, rec in enumerate(random.sample(records, sample_count), start=1):
            print(f"\n[{idx}] ({rec['industry']} | {rec['summary_source']} | {len(rec['summary'])}ch, orig {rec['summary_original_chars']}ch)")
            print(f"Title:   {rec['title']}")
            print(f"Summary: {rec['summary']}")


if __name__ == "__main__":
    main()
