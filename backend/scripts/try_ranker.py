"""Sanity-check CLI for inspecting ranker output on a stored study pool snapshot."""

import argparse
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import SessionLocal
from app.rankers import UserProfile, get_ranker, load_pool_articles


def _truncate(text: str, max_len: int = 80) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3] + "..."


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a ranker against a study_pool snapshot.")
    parser.add_argument("--snapshot-id", default="pool_dev", help="Snapshot ID in study_pool.")
    parser.add_argument("--ranker", default="rules", help="Registered ranker name (default: rules).")
    parser.add_argument("--interests", default="", help='Comma-separated interests, e.g. "Cybersecurity,Fintech & Banking".')
    parser.add_argument("--need", default="", help="Free-text statement of today's need.")
    parser.add_argument("--top", type=int, default=10, help="Number of top results to display.")
    args = parser.parse_args()

    interests = [part.strip() for part in args.interests.split(",") if part.strip()]
    profile = UserProfile(interests=interests, need_text=args.need)

    db = SessionLocal()
    try:
        articles = load_pool_articles(db, args.snapshot_id)
    finally:
        db.close()

    ranker = get_ranker(args.ranker)
    ranked = ranker.rank(profile, articles)
    by_id = {art.id: art for art in articles}

    print(
        f"\n=== Ranker: {ranker.name} | Snapshot: {args.snapshot_id} ({len(articles)} articles) ===\n"
        f"Interests: {interests}\n"
        f"Need:      {args.need}"
    )
    if hasattr(ranker, "metadata"):
        print(f"Metadata:  {ranker.metadata}")
    if hasattr(ranker, "last_stats"):
        stats = ranker.last_stats
        print(
            f"Stats:     latency_ms={stats.get('latency_ms')} | "
            f"encode_ms={stats.get('encode_ms')} | "
            f"model_load_ms={stats.get('model_load_ms')} | "
            f"cache_hits={stats.get('cache_hits')} | "
            f"cache_misses={stats.get('cache_misses')}"
        )
    print()
    print(f"{'Rank':>4}  {'Score':>7}  {'Industry':<28}  {'Source':<28}  Title")
    print("-" * 120)
    for item in ranked[: max(0, args.top)]:
        art = by_id[item.article_id]
        print(
            f"{item.rank:>4}  {item.score:>7.4f}  {_truncate(art.industry, 28):<28}  "
            f"{_truncate(art.source, 28):<28}  {_truncate(art.title, 80)}"
        )


if __name__ == "__main__":
    main()
