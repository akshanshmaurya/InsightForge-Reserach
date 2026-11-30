"""Sanity-check CLI for inspecting ranker output on a stored study pool snapshot."""

import argparse
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import SessionLocal
from app.rankers import get_ranker, load_pool_articles
from app.study.text import build_participant_profile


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
    parser.add_argument(
        "--show-reasons",
        action="store_true",
        help="Print model explanation reasons when provided by the ranker.",
    )
    args = parser.parse_args()

    interests = [part.strip() for part in args.interests.split(",") if part.strip()]
    profile = build_participant_profile(interests=interests, need_text=args.need)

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
        parts = [f"{k}={v}" for k, v in stats.items()]
        print("Stats:     " + " | ".join(parts))
    flagged_ids = set(getattr(ranker, "flagged_article_ids", ()) or ())
    if flagged_ids:
        print(f"Flagged:   {sorted(flagged_ids)}")
    print()
    print(f"{'Rank':>4}  {'Score':>7}  {'Industry':<28}  {'Source':<28}  Title")
    print("-" * 120)
    reasons = getattr(ranker, "last_reasons", {}) or {}
    show_reasons = args.show_reasons or bool(reasons)
    for item in ranked[: max(0, args.top)]:
        art = by_id[item.article_id]
        score_str = f"{item.score:>7.4f}" if item.score is not None else "   None"
        flag_suffix = " [FLAGGED]" if (item.score is None or item.article_id in flagged_ids) else ""
        print(
            f"{item.rank:>4}  {score_str}  {_truncate(art.industry, 28):<28}  "
            f"{_truncate(art.source, 28):<28}  {_truncate(art.title, 80)}{flag_suffix}"
        )
        if show_reasons and item.article_id in reasons and reasons[item.article_id]:
            print(f"      Reason: {reasons[item.article_id]}")


if __name__ == "__main__":
    main()
