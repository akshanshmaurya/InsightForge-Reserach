"""Dev CLI to simulate participant sign-up and inspect review-set generation."""

import argparse
import asyncio
from datetime import datetime
from pathlib import Path
import secrets
import sys
import time
import uuid

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import Base, SessionLocal, engine
from app.models.db_models import RankerRun, ReviewItem, StudyParticipant
from app.study.ranker_service import RankerService
from app.study.review_set import compute_overlap_counts, get_review_payload
from app.study.text import sanitize_interests, sanitize_need_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate a live participant preparation run.")
    parser.add_argument("--interests", default="", help='Comma-separated interests, e.g. "Cybersecurity,Fintech & Banking".')
    parser.add_argument("--need", default="", help="Free-text statement of today's need.")
    parser.add_argument("--snapshot-id", default="pool_dev", help="Snapshot ID in study_pool.")
    parser.add_argument(
        "--min-interval",
        type=float,
        default=None,
        help="Optional spacing (seconds) between live LLM request starts for free-tier RPM limits.",
    )
    args = parser.parse_args()

    # Ensure Phase 2D study tables exist while keeping existing snapshot data intact.
    Base.metadata.create_all(bind=engine)

    raw_interests = [part.strip() for part in args.interests.split(",") if part.strip()]
    clean_interests = sanitize_interests(raw_interests)
    clean_need = sanitize_need_text(args.need)

    pid = f"part_{uuid.uuid4().hex[:12]}"
    code = f"SIM_{secrets.token_hex(4).upper()}"

    db = SessionLocal()
    try:
        db.add(
            StudyParticipant(
                id=pid,
                code=code,
                snapshot_id=args.snapshot_id,
                interests=clean_interests,
                need_text=clean_need,
                consent_at=datetime.utcnow(),
                status="created",
            )
        )
        db.commit()
    finally:
        db.close()

    service = RankerService(
        snapshot_id=args.snapshot_id,
        min_interval_seconds=args.min_interval,
    )
    service.startup(snapshot_id=args.snapshot_id, preload_embedding=True)

    t0 = time.perf_counter()
    participant = asyncio.run(service.prepare_participant(pid))
    wall_s = round(time.perf_counter() - t0, 2)

    print(f"\nParticipant: {participant.id} (code={participant.code})")
    print(f"Snapshot:    {participant.snapshot_id}")
    print(f"Status:      {participant.status} (wall_time={wall_s:.2f}s)")
    if participant.status_detail:
        print(f"Detail:      {participant.status_detail}")

    verify_db = SessionLocal()
    try:
        runs = (
            verify_db.query(RankerRun)
            .filter(RankerRun.participant_id == pid)
            .order_by(RankerRun.ranker.asc())
            .all()
        )
        print("\nRanker Runs:")
        for run in runs:
            print(
                f"  - {run.ranker:<10} latency_ms={run.latency_ms:.2f} | "
                f"tokens={run.tokens_in}/{run.tokens_out} | cost_usd={run.cost_usd} | "
                f"parse_failures={run.parse_failures} | distinct_scores={run.distinct_scores} | "
                f"model={run.model_returned or run.model_name or 'rules'}"
            )

        if participant.status != "ready":
            sys.exit(1)

        items = (
            verify_db.query(ReviewItem)
            .filter(ReviewItem.participant_id == pid)
            .order_by(ReviewItem.displayed_position.asc())
            .all()
        )
        overlaps = compute_overlap_counts(items)
        payload = get_review_payload(pid, db=verify_db)

        print(f"\nReview Set Size: {len(items)}")
        print(
            f"Overlap Counts (1 / 2 / 3 rankers): "
            f"{overlaps.get(1, 0)} / {overlaps.get(2, 0)} / {overlaps.get(3, 0)}"
        )

        print("\n=== Participant-Facing Review Payload (Blind) ===")
        for row in payload:
            print(f"  {row['displayed_position']:>2}. [{row['source']}] {row['title']}")

        title_by_id = {row["article_id"]: row["title"] for row in payload}
        controls = [it for it in items if it.is_random_control]
        print("\n=== INTERNAL ===")
        print("Random Control Titles (5):")
        for ctrl in controls:
            print(f"  - pos={ctrl.displayed_position:>2} | {ctrl.article_id} | {title_by_id.get(ctrl.article_id, '')}")

        print("\nInternal Review Mapping:")
        for it in items:
            src_str = ",".join(it.source_rankers or []) if it.source_rankers else "-"
            ctrl_str = "YES" if it.is_random_control else "no"
            print(
                f"  pos={it.displayed_position:>2} | ctrl={ctrl_str:<3} | "
                f"rankers={src_str:<25} | {title_by_id.get(it.article_id, '')}"
            )
    finally:
        verify_db.close()


if __name__ == "__main__":
    main()
