"""Reset and recreate the InsightForge AI SQLite database schema.

SQLAlchemy's ``create_all`` does not alter existing tables when columns are
added or modified. Run this script whenever ``db_models.py`` changes or before
starting a clean study data collection pass.

Usage (from repo root or ``backend/``):
    backend\\.venv\\Scripts\\python.exe backend/scripts/reset_db.py
    backend\\.venv\\Scripts\\python.exe backend/scripts/reset_db.py --seed
"""

import argparse
import sys
from pathlib import Path
from typing import Optional
from sqlalchemy.engine import Engine

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from app.database import Base, engine
from app.models import db_models  # noqa: F401 - register ORM models on Base.metadata


def _sqlite_file_from_url(database_url: str) -> Optional[Path]:
    if not database_url.startswith("sqlite:///") or ":memory:" in database_url:
        return None
    raw_path = database_url.replace("sqlite:///", "", 1)
    return Path(raw_path)


def reset_database(
    seed: bool = False,
    target_engine: Optional[Engine] = None,
    database_url: Optional[str] = None,
) -> Optional[Path]:
    """Drop/remove the existing database and recreate all tables from ORM metadata."""
    active_engine = target_engine or engine
    active_url = database_url or settings.DATABASE_URL

    active_engine.dispose()

    db_path = _sqlite_file_from_url(active_url)
    if db_path is not None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if db_path.exists():
            try:
                db_path.unlink()
            except PermissionError:
                # Windows locks open SQLite files while a server is running; drop tables in-place instead.
                Base.metadata.drop_all(bind=active_engine)
    else:
        Base.metadata.drop_all(bind=active_engine)

    Base.metadata.create_all(bind=active_engine)

    if seed:
        from app.main import seed_initial_demo_data

        seed_initial_demo_data()

    return db_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recreate the InsightForge AI database schema cleanly."
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Run seed_initial_demo_data() after recreating tables (respects STUDY_MODE).",
    )
    args = parser.parse_args()

    db_path = reset_database(seed=args.seed)
    target = str(db_path) if db_path is not None else settings.DATABASE_URL
    print(f"[InsightForge AI] Database reset complete: {target}")


if __name__ == "__main__":
    main()
