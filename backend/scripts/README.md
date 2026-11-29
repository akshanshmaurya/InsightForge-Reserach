# Database Reset Utility (`reset_db.py`)

Because SQLAlchemy's `Base.metadata.create_all()` only creates missing tables and does **not** add new columns to existing tables (such as `Article` provenance columns `feed_url`, `fetched_at`, `http_status`, `source_type`, `key_stats`, and `sentiment_signals`), run `reset_db.py` to recreate the SQLite database file from scratch.

> **Warning:** Resetting removes all existing rows in the target SQLite database configured by `DATABASE_URL` (default: `backend/data/insightforge.db`). Stop any running backend server first.

## Usage

From `backend/`:

```powershell
.\.venv\Scripts\python.exe scripts\reset_db.py
```

Or from the repository root:

```powershell
backend\.venv\Scripts\python.exe backend\scripts\reset_db.py
```

### Options

- `--seed`: Calls `seed_initial_demo_data()` after recreating the schema. When `STUDY_MODE=true`, demo research runs/articles are skipped so the study pool stays free of synthetic demo items.
- `--help`: Show CLI options.

## Authentication & Seeding Environment Variables

See `backend/.env.example` for supported environment variables:

- `JWT_SECRET_KEY`: Secret key used by `auth_service.py` to sign and verify JWT access tokens. If unset, a random secret (`secrets.token_urlsafe(32)`) is generated once at startup with a warning, so issued tokens will not survive server restarts.
- `DEMO_USER_PASSWORD`: Password assigned to seeded demo accounts in `seed_initial_demo_data()` (`main.py`). If unset, a random password is generated per seed run and is never printed or logged.

## Reproducible Article Pool (`build_pool.py`)

`build_pool.py` harvests live RSS articles in `STUDY_MODE`, filters to verified, non-promotional articles with `summary >= 200` chars published within `--max-age-days` (default `7`, missing `published_date` excluded), deduplicates by normalized title and URL, stratifies up to `--size` (default `90`, max `25%` per industry), writes `study/<snapshot_id>.json`, and records rows in `study_pool`.

```powershell
backend\.venv\Scripts\python.exe backend\scripts\build_pool.py --snapshot-id pool_dev
```

### `pool_dev` vs `pool_v1` Workflow

- **`pool_dev`**: Throwaway snapshot used during development and smoke testing (may be overwritten locally with `--force`).
- **`pool_v1`**: Created **once** right before the pilot study begins (`--snapshot-id pool_v1`), committed to the repository (`study/pool_v1.json`), and **frozen** so every participant and ranker in the study is evaluated against the exact same article pool.
