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

`build_pool.py` harvests live RSS articles in `STUDY_MODE` (`--per-feed-limit`, default `20`), enriches short RSS summaries via `SummaryEnricher` (`content:encoded` -> page `og:description`/meta -> `<article>`/`<p>` text, cached in git-ignored `study/cache/`), filters to verified, non-promotional articles with `summary >= 200` chars published within `--max-age-days` (default `7`, missing `published_date` excluded), deduplicates by normalized title and URL, selects round-robin across industries enforcing `<= 25%` of the final count per industry, writes:

- `study/data/<snapshot_id>.json` (full snapshot with summaries, git-ignored)
- `study/<snapshot_id>_public.json` (metadata + `content_hash` + `summary_source` only, tracked)

and records rows in `study_pool`.

```powershell
backend\.venv\Scripts\python.exe backend\scripts\build_pool.py --snapshot-id pool_dev
```

Use `--diagnose` to inspect raw counts and short-summary drops per feed before running enrichment.

### `pool_dev` vs `pool_v1` Workflow

- **`pool_dev`**: Throwaway snapshot used during development and smoke testing (may be overwritten locally with `--force`).
- **`pool_v1`**: Created **once** right before the pilot study begins (`--snapshot-id pool_v1`), with `study/pool_v1_public.json` committed to the repository and **frozen** so every participant and ranker in the study is evaluated against the exact same article pool.

## Regenerating the Offline Demo (`export_demo_data.py`)

`export_demo_data.py` builds the self-contained local file `demo/insightforge_demo.html` from [template.html](../app/static/demo/template.html). The output is Git-ignored. The first export uses local `rules` and `embedding` computations plus **cache-only** LLM scores read from `study/cache/llm/` (trying `need_judge_v2` first, then `need_judge_v1`). See [first-export prerequisites](../../README.md#build-the-first-export) for the SQLite pool, model weights, and cache configuration.

```powershell
backend\.venv\Scripts\python.exe backend\scripts\export_demo_data.py --snapshot-id pool_dev
```

Double-click `demo/insightforge_demo.html` in any browser to inspect it offline (no backend server required).

## Preparing the EB-NeRD Offline Benchmark (`prepare_ebnerd.py`)

`prepare_ebnerd.py` downloads `ebnerd_demo.zip` into git-ignored `study/data/ebnerd/`, inspects parquet schemas, and builds a stratified single-click evaluation set (`study/data/ebnerd/eval_set.json`, git-ignored) plus an aggregate manifest (`study/ebnerd_eval_manifest.json`, committed):

```powershell
# Inspect parquet schemas, row counts, null rates, and quantiles
backend\.venv\Scripts\python.exe backend\scripts\prepare_ebnerd.py --inspect

# Build stratified evaluation set (250 impressions: 100 deep_read, 100 quick_bounce, 50 moderate)
backend\.venv\Scripts\python.exe backend\scripts\prepare_ebnerd.py --split validation --size 250 --seed 42

# Run the 4-ranker offline EB-NeRD evaluation (requires local Ollama running qwen3:4b)
backend\.venv\Scripts\python.exe backend\scripts\run_ebnerd_eval.py

# Analyze EB-NeRD evaluation results and generate Markdown/JSON summaries + 3 figures
backend\.venv\Scripts\python.exe -u backend\scripts\analyze_ebnerd.py
```
