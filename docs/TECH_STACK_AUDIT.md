# Technical Stack Audit — InsightForge AI

> The architecture findings below describe the earlier checkout. The current jury site lives in `backend/app/static/demo/`. The obsolete Vite entry and lint config listed below were removed after the jury site was redesigned.

## Summary

**InsightForge AI** is a multi-agent market research and automated newsletter generation application composed of a **Python / FastAPI** backend (`backend/`) and a **React / TypeScript** frontend (`frontend/`). The backend executes a 4-stage sequential agent pipeline (RSS news collection, credibility/fact verification, lexicon-based sentiment analysis, and report/HTML newsletter generation) backed by **SQLite** via **SQLAlchemy**, **APScheduler** for recurring jobs, **Server-Sent Events (SSE)** for live progress streaming, and custom **PBKDF2 + PyJWT** authentication.

Key audit findings and gaps:
- **Frontend source and manifest missing:** `frontend/package.json` and `frontend/src/` are **not found** in the repository (only `frontend/index.html`, `frontend/.oxlintrc.json`, `frontend/.gitignore`, and ignored `dist/`/`node_modules/` exist).
- **Undeclared backend dependencies:** `backend/app/services/auth_service.py` imports `jwt` (`PyJWT`), and `backend/app/services/llm_service.py` conditionally imports `openai` and `groq`, none of which are declared in `backend/requirements.txt`.
- **No deployment or test suites found:** No Dockerfiles, CI/CD pipelines, hosting configs, `.env` files, or automated tests exist in the repository.

---

## Component Overview

| Layer / Component | Technology / Status | Primary Location |
|---|---|---|
| Backend Language & Runtime | Python (version unpinned) | `backend/` |
| Backend Web Framework | FastAPI + Uvicorn | `backend/app/main.py`, `backend/run_backend.py` |
| Data Validation | Pydantic v2 (`>=2.0.0`) | `backend/app/config.py`, `backend/app/models/schemas.py` |
| ORM & Database | SQLAlchemy (`>=2.0.0`) + SQLite | `backend/app/database.py`, `backend/app/models/db_models.py`, `backend/backend/data/insightforge.db` |
| Multi-Agent Orchestrator | Custom async 4-agent pipeline + SSE | `backend/app/orchestrator/pipeline.py`, `backend/app/agents/` |
| News / RSS Ingestion | `httpx`, `feedparser`, `beautifulsoup4` | `backend/app/agents/collector_agent.py` |
| LLM Integration | OpenAI, Groq, Google Gemini REST, heuristic fallback | `backend/app/services/llm_service.py` |
| Authentication | Custom PBKDF2-HMAC-SHA256 + `PyJWT` (`HS256`) | `backend/app/services/auth_service.py`, `backend/app/api/auth_routes.py` |
| Scheduling | `APScheduler` (`BackgroundScheduler`) | `backend/app/services/scheduler_service.py` |
| Email Dispatch | Python `smtplib` (STARTTLS) + sandbox mode | `backend/app/services/email_service.py` |
| Frontend | React + TypeScript (inferred from config; `package.json` and `src/` **not found**) | `frontend/index.html`, `frontend/.oxlintrc.json` |
| Deployment / CI / Hosting | **Not found** | — |
| Automated Tests | **Not found** | — |

---

## 1. Languages, Frameworks, Libraries & Exact Versions

### Backend (`backend/requirements.txt`)
Python version is **not found** in any project manifest (no `pyproject.toml`, `.python-version`, or `runtime.txt`). Declared dependencies in `backend/requirements.txt` (lines 1–8):

| Package | Version Constraint | Source |
|---|---|---|
| `fastapi` | `>=0.100.0` | `backend/requirements.txt` (line 1) |
| `uvicorn` | `>=0.22.0` | `backend/requirements.txt` (line 2) |
| `pydantic` | `>=2.0.0` | `backend/requirements.txt` (line 3) |
| `sqlalchemy` | `>=2.0.0` | `backend/requirements.txt` (line 4) |
| `httpx` | `>=0.24.0` | `backend/requirements.txt` (line 5) |
| `beautifulsoup4` | `>=4.12.0` | `backend/requirements.txt` (line 6) |
| `feedparser` | `>=6.0.10` | `backend/requirements.txt` (line 7) |
| `apscheduler` | `>=3.10.0` | `backend/requirements.txt` (line 8) |

**Undeclared third-party imports observed in backend source:**
- `PyJWT` (`import jwt`, `jwt.PyJWTError`) — `backend/app/services/auth_service.py` (lines 4, 54).
- `openai` (`AsyncOpenAI`, lazy-imported only if `OPENAI_API_KEY` is set) — `backend/app/services/llm_service.py` (lines 14–16).
- `groq` (`AsyncGroq`, lazy-imported only if `GROQ_API_KEY` is set) — `backend/app/services/llm_service.py` (lines 31–33).

### Frontend
- `frontend/package.json`, lockfiles, and `tsconfig.json`: **not found** (scanning ignores `node_modules` and `dist`).
- `frontend/.oxlintrc.json` (lines 1–8) configures `oxlint` with plugins `["react", "typescript", "oxc"]` (line 3) and React hooks/fast-refresh lint rules (lines 4–7).
- `frontend/index.html` (lines 1–16) loads Google Fonts (`Plus Jakarta Sans`, `JetBrains Mono`, lines 8–10) and references `/src/main.tsx` as an ES module (line 14).

---

## 2. Folder Structure

*(Excludes `node_modules`, `.venv`, `dist`, and `__pycache__`.)*

```text
semester_project/
├── backend/
│   ├── requirements.txt          # Python dependency constraints
│   ├── run_backend.py            # Uvicorn development entry point
│   ├── app/
│   │   ├── main.py               # FastAPI app, lifespan seeding, CORS, router mounting
│   │   ├── config.py             # Pydantic Settings (DB, industries, LLM keys, SMTP)
│   │   ├── database.py           # SQLAlchemy engine, SessionLocal, declarative Base, get_db
│   │   ├── agents/               # Multi-agent pipeline stages
│   │   ├── api/                  # FastAPI APIRouter HTTP & SSE endpoints
│   │   ├── models/               # SQLAlchemy ORM tables & Pydantic I/O schemas
│   │   ├── orchestrator/         # Pipeline state machine & SSE event broadcaster
│   │   └── services/             # Auth (PBKDF2/JWT), Email (SMTP), LLM client, APScheduler
│   └── backend/
│       └── data/
│           └── insightforge.db   # SQLite database file (created relative to backend/)
└── frontend/
    ├── .gitignore                # Node/Vite/IDE ignore rules
    ├── .oxlintrc.json            # Oxlint config for React + TypeScript
    └── index.html                # HTML shell referencing /src/main.tsx
```

**Top-level folder responsibilities:**
- `backend/`: Houses the entire FastAPI REST/SSE API, multi-agent market research pipeline, SQLAlchemy data models, background scheduler, and SQLite database storage (`backend/backend/data/`).
- `frontend/`: Intended frontend workspace; currently contains only root configuration/HTML (`index.html`, `.oxlintrc.json`, `.gitignore`), while source files (`src/`) and `package.json` are **not found**.

---

## 3. Backend Architecture & API Routes

- **Framework:** FastAPI (`backend/app/main.py`, lines 1, 269–274) with permissive CORS (`allow_origins=["*"]`, `allow_credentials=True`, `allow_methods=["*"]`, `allow_headers=["*"]` at lines 277–283) and a `lifespan` hook (lines 259–267) that calls `Base.metadata.create_all(bind=engine)`, `seed_initial_demo_data()`, and `scheduler_service.start()` / `shutdown()`.
- **Entry Point:** `backend/run_backend.py` (lines 1–4) launches `uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)`.
- **API Prefix:** All routers below (except `/`) are mounted under `settings.API_PREFIX` (`"/api"`, `backend/app/config.py` line 8) in `backend/app/main.py` (lines 285–290).

### Endpoints

| Method | Path | Purpose | Source |
|---|---|---|---|
| `GET` | `/` | Health check returning status, app name, version, team, and institution | `backend/app/main.py` (L292–300) |
| `POST` | `/api/auth/register` | Register user account, hash password, issue JWT `TokenResponse` | `backend/app/api/auth_routes.py` (L41–81) |
| `POST` | `/api/auth/login` | Verify user credentials and issue JWT `TokenResponse` | `backend/app/api/auth_routes.py` (L83–104) |
| `GET` | `/api/auth/me` | Return authenticated user profile (`Bearer` JWT via `get_current_user`) | `backend/app/api/auth_routes.py` (L106–108, L14–39) |
| `PUT` | `/api/auth/interests` | Update authenticated user's `interests` list | `backend/app/api/auth_routes.py` (L110–115) |
| `GET` | `/api/pipeline/industries` | Return `DEFAULT_INDUSTRIES` list | `backend/app/api/pipeline_routes.py` (L17–19) |
| `POST` | `/api/pipeline/trigger` | Create a `ResearchRun` (`pending`) and run `pipeline_orchestrator.execute_run` in `BackgroundTasks` | `backend/app/api/pipeline_routes.py` (L21–59) |
| `GET` | `/api/pipeline/runs` | List up to 20 most recent `ResearchRun` records with nested articles/reports/newsletters | `backend/app/api/pipeline_routes.py` (L61–64) |
| `GET` | `/api/pipeline/runs/{run_id}` | Get a single `ResearchRun` by ID (`404` if missing) | `backend/app/api/pipeline_routes.py` (L66–71) |
| `GET` | `/api/pipeline/runs/{run_id}/stream` | Stream live agent stage changes and logs via SSE (`text/event-stream`) | `backend/app/api/pipeline_routes.py` (L73–97) |
| `GET` | `/api/reports` | List up to 30 `MarketReport` records (optional `industry`, `report_type` filters) | `backend/app/api/reports_routes.py` (L13–20) |
| `GET` | `/api/reports/newsletters` | List up to 20 `Newsletter` records (optional `industry` filter) | `backend/app/api/reports_routes.py` (L22–27) |
| `GET` | `/api/reports/newsletters/{newsletter_id}` | Get a single `Newsletter` record by ID | `backend/app/api/reports_routes.py` (L29–34) |
| `GET` | `/api/reports/newsletters/{newsletter_id}/preview` | Return rendered newsletter HTML (`HTMLResponse`) | `backend/app/api/reports_routes.py` (L36–41) |
| `POST` | `/api/reports/newsletters/send-test` | Dispatch (or sandbox-simulate) newsletter email and increment `sent_count` | `backend/app/api/reports_routes.py` (L43–60) |
| `GET` | `/api/articles` | Query `Article` records (filters: `industry`, `sentiment`, `verified_only`, `search`, `limit` <= 100) | `backend/app/api/articles_routes.py` (L11–30) |
| `GET` | `/api/scheduler/configs` | List all `ScheduleConfig` entries | `backend/app/api/scheduler_routes.py` (L13–15) |
| `POST` | `/api/scheduler/configs` | Create `ScheduleConfig` and register daily/weekly cron job in APScheduler | `backend/app/api/scheduler_routes.py` (L17–32) |
| `DELETE` | `/api/scheduler/configs/{config_id}` | Unschedule APScheduler job and delete `ScheduleConfig` | `backend/app/api/scheduler_routes.py` (L34–43) |
| `GET` | `/api/scheduler/subscribers` | List all `Subscriber` entries | `backend/app/api/scheduler_routes.py` (L45–47) |
| `POST` | `/api/scheduler/subscribers` | Create or update a `Subscriber` by email | `backend/app/api/scheduler_routes.py` (L49–71) |
| `DELETE` | `/api/scheduler/subscribers/{subscriber_id}` | Delete a `Subscriber` by ID | `backend/app/api/scheduler_routes.py` (L73–80) |
| `GET` | `/api/analytics/overview` | Aggregate KPIs, sentiment counts, per-industry breakdown, and 5 recent runs | `backend/app/api/analytics_routes.py` (L11–66) |

### Multi-Agent Pipeline (`backend/app/orchestrator/pipeline.py`, `backend/app/agents/`)
`MultiAgentPipeline.execute_run` (`pipeline.py`, lines 38–180) runs four `BaseAgent` subclasses (`base_agent.py`, lines 5–26) sequentially:
1. `CollectorAgent` (`collector_agent.py`, lines 87–220): Fetches RSS feeds via `httpx` + `feedparser` + `BeautifulSoup`, falls back to built-in/generated intelligence when fewer than 4 items are returned, and deduplicates by normalized title/URL.
2. `VerifierAgent` (`verifier_agent.py`, lines 21–129): Filters promotional/clickbait items via regex, scores source credibility (`0.2`–`0.99`), and extracts facts, stats, entities, and topic tags.
3. `SentimentAgent` (`sentiment_agent.py`, lines 23–150): Scores articles using `POSITIVE_TERMS` and `NEGATIVE_TERMS` lexicons and derives an aggregate `market_signal`.
4. `ReportAgent` (`report_agent.py`, lines 7–302): Builds a daily report, weekly summary, markdown brief, and inline-styled responsive HTML newsletter (note: imports `llm_service` at line 5, though `run()` constructs summaries via string templates without calling `llm_service.generate_completion`).

---

## 4. Frontend

- **Framework:** React + TypeScript (inferred from `frontend/.oxlintrc.json` lines 3–6 and `frontend/index.html` line 14 referencing `/src/main.tsx`).
- **Main pages/components:** **Not found** — `frontend/src/` and `frontend/package.json` are absent from the repository.

---

## 5. Databases and Storage

- **Database Engine:** SQLite via SQLAlchemy (`backend/app/config.py` line 9, `backend/app/database.py` lines 7–15), persisted at `backend/backend/data/insightforge.db` when launched from `backend/`.
- **Initial Seeding:** `seed_initial_demo_data()` (`backend/app/main.py` lines 21–257) seeds 1 demo `ResearchRun`, 5 `Article` rows, 1 `MarketReport`, 1 `Newsletter`, 4 `Subscriber` rows, 1 `ScheduleConfig`, and 4 `User` accounts on startup if empty.

### ORM Models & Tables (`backend/app/models/db_models.py`)

| Model / Table | Fields | Source |
|---|---|---|
| `ResearchRun` (`research_runs`) | `id` (PK), `industry`, `status`, `created_at`, `completed_at`, `total_articles`, `sentiment_summary` (JSON), `execution_log` (JSON), `trigger_type`, `error_message`; relationships: `articles`, `reports`, `newsletters` | `db_models.py` (L6–22) |
| `Article` (`articles`) | `id` (PK), `run_id` (FK `research_runs.id`), `title`, `url`, `source`, `published_date`, `summary`, `raw_content`, `industry`, `credibility_score`, `is_verified`, `sentiment_label`, `sentiment_score`, `key_facts` (JSON), `entities` (JSON), `tags` (JSON), `created_at` | `db_models.py` (L24–45) |
| `MarketReport` (`market_reports`) | `id` (PK), `run_id` (FK `research_runs.id`), `industry`, `report_type`, `title`, `executive_summary`, `macro_takeaways` (JSON), `category_breakdowns` (JSON), `risk_radar` (JSON), `opportunity_outlook` (JSON), `created_at` | `db_models.py` (L47–62) |
| `Newsletter` (`newsletters`) | `id` (PK), `run_id` (FK `research_runs.id`), `industry`, `title`, `edition_name`, `html_content`, `markdown_content`, `key_metrics` (JSON), `sent_count`, `created_at` | `db_models.py` (L64–78) |
| `ScheduleConfig` (`schedule_configs`) | `id` (PK), `industry`, `frequency`, `cron_time`, `is_active`, `last_run_at`, `created_at` | `db_models.py` (L80–89) |
| `Subscriber` (`subscribers`) | `id` (PK), `email` (unique, indexed), `name`, `industry_interests` (JSON), `is_active`, `created_at` | `db_models.py` (L91–99) |
| `User` (`users`) | `id` (PK), `email` (unique, indexed), `password_hash`, `salt`, `full_name`, `role`, `institution`, `interests` (JSON), `created_at` | `db_models.py` (L101–112) |

---

## 6. External Services & APIs

| Category | Provider / Mechanism | Details & Source |
|---|---|---|
| LLM Providers | OpenAI (`gpt-4o-mini`), Groq (`llama-3.1-8b-instant`), Google Gemini (`gemini-1.5-flash` REST) | Configured in `backend/app/services/llm_service.py` (L12–59) with local `_heuristic_synthesis` fallback (L61–70). |
| News / RSS Feeds | Google News RSS, TechCrunch, VentureBeat, FierceBiotech, Finextra, Electrek, CleanTechnica, The Hacker News, Krebs on Security | Fetched asynchronously in `backend/app/agents/collector_agent.py` (L11–44, L99–144) with built-in fallback data (L47–85, L146–190). |
| Email Delivery | SMTP (`smtplib.SMTP` with `STARTTLS`, default `smtp.gmail.com:587`) | `backend/app/services/email_service.py` (L7–57); operates in `"sandbox"` simulation mode when credentials are unset (L17–25). |
| Authentication | Local PBKDF2-HMAC-SHA256 + `PyJWT` (`HS256`, 7-day expiry) | `backend/app/services/auth_service.py` (L1–57). No external OAuth/SSO provider. |
| Task Queue / Streaming | FastAPI `BackgroundTasks` + in-memory `asyncio.Queue` for SSE | `backend/app/api/pipeline_routes.py` (L22, L52, L73–97), `backend/app/orchestrator/pipeline.py` (L19, L30–36). No external queue (Redis/Celery). |
| Job Scheduler | `APScheduler` (`BackgroundScheduler`, cron trigger) | `backend/app/services/scheduler_service.py` (L4–74). Note: scheduled jobs are registered on `POST /api/scheduler/configs` (`scheduler_routes.py` L31); startup in `main.py` starts the scheduler without reloading persisted `ScheduleConfig` rows from SQLite. |
| Caches | **Not found** | No Redis, Memcached, or application cache layer found. |
| Hosting / CDN | **Not found** (except Google Fonts `<link>` in `frontend/index.html` L8–10) | Local Uvicorn execution only (`backend/run_backend.py` L4). |

---

## 7. Configuration & Environment Variables

*(Variable names only; all values/secrets omitted or masked.)*

From `backend/app/config.py`:
- `DATABASE_URL` (line 9)
- `OPENAI_API_KEY` (line 23)
- `GEMINI_API_KEY` (line 24)
- `GROQ_API_KEY` (line 25)
- `DEFAULT_LLM_PROVIDER` (line 26)
- `SMTP_SERVER` (line 29)
- `SMTP_PORT` (line 30)
- `SMTP_USERNAME` (line 31)
- `SMTP_PASSWORD` (line 32)
- `SENDER_EMAIL` (line 33)

From `backend/app/services/auth_service.py`:
- `JWT_SECRET_KEY` (line 9 — falls back to a hardcoded default in source; value masked)

Configuration files (`.env`, `.env.example`, `pyproject.toml`): **not found**.

---

## 8. Deployment Setup

- **Docker (`Dockerfile`, `docker-compose.yml`):** **not found**.
- **CI/CD (`.github/workflows/`, etc.):** **not found**.
- **Hosting / PaaS Config (`vercel.json`, `render.yaml`, `Procfile`, `fly.toml`, etc.):** **not found**.

---

## 9. Tests

- **Automated tests (`tests/`, `test_*.py`, `*.test.ts*`, `*.spec.ts*`, `pytest.ini`, `vitest.config.*`):** **not found**.
