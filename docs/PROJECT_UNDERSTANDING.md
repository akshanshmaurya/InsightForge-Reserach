# Project Understanding — InsightForge AI

> This document describes the earlier checkout. The jury website is now an offline export sourced from `backend/app/static/demo/`. The obsolete Vite entry and lint config described below have since been removed.

## Summary

InsightForge AI is a FastAPI-based backend (paired with an incomplete frontend directory whose `src/` and `package.json` are missing) designed to harvest industry news from RSS feeds, filter promotional noise, score source credibility and sentiment, and compile structured daily/weekly market reports and responsive HTML newsletters stored in SQLite. In its current state, the system functions as a deterministic, rule-based intelligence and templating pipeline rather than an LLM-driven or personalized recommender: external LLM clients (`LLMService`) are defined but never called, user and subscriber interest profiles are stored in SQLite but never used to fetch, filter, or rank content, and articles are truncated in RSS arrival order rather than ranked. Several supporting subsystems—including startup schedule reloading, automated subscriber email dispatch, frontend source code, tests, and user engagement logging—are incomplete or not found.

---

## 1. Purpose

- **README status:** No `README` file (`README*`) was found anywhere in the repository. Stated product intent is taken from application metadata, comments, and UI markup:
  - `"Multi-Agent Market Research & Automated Newsletter Generator"` (`backend/app/main.py` line 272; `frontend/index.html` line 7).
  - `"LLM & AI Keys (Optional - Intelligent built-in engine works out-of-the-box!)"` (`backend/app/config.py` line 22).
- **Product idea (from code):** InsightForge AI aims to automate market intelligence for 7 predefined industries (or custom industry strings) using a four-agent pipeline (`CollectorAgent`, `VerifierAgent`, `SentimentAgent`, `ReportAgent`) orchestrated asynchronously in FastAPI (`backend/app/orchestrator/pipeline.py`). Users can register/log in, select industry interests, trigger or schedule pipeline runs, watch live agent progress over Server-Sent Events (SSE), browse verified/sentiment-tagged articles, view daily and weekly executive reports, and preview or email HTML newsletters (`backend/app/api/*.py`).
- **Mismatches between claimed/advertised behavior and actual code:**
  - **LLM synthesis vs. static templates:** `backend/app/config.py` (lines 22–26) and `backend/app/services/llm_service.py` define OpenAI, Groq, and Gemini integrations plus a heuristic synthesis engine, and `backend/app/agents/report_agent.py` (line 5) imports `llm_service`. However, **no code anywhere calls `llm_service.generate_completion()`**; all reports and newsletter summaries are generated from hardcoded template strings (`backend/app/agents/report_agent.py` lines 161–289), and `_heuristic_synthesis()` (`backend/app/services/llm_service.py` lines 64–70) returns a single fixed paragraph regardless of input prompt.
  - **Personalization & distribution vs. global feeds:** `User.interests` (`backend/app/models/db_models.py` line 111) and `Subscriber.industry_interests` (`db_models.py` line 97) are stored via API routes, but pipeline runs, article queries, reports, and newsletters never read user or subscriber preferences, and scheduled/manual runs never automatically dispatch newsletters to subscribers.
  - **Scheduled persistence:** `backend/app/main.py` (lines 202–204, 263–264) seeds a default `ScheduleConfig` in SQLite and starts `scheduler_service`, but `SchedulerService.start()` (`backend/app/services/scheduler_service.py` lines 13–16) never loads existing database schedules into APScheduler.
  - **Frontend source missing:** `frontend/index.html` (line 14) references `/src/main.tsx`, but `frontend/src/` and `frontend/package.json` are **not found** (only root config files and a prebuilt `frontend/dist/` directory are present).

---

## 2. End-to-End Flow

Tracing a full user journey from triggering a pipeline run to viewing and emailing the resulting intelligence:

1. **Optional Authentication (`backend/app/api/auth_routes.py`, `backend/app/services/auth_service.py`):**
   - User calls `POST /api/auth/register` (`auth_routes.py:register`) or `POST /api/auth/login` (`auth_routes.py:login`).
   - Password is hashed/verified with PBKDF2-HMAC-SHA256 (`auth_service.hash_password` / `verify_password`) and a 7-day `HS256` JWT is returned (`auth_service.create_access_token`).
   - Note: Only `GET /api/auth/me` and `PUT /api/auth/interests` check `get_current_user` (`auth_routes.py` lines 14–39, 106–115); pipeline, article, report, scheduler, and analytics routes do not require authentication.
2. **Trigger Pipeline Run (`backend/app/api/pipeline_routes.py`):**
   - Client calls `POST /api/pipeline/trigger` (`pipeline_routes.py:trigger_pipeline`, lines 21–59) with `industry`, optional `custom_keywords`, and `max_articles` (`TriggerRunRequest`, `backend/app/models/schemas.py` lines 5–8).
   - Creates a `ResearchRun` row in SQLite with `status="pending"` (`pipeline_routes.py` lines 25–35), schedules `run_worker` via FastAPI `BackgroundTasks` (lines 38–52), and returns `run_id`.
3. **Live Event Subscription (`backend/app/api/pipeline_routes.py`, `backend/app/orchestrator/pipeline.py`):**
   - Client opens an SSE stream at `GET /api/pipeline/runs/{run_id}/stream` (`pipeline_routes.py:stream_run_events`, lines 73–97), which registers an `asyncio.Queue` callback via `pipeline_orchestrator.register_listener` (`pipeline.py` lines 21–24).
4. **Stage 1 — Collection (`backend/app/agents/collector_agent.py`):**
   - `pipeline_orchestrator.execute_run` (`pipeline.py` lines 66–69) sets `status="collecting"` and runs `CollectorAgent.run` (`collector_agent.py` lines 123–220).
   - Selects feed URLs from `INDUSTRY_RSS_FEEDS` (lines 11–44) or a fallback Google News RSS search URL (lines 130–132), appends an extra Google News RSS URL if `custom_keywords` is non-empty (lines 134–136), and fetches up to 8 entries per feed via `CollectorAgent._fetch_rss` (`lines 99–121`) using `httpx`, `feedparser`, and `BeautifulSoup`.
   - If fewer than 4 items were fetched, appends built-in/generated fallback articles (`lines 146–190`). Deduplicates by normalized title (`_normalize_for_dedup`) and base URL (`lines 197–210`), stopping at `max_articles`.
5. **Stage 2 — Verification (`backend/app/agents/verifier_agent.py`):**
   - `execute_run` (`pipeline.py` lines 72–75) sets `status="verifying"` and runs `VerifierAgent.run` (`verifier_agent.py` lines 89–129).
   - Drops promotional entries (`_is_promotional`, lines 25–27, 101–104), computes `credibility_score` (`_calculate_credibility`, lines 29–50), sets `is_verified = cred_score >= 0.65` (line 113), and extracts `key_facts`, `entities`, `tags`, and `key_stats` (`_extract_facts_and_entities`, lines 52–87).
6. **Stage 3 — Sentiment & Trend Analysis (`backend/app/agents/sentiment_agent.py`):**
   - `execute_run` (`pipeline.py` lines 78–81) sets `status="analyzing"` and runs `SentimentAgent.run` (`sentiment_agent.py` lines 65–150).
   - Scores each article (`_analyze_text_sentiment`, lines 27–63) using `POSITIVE_TERMS` and `NEGATIVE_TERMS`, aggregates sentiment counts/percentages, determines `market_signal`, and extracts `top_entities` and `top_trends` (`lines 102–139`).
7. **Stage 4 — Report & Newsletter Synthesis (`backend/app/agents/report_agent.py`):**
   - `execute_run` (`pipeline.py` lines 84–87) sets `status="generating"` and runs `ReportAgent.run` (`report_agent.py` lines 147–302).
   - Constructs a `daily` report, a `weekly` report, a markdown newsletter, and an inline-styled responsive HTML newsletter (`_generate_responsive_html_newsletter`, lines 11–145) featuring the first 5 articles (`verified_articles[:5]`).
8. **Database Persistence (`backend/app/orchestrator/pipeline.py`):**
   - `execute_run` (`lines 90–171`) inserts `Article`, `MarketReport` (`daily` and `weekly`), and `Newsletter` records into SQLite, updates `ResearchRun` (`status="completed"`, `total_articles`, `sentiment_summary`, `execution_log`), commits, and broadcasts `"completed"`.
9. **Consumption & Delivery (`backend/app/api/`):**
   - Users query KPIs via `GET /api/analytics/overview` (`analytics_routes.py:get_analytics_overview`), filter articles via `GET /api/articles` (`articles_routes.py:list_articles`), retrieve reports/newsletters or raw HTML via `GET /api/reports` and `GET /api/reports/newsletters/{id}/preview` (`reports_routes.py`), and trigger email delivery via `POST /api/reports/newsletters/send-test` (`reports_routes.py:send_test_email` -> `email_service.send_newsletter`, `email_service.py` lines 15–57).

---

## 3. Personalization & Ranking Logic

**There is no personalization, ML-based ranking, popularity scoring, or LLM-based ranking in this project.** All selection, filtering, and scoring is deterministic and rule-based, and user profile data is disconnected from content selection.

### Inputs & How Relevance / Selection Is Decided

- **User profile & history:** `User.interests` (`db_models.py` line 111, updated by `PUT /api/auth/interests` in `auth_routes.py` lines 110–115) and `Subscriber.industry_interests` (`db_models.py` line 97) are persisted in SQLite, **but are never read by any agent, orchestrator, feed query, or endpoint** (`not found` in `agents/`, `orchestrator/`, `articles_routes.py`, `reports_routes.py`, `pipeline_routes.py`). No user reading history or click history exists.
- **Article ingestion & truncation (`backend/app/agents/collector_agent.py`):**
  - **Inputs:** `industry` string (matched against `INDUSTRY_RSS_FEEDS` keys at lines 11–44, or interpolated into Google News RSS search at lines 130–132), `custom_keywords` (appends one Google News RSS query at lines 134–136), and `max_articles` (default `10`, bounds `3..30` in `schemas.py` line 8).
  - **Selection & truncation:** `CollectorAgent._fetch_rss` (line 105) takes `feed.entries[:8]` per feed. `CollectorAgent.run` (lines 197–210) iterates through `collected_raw` in feed-iteration order, deduplicates by `_normalize_for_dedup(self._clean_title(art["title"]))` and base URL (`url.split("?")[0].rstrip("/")`), and breaks once `len(unique_articles) >= max_articles`. There is **no** sorting by publish date, keyword match count, or popularity, and `custom_keywords` is not used to filter or rank articles after fetching.
  - **Fallback threshold (`collector_agent.py` line 146):** If `len(collected_raw) < 4`, fallback articles (`FALLBACK_INTELLIGENCE` for `"Artificial Intelligence"` at lines 47–85, or 4 generated templates at lines 152–181) are appended.
- **Credibility & Verification Rules (`backend/app/agents/verifier_agent.py`):**
  - `_is_promotional(text)` (`lines 25–27`): Drops articles matching any of 8 regexes in `PROMOTIONAL_TRIGGERS` (`\bbuy now\b`, `\bsponsored\b`, `\bdiscount code\b`, `\bpromoted\b`, `\blimited offer\b`, `\baffiliate link\b`, `\bgiveaway\b`, `\bclick here to claim\b`, lines 5–8).
  - `_calculate_credibility(source, title, text)` (`lines 29–50`):
    - Base score: `0.80` (line 30)
    - Source reputation bonus: `+0.15` if `source.lower()` matches any of 17 sources in `HIGH_CREDIBILITY_SOURCES` (lines 15–19, 34–35)
    - Clickbait penalty: `-0.25` for each matching pattern in `CLICKBAIT_PATTERNS` (7 patterns, lines 10–13, 38–40)
    - Shouting penalty: `-0.10` if uppercase letters in `title` exceed `45%` (`> 0.45`, lines 43–44)
    - Quantitative evidence bonus: `+0.05` if `text` matches `r'\b\d+(\.\d+)?%|\$\d+(\.\d+)?[BMK]?\b'` (lines 47–48)
    - Clamped to `[0.2, 0.99]` (`round(max(0.2, min(0.99, score)), 2)`, line 50).
  - Verification threshold (`line 113`): `art["is_verified"] = cred_score >= 0.65` (note: articles below `0.65` are still retained in `verified_articles`, line 119).
  - Entity & tag extraction (`_extract_facts_and_entities`, lines 52–87): Extracts up to `6` capitalized tokens excluding 15 `common_words`, up to `3` sentences longer than `30` characters as `facts`, up to `4` regex numeric `stats`, and keyword-matched `tags` across 6 buckets (`AI`, `Biotech`, `Fintech`, `CleanTech`, `Security`, `Enterprise`, defaulting to `["Industry Intelligence"]`).
- **Sentiment Scoring Rules (`backend/app/agents/sentiment_agent.py`):**
  - `_analyze_text_sentiment(text)` (`lines 27–63`): Evaluates `f"{title} {summary} {' '.join(key_facts)}"` (line 77) against `POSITIVE_TERMS` (22 words weighted `0.5` to `0.85`, lines 7–13) and `NEGATIVE_TERMS` (22 words weighted `-0.5` to `-0.9`, lines 15–21):
    - `compound = (pos_score - neg_score) / (total_valence + 1.0)` clamped to `[-1.0, 1.0]` (`lines 46–47`).
    - Label thresholds (`lines 51–56`): `>= 0.15` → `"Positive"`; `<= -0.15` → `"Negative"`; otherwise `"Neutral"`.
  - Market signal thresholds (`lines 106–117`): `avg_sentiment >= 0.25` → `"Bullish Expansion"`; `<= -0.20` → `"Bearish Correction"`; `elif positive_count > negative_count` → `"Cautious Optimism"`; else `"Neutral / Stable"`.
- **Newsletter Story Selection & API Sorting:**
  - `ReportAgent._generate_responsive_html_newsletter` (`report_agent.py` line 23) and markdown builder (`line 263`) slice `articles[:5]` directly in existing order—without sorting by `credibility_score`, `sentiment_score`, or recency.
  - Read endpoints sort solely by `created_at.desc()`: `articles_routes.py:29` (with optional SQL filters `industry`, `sentiment`, `verified_only`, `search` `ILIKE`), `reports_routes.py:20,27`, and `pipeline_routes.py:63`.

---

## 4. LLM Usage

- **Configured LLM Wrapper (`backend/app/services/llm_service.py` lines 6–72):**
  `LLMService.generate_completion(prompt, system_prompt="You are an elite market intelligence analyst.")` defines a fallback cascade:
  1. **OpenAI** (lines 14–28): If `OPENAI_API_KEY` is non-empty, calls `AsyncOpenAI().chat.completions.create` with model `"gpt-4o-mini"`, `temperature=0.3`.
  2. **Groq** (lines 31–45): Else/on exception if `GROQ_API_KEY` is non-empty, calls `AsyncGroq().chat.completions.create` with model `"llama-3.1-8b-instant"`, `temperature=0.3`.
  3. **Google Gemini** (lines 48–59): Else/on exception if `GEMINI_API_KEY` is non-empty, posts to `https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent` via `httpx.AsyncClient` with `timeout=10.0`, concatenating `system_prompt` and `prompt`.
  4. **Heuristic Fallback** (`_heuristic_synthesis`, lines 61–70): Returns one hardcoded 2-sentence static summary ignoring `prompt`.
- **Actual LLM Call Sites:** **0 (not called anywhere).**
  - `backend/app/agents/report_agent.py` line 5 imports `llm_service`, and `backend/app/config.py` line 26 defines `DEFAULT_LLM_PROVIDER`, **but neither `generate_completion` nor `DEFAULT_LLM_PROVIDER` is called or read anywhere in the codebase**.
  - Consequently, prompt inputs/outputs in production runs are `0`, run frequency is `0`, and **caching, token/cost tracking, `max_tokens` caps, and rate limiting are not found** (the only safeguard in `llm_service.py` is `timeout=10.0` on Gemini HTTP requests at line 54 and `try/except ... pass` fallthroughs).

---

## 5. Data Collected & Stored

### Stored Tables (`backend/app/models/db_models.py`, SQLite at `backend/backend/data/insightforge.db`)

- **Users (`users`, lines 101–112):** `id`, `email`, `password_hash`, `salt`, `full_name`, `role`, `institution`, `interests` (JSON list of industry names), `created_at`.
- **Subscribers (`subscribers`, lines 91–99):** `id`, `email`, `name`, `industry_interests` (JSON list), `is_active`, `created_at`.
- **Schedules (`schedule_configs`, lines 80–89):** `id`, `industry`, `frequency`, `cron_time`, `is_active`, `last_run_at`, `created_at`.
- **Research Runs (`research_runs`, lines 6–22):** `id`, `industry`, `status`, `created_at`, `completed_at`, `total_articles`, `sentiment_summary` (JSON counts/percentages/top_entities/top_trends/signal), `execution_log` (JSON array of timestamped agent log dicts), `trigger_type` (`"manual"` or `"scheduled"`), `error_message`.
- **Articles (`articles`, lines 24–45):** `id`, `run_id`, `title`, `url`, `source`, `published_date`, `summary`, `raw_content`, `industry`, `credibility_score`, `is_verified`, `sentiment_label`, `sentiment_score`, `key_facts` (JSON), `entities` (JSON), `tags` (JSON), `created_at`.
- **Market Reports (`market_reports`, lines 47–62):** `id`, `run_id`, `industry`, `report_type` (`"daily"` or `"weekly"`), `title`, `executive_summary`, `macro_takeaways` (JSON), `category_breakdowns` (JSON), `risk_radar` (JSON), `opportunity_outlook` (JSON), `created_at`.
- **Newsletters (`newsletters`, lines 64–78):** `id`, `run_id`, `industry`, `title`, `edition_name`, `html_content`, `markdown_content`, `key_metrics` (JSON), `sent_count`, `created_at`.

### Behavioral, Interaction & Feedback Logging
- **Impressions, clicks, email opens, bounces, and explicit user ratings/feedback:** **not found.** No endpoints, schema fields, or database tables record whether users viewed, clicked, read, or rated any article, report, or newsletter. Only `Newsletter.sent_count` (`db_models.py` line 75) increments on `POST /api/reports/newsletters/send-test` (`reports_routes.py` lines 56–58), including `"sandbox"` simulated sends.

---

## 6. Evaluation

- **Automated tests (unit, integration, end-to-end):** **not found.**
- **Quality metrics, relevance benchmarks, or A/B testing hooks:** **not found.**
- **Operational telemetry only:** `GET /api/analytics/overview` (`backend/app/api/analytics_routes.py` lines 11–66) computes aggregate database counts (`total_runs`, `completed_runs`, `total_articles`, `verified_articles`, `verification_rate`, `avg_credibility`, `total_reports`, `total_newsletters`, `total_subscribers`, sentiment distribution, and per-industry counts), and `ResearchRun.execution_log` (`backend/app/orchestrator/pipeline.py` lines 53–55, 163) records timestamped agent status messages. None of these measure factual accuracy, retrieval precision/recall, ranking quality, or synthesis quality against ground truth.

---

## 7. Current State

### Complete / Working (Based on Code Inspection)
- **Database models, schemas & demo seeding:** `backend/app/database.py`, `backend/app/models/db_models.py`, `backend/app/models/schemas.py`, `backend/app/main.py` (lines 21–257).
- **Authentication:** `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`, `PUT /api/auth/interests` (`backend/app/api/auth_routes.py`, `backend/app/services/auth_service.py`) — requires `PyJWT` installed even though it is omitted from `backend/requirements.txt`.
- **4-Agent Rule-Based Pipeline:** `MultiAgentPipeline` (`pipeline.py`), `CollectorAgent` (`collector_agent.py`), `VerifierAgent` (`verifier_agent.py`), `SentimentAgent` (`sentiment_agent.py`), `ReportAgent` (`report_agent.py`).
- **Read & Management APIs:** Analytics overview (`analytics_routes.py`), article querying (`articles_routes.py`), report/newsletter retrieval & HTML preview (`reports_routes.py`), subscriber CRUD (`scheduler_routes.py`).

### Partial / Stubbed
- **LLM Integration (`backend/app/services/llm_service.py`, `backend/app/config.py`):** Client wrappers exist for OpenAI, Groq, and Gemini, plus a static stub (`_heuristic_synthesis`), **but no component invokes `llm_service`**, `DEFAULT_LLM_PROVIDER` (`config.py:26`) is unused, and `openai`/`groq` are omitted from `backend/requirements.txt`.
- **Newsletter Email Delivery (`backend/app/services/email_service.py`, `backend/app/api/reports_routes.py`):** SMTP `STARTTLS` sending works if credentials are provided, otherwise returns a `"sandbox"` simulation response; only reachable manually via `POST /api/reports/newsletters/send-test`, never triggered automatically for `Subscriber` rows on completed or scheduled runs.
- **Scheduled Pipelines (`backend/app/services/scheduler_service.py`, `backend/app/api/scheduler_routes.py`):** `POST/DELETE /api/scheduler/configs` updates SQLite and an in-memory `BackgroundScheduler`, but `scheduler_service.start()` (`scheduler_service.py:13-16`) never loads saved `ScheduleConfig` rows from SQLite on boot (including the seeded `sch_default_1` in `main.py:203`), and `ScheduleConfig.is_active` is never checked.
- **Custom Keywords & User Interests (`collector_agent.py`, `auth_routes.py`):** `custom_keywords` only adds a Google News RSS feed URL (`collector_agent.py:134-136`) and is neither persisted on `ResearchRun` nor used to filter/score articles; `User.interests` and `Subscriber.industry_interests` are stored in SQLite and unused.
- **Frontend (`frontend/`):** Only `index.html`, `.oxlintrc.json`, and `.gitignore` (plus ignored `dist/` and `node_modules/`) exist; `frontend/src/` and `frontend/package.json` are **not found**.

### Dead Code, Missing Pieces & Bugs
- **TODO/FIXME comments:** **not found** in `backend/` or `frontend/` source files.
- **Dead imports / unused variables:**
  - `backend/app/agents/report_agent.py` line 5: unused import `llm_service`.
  - `backend/app/config.py` line 26: unused `DEFAULT_LLM_PROVIDER`.
  - `backend/app/agents/verifier_agent.py` line 117 (`art["key_stats"]`) and `backend/app/agents/sentiment_agent.py` line 82 (`art["sentiment_signals"]`): computed in memory and discarded before DB persistence (`pipeline.py` lines 92–110) and Pydantic serialization (`schemas.py` lines 10–29).
- **Bugs & edge cases:**
  - **Unverified articles kept (`backend/app/agents/verifier_agent.py` lines 113–119):** Sets `art["is_verified"] = cred_score >= 0.65`, yet unconditionally appends every non-promotional article to `verified_articles`, including those with `is_verified == False`.
  - **Non-thread-safe SSE queue (`backend/app/api/pipeline_routes.py` lines 38–52, 73–97):** `run_worker` runs `asyncio.run(...)` inside a `BackgroundTasks` thread and invokes `queue.put_nowait(...)` on an `asyncio.Queue` belonging to Uvicorn's main event loop without `call_soon_threadsafe`. Also, if `/stream` connects after `execute_run` finishes, it hangs indefinitely waiting on `queue.get()` because no event history is replayed (`pipeline.py` lines 19–36).
  - **Missing dependency in manifest (`backend/requirements.txt`):** `PyJWT` (`import jwt` in `auth_service.py` line 4) is required on startup (`main.py` line 11) but missing from `requirements.txt`.
  - **Unvalidated cron time parsing (`backend/app/services/scheduler_service.py` line 27):** `[int(x) for x in cron_time.split(":")]` raises an unhandled `ValueError` if `cron_time` passed to `POST /api/scheduler/configs` is malformed.
  - **Synthetic query strings on fallback URLs (`backend/app/agents/collector_agent.py` line 185):** Appends `?ref=<6-hex>` to fallback article URLs before persisting `Article.url`.
  - **Sandbox `sent_count` inflation & seed mismatch (`backend/app/api/reports_routes.py` lines 56–58; `backend/app/main.py` line 191):** Increments `Newsletter.sent_count` even in `"sandbox"` mode; initial demo newsletter seeds `sent_count=12` despite seeding only 4 subscribers (`main.py` lines 196–200).
  - **Unauthenticated mutation endpoints & hardcoded fallbacks:** `POST /api/pipeline/trigger`, `DELETE /api/scheduler/configs/{id}`, `POST/DELETE /api/scheduler/subscribers`, and `POST /api/reports/newsletters/send-test` require no authentication; `auth_service.py` line 9 has a hardcoded fallback JWT secret (masked), `main.py` lines 207–252 seed 4 demo accounts with a hardcoded default password (masked), and `main.py` lines 278–279 configure `allow_origins=["*"]` with `allow_credentials=True`.
  - **Working-directory-sensitive SQLite path (`backend/app/config.py` line 9):** Relative URL `sqlite:///./backend/data/insightforge.db` creates `backend/backend/data/insightforge.db` when run from `backend/`, or a different file if launched from another directory.
  - **Deprecated `datetime.utcnow()`:** Used across `main.py`, `db_models.py`, `pipeline.py`, `auth_routes.py`, `auth_service.py`, `scheduler_service.py`, `base_agent.py`, `collector_agent.py`, and `report_agent.py`.

---

## 8. Research-Readiness Notes (Facts Only)

- **Currently measurable from existing schema/logs:**
  - **Pipeline latency & reliability:** `ResearchRun.created_at`, `ResearchRun.completed_at`, `status`, and `error_message` (`db_models.py` lines 11–18) capture run-level duration and success/failure counts. Per-agent timestamps in `ResearchRun.execution_log` (`base_agent.py` lines 11–18, `pipeline.py` lines 53–55) allow deriving stage durations for collection, verification, sentiment, and reporting.
  - **Heuristic distributions:** Persisted `Article.credibility_score`, `is_verified`, `sentiment_score`, `sentiment_label`, `source`, and `tags` (`db_models.py` lines 24–45) enable inspecting output distributions across runs and industries.
- **Missing data / instrumentation not yet present in the codebase:**
  - **Retrieval & fallback provenance:** `CollectorAgent` (`collector_agent.py` lines 118–120, 146–190) silently swallows RSS HTTP/parse exceptions and mixes live RSS entries with fallback entries without saving a source-type flag, feed fetch latency, HTTP status, or pre-dedup raw counts.
  - **Ranking & relevance evaluation:** No ranking stage, feature vector, relevance score, ground-truth relevance dataset, or user-interest matching exists, and no impression, click, dwell-time, email open, or rating logs exist.
  - **LLM cost, token & latency telemetry:** `LLMService` (`llm_service.py`) is not invoked; it records no provider chosen, prompt/completion token counts, API latency, error rates, or cost estimates.
  - **Verification & sentiment ground truth:** Rule-based outputs have no labeled reference set, and intermediate extraction signals (`key_stats`, `sentiment_signals`) are dropped before database persistence.
  - **Email delivery ground truth:** `Newsletter.sent_count` does not separate `"live"` SMTP deliveries from `"sandbox"` simulations, and no delivery/open/click webhook or tracking data exists.
  - **Frontend source & client telemetry:** `frontend/src/` is not found, so client-side rendering latency or UI interaction telemetry cannot be observed or instrumented from source.
