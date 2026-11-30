from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import datetime
import os
import secrets
import uuid

from .database import engine, Base, SessionLocal
from .config import _parse_bool_env, settings
from .models.db_models import ResearchRun, Article, MarketReport, Newsletter, Subscriber, ScheduleConfig, User
from .services.scheduler_service import scheduler_service
from .services.auth_service import auth_service
from .agents.report_agent import ReportAgent
from .study.ranker_service import ranker_service

from .api.pipeline_routes import router as pipeline_router
from .api.reports_routes import router as reports_router
from .api.articles_routes import router as articles_router
from .api.scheduler_routes import router as scheduler_router
from .api.analytics_routes import router as analytics_router
from .api.auth_routes import router as auth_router

def seed_initial_demo_data():
    """Seeds baseline research data so evaluators experience rich immediate results on day one."""
    db = SessionLocal()
    demo_password = os.getenv("DEMO_USER_PASSWORD", "").strip() or secrets.token_urlsafe(16)
    try:
        if not settings.STUDY_MODE and db.query(ResearchRun).count() == 0:
            print("[InsightForge AI] Seeding initial high-fidelity market intelligence demo dataset...")
            
            run_id = f"run_init_{uuid.uuid4().hex[:6]}"
            init_run = ResearchRun(
                id=run_id,
                industry="Artificial Intelligence",
                status="completed",
                created_at=datetime.datetime.utcnow() - datetime.timedelta(hours=2),
                completed_at=datetime.datetime.utcnow() - datetime.timedelta(hours=1, minutes=58),
                total_articles=5,
                sentiment_summary={
                    "average_score": 0.48,
                    "market_signal": "Bullish Expansion",
                    "signal_color": "emerald",
                    "counts": {"positive": 4, "neutral": 1, "negative": 0, "total": 5},
                    "percentages": {"positive": 80.0, "neutral": 20.0, "negative": 0.0},
                    "top_entities": ["Anthropic", "Nvidia", "OpenAI", "TSMC", "Microsoft"],
                    "top_trends": ["Reasoning Models", "Custom Accelerators", "Agentic Workflows"]
                },
                execution_log=[
                    {"timestamp": datetime.datetime.utcnow().isoformat(), "agent": "Collector Agent", "level": "SUCCESS", "message": "Harvest complete. Collected and deduplicated 5 high-relevance articles."},
                    {"timestamp": datetime.datetime.utcnow().isoformat(), "agent": "Verification Agent", "level": "SUCCESS", "message": "Verification complete. 5 articles validated for credibility and facts."},
                    {"timestamp": datetime.datetime.utcnow().isoformat(), "agent": "Sentiment & Trend Agent", "level": "SUCCESS", "message": "NLP sentiment modeled. Trajectory: Bullish Expansion (Score: +0.48)."},
                    {"timestamp": datetime.datetime.utcnow().isoformat(), "agent": "Report & Newsletter Agent", "level": "SUCCESS", "message": "Daily Brief, Weekly Summary, and HTML Newsletter generated."}
                ],
                trigger_type="manual"
            )
            db.add(init_run)

            demo_articles = [
                {
                    "title": "Next-Gen Foundation Models Achieve Unprecedented Autonomous Reasoning Benchmarks",
                    "url": "https://techcrunch.com/ai/foundation-reasoning-breakthrough",
                    "source": "TechCrunch",
                    "summary": "Researchers demonstrate breakthrough in multi-step reasoning capabilities with reduced latency and lower inference compute costs.",
                    "cred": 0.95,
                    "sentiment_label": "Positive",
                    "sentiment_score": 0.65,
                    "facts": ["Multi-step reasoning capabilities benchmarked at +42% accuracy", "Enterprise adoption of domain agents forecast to expand 74%"],
                    "entities": ["DeepMind", "Nvidia", "Meta"],
                    "tags": ["AI", "Enterprise"]
                },
                {
                    "title": "Semiconductor Giants Unveil Custom AI Accelerators Targeting Ultra-Efficient Datacenters",
                    "url": "https://venturebeat.com/ai/datacenter-chips-efficiency",
                    "source": "VentureBeat",
                    "summary": "Next-generation 2nm silicon nodes and liquid cooling designs demonstrate 3.8x compute density with 40% reduced energy consumption per token.",
                    "cred": 0.92,
                    "sentiment_label": "Positive",
                    "sentiment_score": 0.58,
                    "facts": ["2nm silicon nodes achieve 3.8x compute density", "40% energy consumption reduction per inference token"],
                    "entities": ["TSMC", "Broadcom", "Nvidia"],
                    "tags": ["AI", "CleanTech"]
                },
                {
                    "title": "Global Regulators Publish Standardized Safety and Auditing Framework for Autonomous Agents",
                    "url": "https://reuters.com/technology/ai-global-regulations-framework",
                    "source": "Reuters",
                    "summary": "The multi-lateral accord outlines transparency standards, watermark authentication for synthetic media, and liability protocols for automated agents.",
                    "cred": 0.96,
                    "sentiment_label": "Neutral",
                    "sentiment_score": 0.05,
                    "facts": ["Unified auditing metrics established across financial and cybersecurity sectors", "Governance audit trails mandated"],
                    "entities": ["European Union", "FTC", "NIST"],
                    "tags": ["Security", "Enterprise"]
                },
                {
                    "title": "Open-Source LLMs Narrow the Capability Divide With Proprietary Frontier Architectures",
                    "url": "https://huggingface.co/blog/open-weights-frontier-parity",
                    "source": "Hugging Face",
                    "summary": "New open-weight models with synthetic distillation achieve parity with commercial API endpoints across math, multilingual, and tool-use benchmarks.",
                    "cred": 0.90,
                    "sentiment_label": "Positive",
                    "sentiment_score": 0.52,
                    "facts": ["Open-weights models achieve parity with proprietary commercial APIs", "Distillation drastically cuts token egress costs"],
                    "entities": ["Hugging Face", "Mistral", "Meta"],
                    "tags": ["AI"]
                },
                {
                    "title": "Enterprise RAG and Agentic Workflows Displace Traditional Enterprise Search Systems",
                    "url": "https://bloomberg.com/enterprise-tech/rag-agent-transformation",
                    "source": "Bloomberg",
                    "summary": "Venture funding for agentic memory databases, vector indexing, and contextual retrieval engines reaches new quarterly record.",
                    "cred": 0.94,
                    "sentiment_label": "Positive",
                    "sentiment_score": 0.60,
                    "facts": ["Venture capital funding hits quarterly record for agent memory platforms", "Legacy CRM and ERP integration accelerates"],
                    "entities": ["Bloomberg", "Salesforce", "Snowflake"],
                    "tags": ["Enterprise", "Fintech"]
                }
            ]

            for d in demo_articles:
                art = Article(
                    id=f"art_init_{uuid.uuid4().hex[:6]}",
                    run_id=run_id,
                    title=d["title"],
                    url=d["url"],
                    source=d["source"],
                    published_date=datetime.datetime.utcnow().strftime("%Y-%m-%d"),
                    summary=d["summary"],
                    raw_content=d["summary"],
                    industry="Artificial Intelligence",
                    credibility_score=d["cred"],
                    is_verified=True,
                    sentiment_label=d["sentiment_label"],
                    sentiment_score=d["sentiment_score"],
                    key_facts=d["facts"],
                    key_stats=[],
                    entities=d["entities"],
                    tags=d["tags"],
                    sentiment_signals={},
                    feed_url=None,
                    fetched_at=datetime.datetime.utcnow(),
                    http_status=None,
                    source_type="fallback",
                )
                db.add(art)

            # Daily Report
            rep = MarketReport(
                id=f"rep_init_{uuid.uuid4().hex[:6]}",
                run_id=run_id,
                industry="Artificial Intelligence",
                report_type="daily",
                title="Daily Intelligence Brief: Artificial Intelligence Market Dynamics",
                executive_summary="Cross-agent market intelligence indicates a bullish expansion trajectory across the Artificial Intelligence sector. Institutional momentum is anchored around Nvidia, TSMC, and Anthropic, with accelerated capital allocation toward scalable inference chips, verifiable reasoning models, and enterprise agentic platforms.",
                macro_takeaways=[
                    {"topic": "Compute & Silicon Velocity", "finding": "Next-gen 2nm nodes deliver 3.8x compute density with 40% reduced power.", "impact": "Critical"},
                    {"topic": "Open Source vs Closed Parity", "finding": "Synthetic data distillation closes performance gap for specialized enterprise applications.", "impact": "High"},
                    {"topic": "Regulatory Governance", "finding": "Global standard accords establish mandatory auditing trails for autonomous agents.", "impact": "Medium"}
                ],
                category_breakdowns=[
                    {"category": "Reasoning & Frontier Models", "summary": "Substantial accuracy jumps on multi-step reasoning benchmarks.", "article_count": 3},
                    {"category": "Datacenter & Hardware Infrastructure", "summary": "Silicon innovations resolve power bottlenecks.", "article_count": 2}
                ],
                risk_radar=[
                    {"risk": "High-Bandwidth Memory (HBM) Allocation", "severity": "Moderate", "mitigation": "Diversified foundry relationships and speculative decoding."},
                    {"risk": "Regulatory Compliance Costs", "severity": "High", "mitigation": "Automated governance logging and provenance watermarking."}
                ],
                opportunity_outlook=[
                    {"opportunity": "Agentic Enterprise Operations", "timeframe": "0-6 months", "potential": "Multi-hop automated workflow productivity."},
                    {"opportunity": "Domain Distillation", "timeframe": "3-9 months", "potential": "Cost-effective on-premise model execution."}
                ]
            )
            db.add(rep)

            # Newsletter
            reporter = ReportAgent()
            demo_articles_for_nl = [
                {"clean_title": d["title"], "title": d["title"], "url": d["url"], "source": d["source"], "summary": d["summary"], "sentiment_label": d["sentiment_label"], "credibility_score": d["cred"]}
                for d in demo_articles
            ]
            html_nl = reporter._generate_responsive_html_newsletter(
                industry="Artificial Intelligence",
                edition="Volume 26.44",
                date_str=datetime.datetime.utcnow().strftime("%B %d, %Y"),
                exec_summary="Cross-agent market intelligence indicates a bullish expansion trajectory across the Artificial Intelligence sector. Institutional momentum is anchored around Nvidia, TSMC, and Anthropic, with accelerated capital allocation toward scalable inference chips and agentic platforms.",
                sentiment={"average_score": 0.48, "market_signal": "Bullish Expansion", "signal_color": "emerald"},
                articles=demo_articles_for_nl
            )

            nl = Newsletter(
                id=f"nl_init_{uuid.uuid4().hex[:6]}",
                run_id=run_id,
                industry="Artificial Intelligence",
                title=f"Artificial Intelligence Market Pulse - {datetime.datetime.utcnow().strftime('%B %d, %Y')}",
                edition_name="Volume 26.44",
                html_content=html_nl,
                markdown_content="# InsightForge AI Demo Pulse\nBullish trajectory observed.",
                key_metrics={"sentiment_score": 0.48, "market_signal": "Bullish Expansion", "articles_count": 5},
                sent_count=12
            )
            db.add(nl)

            # Seed default subscribers
            sub1 = Subscriber(id="sub_1", email="lead.analyst@venturecapital.com", name="Sarah Jenkins", industry_interests=["Artificial Intelligence", "Fintech & Banking"])
            sub2 = Subscriber(id="sub_2", email="tejas.mishra@gla.ac.in", name="Tejas Mishra", industry_interests=["Artificial Intelligence", "Cybersecurity"])
            sub3 = Subscriber(id="sub_3", email="madhav.sharma@gla.ac.in", name="Madhav Sharma", industry_interests=["Artificial Intelligence", "Healthcare & Biotech"])
            sub4 = Subscriber(id="sub_4", email="akshansh.maurya@gla.ac.in", name="Akshansh Maurya", industry_interests=["Clean Energy & EV", "Fintech & Banking"])
            db.add_all([sub1, sub2, sub3, sub4])

            # Seed default schedule
            sch = ScheduleConfig(id="sch_default_1", industry="Artificial Intelligence", frequency="daily", cron_time="09:00", is_active=True)
            db.add(sch)

            # Seed default users with secure cryptographic salted passwords
            demo_users = [
                ("usr_1", "tejas.mishra@gla.ac.in", "Tejas Mishra", "Project Lead & AI Engineer", ["Artificial Intelligence", "Cybersecurity", "Fintech & Banking"]),
                ("usr_2", "madhav.sharma@gla.ac.in", "Madhav Sharma", "NLP & Research Architect", ["Artificial Intelligence", "Healthcare & Biotech", "Quantum & Semiconductor"]),
                ("usr_3", "akshansh.maurya@gla.ac.in", "Akshansh Maurya", "Market Intelligence Lead", ["Fintech & Banking", "Clean Energy & EV", "Cloud & Enterprise Software"]),
                ("usr_4", "evaluator@gla.ac.in", "Dr. Faculty Evaluator", "Department Reviewer", ["Artificial Intelligence", "Healthcare & Biotech", "Fintech & Banking"])
            ]
            for uid, email, name, role, interests in demo_users:
                pwd_hash, salt = auth_service.hash_password(demo_password)
                u = User(
                    id=uid,
                    email=email,
                    password_hash=pwd_hash,
                    salt=salt,
                    full_name=name,
                    role=role,
                    institution="GLA University",
                    interests=interests
                )
                db.add(u)

            db.commit()
            print("[InsightForge AI] Demo dataset and accounts successfully seeded.")

        # Ensure demo users exist even if runs were already created
        if db.query(User).count() == 0:
            print("[InsightForge AI] Seeding default authenticated users...")
            demo_users = [
                ("usr_1", "tejas.mishra@gla.ac.in", "Tejas Mishra", "Project Lead & AI Engineer", ["Artificial Intelligence", "Cybersecurity", "Fintech & Banking"]),
                ("usr_2", "madhav.sharma@gla.ac.in", "Madhav Sharma", "NLP & Research Architect", ["Artificial Intelligence", "Healthcare & Biotech", "Quantum & Semiconductor"]),
                ("usr_3", "akshansh.maurya@gla.ac.in", "Akshansh Maurya", "Market Intelligence Lead", ["Fintech & Banking", "Clean Energy & EV", "Cloud & Enterprise Software"]),
                ("usr_4", "evaluator@gla.ac.in", "Dr. Faculty Evaluator", "Department Reviewer", ["Artificial Intelligence", "Healthcare & Biotech", "Fintech & Banking"])
            ]
            for uid, email, name, role, interests in demo_users:
                pwd_hash, salt = auth_service.hash_password(demo_password)
                u = User(
                    id=uid,
                    email=email,
                    password_hash=pwd_hash,
                    salt=salt,
                    full_name=name,
                    role=role,
                    institution="GLA University",
                    interests=interests
                )
                db.add(u)
            db.commit()
    except Exception as e:
        print(f"[InsightForge AI Seed Error] {e}")
        db.rollback()
    finally:
        db.close()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Create tables and seed
    Base.metadata.create_all(bind=engine)
    seed_initial_demo_data()
    if settings.STUDY_MODE or _parse_bool_env("STUDY_MODE", "false"):
        ranker_service.startup()
    scheduler_service.start()
    yield
    # Shutdown
    scheduler_service.shutdown()

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Multi-Agent Market Research & Automated Newsletter Generator",
    lifespan=lifespan
)

# Enable CORS for frontend Vite dev server and production builds
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router, prefix=settings.API_PREFIX)
app.include_router(pipeline_router, prefix=settings.API_PREFIX)
app.include_router(reports_router, prefix=settings.API_PREFIX)
app.include_router(articles_router, prefix=settings.API_PREFIX)
app.include_router(scheduler_router, prefix=settings.API_PREFIX)
app.include_router(analytics_router, prefix=settings.API_PREFIX)

@app.get("/")
def health_check():
    return {
        "status": "online",
        "app": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "team": ["Madhav Sharma", "Akshansh Maurya", "Tejas Mishra"],
        "institution": "GLA University"
    }
