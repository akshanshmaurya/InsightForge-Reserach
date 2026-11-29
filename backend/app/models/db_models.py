from sqlalchemy import Column, Integer, String, Text, Float, Boolean, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from datetime import datetime
from ..database import Base

class ResearchRun(Base):
    __tablename__ = "research_runs"

    id = Column(String(50), primary_key=True, index=True)
    industry = Column(String(100), nullable=False)
    status = Column(String(50), default="pending")  # pending, collecting, verifying, analyzing, generating, completed, failed
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    total_articles = Column(Integer, default=0)
    sentiment_summary = Column(JSON, default=dict)
    execution_log = Column(JSON, default=list) # Array of log entries
    trigger_type = Column(String(50), default="manual") # manual, scheduled
    error_message = Column(Text, nullable=True)

    articles = relationship("Article", back_populates="run", cascade="all, delete-orphan")
    reports = relationship("MarketReport", back_populates="run", cascade="all, delete-orphan")
    newsletters = relationship("Newsletter", back_populates="run", cascade="all, delete-orphan")

class Article(Base):
    __tablename__ = "articles"

    id = Column(String(50), primary_key=True, index=True)
    run_id = Column(String(50), ForeignKey("research_runs.id"), nullable=False)
    title = Column(String(300), nullable=False)
    url = Column(String(1000), nullable=False)
    source = Column(String(100), nullable=False)
    published_date = Column(String(100), nullable=True)
    summary = Column(Text, nullable=True)
    raw_content = Column(Text, nullable=True)
    industry = Column(String(100), nullable=False)
    credibility_score = Column(Float, default=0.85) # 0.0 to 1.0
    is_verified = Column(Boolean, default=True)
    sentiment_label = Column(String(20), default="Neutral") # Positive, Neutral, Negative
    sentiment_score = Column(Float, default=0.0) # -1.0 to +1.0
    key_facts = Column(JSON, default=list)
    key_stats = Column(JSON, default=list)
    entities = Column(JSON, default=list)
    tags = Column(JSON, default=list)
    sentiment_signals = Column(JSON, default=dict)
    feed_url = Column(String(1000), nullable=True)
    fetched_at = Column(DateTime, nullable=True)
    http_status = Column(Integer, nullable=True)
    source_type = Column(String(20), nullable=False, default="live")
    created_at = Column(DateTime, default=datetime.utcnow)

    run = relationship("ResearchRun", back_populates="articles")

class MarketReport(Base):
    __tablename__ = "market_reports"

    id = Column(String(50), primary_key=True, index=True)
    run_id = Column(String(50), ForeignKey("research_runs.id"), nullable=False)
    industry = Column(String(100), nullable=False)
    report_type = Column(String(50), default="daily") # daily, weekly
    title = Column(String(255), nullable=False)
    executive_summary = Column(Text, nullable=False)
    macro_takeaways = Column(JSON, default=list)
    category_breakdowns = Column(JSON, default=list)
    risk_radar = Column(JSON, default=list)
    opportunity_outlook = Column(JSON, default=list)
    created_at = Column(DateTime, default=datetime.utcnow)

    run = relationship("ResearchRun", back_populates="reports")

class Newsletter(Base):
    __tablename__ = "newsletters"

    id = Column(String(50), primary_key=True, index=True)
    run_id = Column(String(50), ForeignKey("research_runs.id"), nullable=False)
    industry = Column(String(100), nullable=False)
    title = Column(String(255), nullable=False)
    edition_name = Column(String(100), nullable=False)
    html_content = Column(Text, nullable=False)
    markdown_content = Column(Text, nullable=False)
    key_metrics = Column(JSON, default=dict)
    sent_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    run = relationship("ResearchRun", back_populates="newsletters")

class ScheduleConfig(Base):
    __tablename__ = "schedule_configs"

    id = Column(String(50), primary_key=True, index=True)
    industry = Column(String(100), nullable=False)
    frequency = Column(String(50), default="daily") # daily, weekly
    cron_time = Column(String(50), default="09:00") # HH:MM format
    is_active = Column(Boolean, default=True)
    last_run_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class Subscriber(Base):
    __tablename__ = "subscribers"

    id = Column(String(50), primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    name = Column(String(100), nullable=False)
    industry_interests = Column(JSON, default=list)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class User(Base):
    __tablename__ = "users"

    id = Column(String(50), primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    salt = Column(String(64), nullable=False)
    full_name = Column(String(100), nullable=False)
    role = Column(String(100), default="Market Analyst")
    institution = Column(String(100), default="GLA University")
    interests = Column(JSON, default=lambda: ["Artificial Intelligence"])
    created_at = Column(DateTime, default=datetime.utcnow)


class StudyPool(Base):
    __tablename__ = "study_pool"

    id = Column(String(50), primary_key=True, index=True)
    snapshot_id = Column(String(100), index=True, nullable=False)
    article_id = Column(String(50), ForeignKey("articles.id"), index=True, nullable=False)
