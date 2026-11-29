from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class TriggerRunRequest(BaseModel):
    industry: str = Field(default="Artificial Intelligence", description="Industry to research")
    custom_keywords: Optional[List[str]] = Field(default=None, description="Optional focus keywords")
    max_articles: int = Field(default=10, ge=3, le=30, description="Number of articles to collect")

class ArticleSchema(BaseModel):
    id: str
    run_id: str
    title: str
    url: str
    source: str
    published_date: Optional[str] = None
    summary: Optional[str] = None
    industry: str
    credibility_score: float
    is_verified: bool
    sentiment_label: str
    sentiment_score: float
    key_facts: List[str] = []
    key_stats: List[str] = []
    entities: List[str] = []
    tags: List[str] = []
    sentiment_signals: Dict[str, Any] = {}
    feed_url: Optional[str] = None
    fetched_at: Optional[datetime] = None
    http_status: Optional[int] = None
    source_type: str = "live"
    created_at: datetime

    class Config:
        from_attributes = True

class MarketReportSchema(BaseModel):
    id: str
    run_id: str
    industry: str
    report_type: str
    title: str
    executive_summary: str
    macro_takeaways: List[Dict[str, Any]] = []
    category_breakdowns: List[Dict[str, Any]] = []
    risk_radar: List[Dict[str, Any]] = []
    opportunity_outlook: List[Dict[str, Any]] = []
    created_at: datetime

    class Config:
        from_attributes = True

class NewsletterSchema(BaseModel):
    id: str
    run_id: str
    industry: str
    title: str
    edition_name: str
    html_content: str
    markdown_content: str
    key_metrics: Dict[str, Any] = {}
    sent_count: int
    created_at: datetime

    class Config:
        from_attributes = True

class ResearchRunSchema(BaseModel):
    id: str
    industry: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    total_articles: int
    sentiment_summary: Dict[str, Any] = {}
    execution_log: List[Dict[str, Any]] = []
    trigger_type: str
    error_message: Optional[str] = None
    articles: List[ArticleSchema] = []
    reports: List[MarketReportSchema] = []
    newsletters: List[NewsletterSchema] = []

    class Config:
        from_attributes = True

class ScheduleConfigSchema(BaseModel):
    id: str
    industry: str
    frequency: str
    cron_time: str
    is_active: bool
    last_run_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True

class SubscriberCreate(BaseModel):
    email: str
    name: str
    industry_interests: List[str] = []

class SubscriberSchema(BaseModel):
    id: str
    email: str
    name: str
    industry_interests: List[str] = []
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True

class SendEmailTestRequest(BaseModel):
    recipient_email: str
    newsletter_id: str

# Authentication Schemas
class UserRegister(BaseModel):
    email: str
    password: str
    full_name: str
    role: Optional[str] = "Market Analyst"
    institution: Optional[str] = "GLA University"

class UserLogin(BaseModel):
    email: str
    password: str

class UserResponse(BaseModel):
    id: str
    email: str
    full_name: str
    role: str
    institution: str
    interests: List[str] = []
    created_at: datetime

    class Config:
        from_attributes = True

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse

class UpdateInterestsRequest(BaseModel):
    interests: List[str]
