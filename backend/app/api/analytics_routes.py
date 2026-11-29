from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Dict, Any

from ..database import get_db
from ..models.db_models import ResearchRun, Article, MarketReport, Newsletter, Subscriber

router = APIRouter(prefix="/analytics", tags=["Analytics"])

@router.get("/overview")
def get_analytics_overview(db: Session = Depends(get_db)):
    total_runs = db.query(ResearchRun).count()
    completed_runs = db.query(ResearchRun).filter(ResearchRun.status == "completed").count()
    total_articles = db.query(Article).count()
    verified_articles = db.query(Article).filter(Article.is_verified == True).count()
    total_reports = db.query(MarketReport).count()
    total_newsletters = db.query(Newsletter).count()
    total_subscribers = db.query(Subscriber).count()

    # Sentiment distribution
    pos_count = db.query(Article).filter(Article.sentiment_label == "Positive").count()
    neu_count = db.query(Article).filter(Article.sentiment_label == "Neutral").count()
    neg_count = db.query(Article).filter(Article.sentiment_label == "Negative").count()

    # Average credibility
    avg_cred = db.query(func.avg(Article.credibility_score)).scalar() or 0.85

    # Industry distribution
    industry_counts = db.query(Article.industry, func.count(Article.id)).group_by(Article.industry).all()
    industry_breakdown = [{"industry": ind, "count": count} for ind, count in industry_counts]

    # Recent runs summary
    recent_runs = db.query(ResearchRun).order_by(ResearchRun.created_at.desc()).limit(5).all()
    recent_runs_data = [
        {
            "id": r.id,
            "industry": r.industry,
            "status": r.status,
            "articles": r.total_articles,
            "sentiment": r.sentiment_summary.get("market_signal", "Neutral"),
            "created_at": r.created_at.isoformat() if r.created_at else None
        }
        for r in recent_runs
    ]

    return {
        "kpis": {
            "total_runs": total_runs,
            "completed_runs": completed_runs,
            "total_articles": total_articles,
            "verified_articles": verified_articles,
            "verification_rate": round((verified_articles / max(total_articles, 1)) * 100, 1),
            "avg_credibility": round(float(avg_cred), 2),
            "total_reports": total_reports,
            "total_newsletters": total_newsletters,
            "total_subscribers": total_subscribers
        },
        "sentiment_distribution": {
            "positive": pos_count,
            "neutral": neu_count,
            "negative": neg_count
        },
        "industry_breakdown": industry_breakdown,
        "recent_runs": recent_runs_data
    }
