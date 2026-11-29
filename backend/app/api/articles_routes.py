from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from typing import List, Optional

from ..database import get_db
from ..models.db_models import Article
from ..models.schemas import ArticleSchema

router = APIRouter(prefix="/articles", tags=["Articles"])

@router.get("", response_model=List[ArticleSchema])
def list_articles(
    industry: Optional[str] = None,
    sentiment: Optional[str] = None,
    verified_only: bool = False,
    search: Optional[str] = None,
    limit: int = Query(default=50, le=100),
    db: Session = Depends(get_db)
):
    query = db.query(Article)
    if industry:
        query = query.filter(Article.industry == industry)
    if sentiment:
        query = query.filter(Article.sentiment_label == sentiment)
    if verified_only:
        query = query.filter(Article.is_verified == True)
    if search:
        query = query.filter(Article.title.ilike(f"%{search}%") | Article.summary.ilike(f"%{search}%"))
        
    return query.order_by(Article.created_at.desc()).limit(limit).all()
