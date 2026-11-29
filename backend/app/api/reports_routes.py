from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from sqlalchemy.orm import Session
from typing import List, Optional

from ..database import get_db
from ..models.db_models import MarketReport, Newsletter
from ..models.schemas import MarketReportSchema, NewsletterSchema, SendEmailTestRequest
from ..services.email_service import email_service

router = APIRouter(prefix="/reports", tags=["Reports & Newsletters"])

@router.get("", response_model=List[MarketReportSchema])
def list_reports(industry: Optional[str] = None, report_type: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(MarketReport)
    if industry:
        query = query.filter(MarketReport.industry == industry)
    if report_type:
        query = query.filter(MarketReport.report_type == report_type)
    return query.order_by(MarketReport.created_at.desc()).limit(30).all()

@router.get("/newsletters", response_model=List[NewsletterSchema])
def list_newsletters(industry: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(Newsletter)
    if industry:
        query = query.filter(Newsletter.industry == industry)
    return query.order_by(Newsletter.created_at.desc()).limit(20).all()

@router.get("/newsletters/{newsletter_id}", response_model=NewsletterSchema)
def get_newsletter(newsletter_id: str, db: Session = Depends(get_db)):
    nl = db.query(Newsletter).filter(Newsletter.id == newsletter_id).first()
    if not nl:
        raise HTTPException(status_code=404, detail="Newsletter not found")
    return nl

@router.get("/newsletters/{newsletter_id}/preview", response_class=HTMLResponse)
def preview_newsletter_html(newsletter_id: str, db: Session = Depends(get_db)):
    nl = db.query(Newsletter).filter(Newsletter.id == newsletter_id).first()
    if not nl:
        raise HTTPException(status_code=404, detail="Newsletter not found")
    return HTMLResponse(content=nl.html_content)

@router.post("/newsletters/send-test")
def send_test_email(payload: SendEmailTestRequest, db: Session = Depends(get_db)):
    nl = db.query(Newsletter).filter(Newsletter.id == payload.newsletter_id).first()
    if not nl:
        raise HTTPException(status_code=404, detail="Newsletter not found")

    result = email_service.send_newsletter(
        recipient=payload.recipient_email,
        subject=f"[InsightForge AI] {nl.title}",
        html_body=nl.html_content,
        plain_text=nl.markdown_content
    )

    if result.get("success"):
        nl.sent_count = (nl.sent_count or 0) + 1
        db.commit()

    return result
