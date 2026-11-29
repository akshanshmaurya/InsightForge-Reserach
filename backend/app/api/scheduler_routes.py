from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
import uuid

from ..database import get_db
from ..models.db_models import ScheduleConfig, Subscriber
from ..models.schemas import ScheduleConfigSchema, SubscriberSchema, SubscriberCreate
from ..services.scheduler_service import scheduler_service

router = APIRouter(prefix="/scheduler", tags=["Scheduler & Distribution"])

@router.get("/configs", response_model=List[ScheduleConfigSchema])
def list_schedules(db: Session = Depends(get_db)):
    return db.query(ScheduleConfig).all()

@router.post("/configs", response_model=ScheduleConfigSchema)
def create_schedule(industry: str, cron_time: str = "09:00", frequency: str = "daily", db: Session = Depends(get_db)):
    config_id = f"sch_{uuid.uuid4().hex[:8]}"
    schedule = ScheduleConfig(
        id=config_id,
        industry=industry,
        frequency=frequency,
        cron_time=cron_time,
        is_active=True
    )
    db.add(schedule)
    db.commit()
    db.refresh(schedule)

    scheduler_service.add_scheduled_job(config_id, industry, cron_time, frequency)
    return schedule

@router.delete("/configs/{config_id}")
def delete_schedule(config_id: str, db: Session = Depends(get_db)):
    sch = db.query(ScheduleConfig).filter(ScheduleConfig.id == config_id).first()
    if not sch:
        raise HTTPException(status_code=404, detail="Schedule not found")
    
    scheduler_service.remove_job(config_id)
    db.delete(sch)
    db.commit()
    return {"success": True, "message": "Schedule removed"}

@router.get("/subscribers", response_model=List[SubscriberSchema])
def list_subscribers(db: Session = Depends(get_db)):
    return db.query(Subscriber).all()

@router.post("/subscribers", response_model=SubscriberSchema)
def create_subscriber(payload: SubscriberCreate, db: Session = Depends(get_db)):
    existing = db.query(Subscriber).filter(Subscriber.email == payload.email).first()
    if existing:
        existing.name = payload.name
        existing.industry_interests = payload.industry_interests
        existing.is_active = True
        db.commit()
        db.refresh(existing)
        return existing

    sub_id = f"sub_{uuid.uuid4().hex[:8]}"
    subscriber = Subscriber(
        id=sub_id,
        email=payload.email,
        name=payload.name,
        industry_interests=payload.industry_interests,
        is_active=True
    )
    db.add(subscriber)
    db.commit()
    db.refresh(subscriber)
    return subscriber

@router.delete("/subscribers/{subscriber_id}")
def delete_subscriber(subscriber_id: str, db: Session = Depends(get_db)):
    sub = db.query(Subscriber).filter(Subscriber.id == subscriber_id).first()
    if not sub:
        raise HTTPException(status_code=404, detail="Subscriber not found")
    db.delete(sub)
    db.commit()
    return {"success": True, "message": "Subscriber deleted"}
