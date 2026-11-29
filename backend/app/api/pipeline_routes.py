from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import List, Dict, Any
import uuid
import asyncio
import json

from ..database import get_db, SessionLocal
from ..models.db_models import ResearchRun, Article, MarketReport, Newsletter
from ..models.schemas import TriggerRunRequest, ResearchRunSchema
from ..orchestrator.pipeline import pipeline_orchestrator
from ..config import settings

router = APIRouter(prefix="/pipeline", tags=["Pipeline"])

@router.get("/industries", response_model=List[str])
def get_supported_industries():
    return settings.DEFAULT_INDUSTRIES

@router.post("/trigger")
def trigger_pipeline(request: TriggerRunRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    run_id = f"run_{uuid.uuid4().hex[:8]}"

    new_run = ResearchRun(
        id=run_id,
        industry=request.industry,
        status="pending",
        trigger_type="manual",
        total_articles=0,
        sentiment_summary={},
        execution_log=[]
    )
    db.add(new_run)
    db.commit()

    # Async task runner
    def run_worker(r_id: str, ind: str, kws: List[str], max_arts: int):
        worker_db = SessionLocal()
        try:
            asyncio.run(pipeline_orchestrator.execute_run(
                run_id=r_id,
                industry=ind,
                db=worker_db,
                custom_keywords=kws,
                max_articles=max_arts,
                trigger_type="manual"
            ))
        finally:
            worker_db.close()

    background_tasks.add_task(run_worker, run_id, request.industry, request.custom_keywords or [], request.max_articles)

    return {
        "success": True,
        "run_id": run_id,
        "industry": request.industry,
        "message": f"Pipeline triggered for industry '{request.industry}'. Tracking ID: {run_id}"
    }

@router.get("/runs", response_model=List[ResearchRunSchema])
def list_runs(db: Session = Depends(get_db)):
    runs = db.query(ResearchRun).order_by(ResearchRun.created_at.desc()).limit(20).all()
    return runs

@router.get("/runs/{run_id}", response_model=ResearchRunSchema)
def get_run(run_id: str, db: Session = Depends(get_db)):
    run_rec = db.query(ResearchRun).filter(ResearchRun.id == run_id).first()
    if not run_rec:
        raise HTTPException(status_code=404, detail="Run not found")
    return run_rec

@router.get("/runs/{run_id}/stream")
async def stream_run_events(run_id: str):
    """Server-Sent Events (SSE) stream for live agent execution progress."""
    queue = asyncio.Queue()

    def event_handler(event_data: Dict[str, Any]):
        queue.put_nowait(event_data)

    pipeline_orchestrator.register_listener(run_id, event_handler)

    async def event_generator():
        try:
            # Yield initial connection ping
            yield f"data: {json.dumps({'type': 'connected', 'run_id': run_id})}\n\n"
            while True:
                data = await queue.get()
                yield f"data: {json.dumps(data)}\n\n"
                if data.get("type") in ["completed", "error"]:
                    break
        except asyncio.CancelledError:
            pass
        finally:
            pipeline_orchestrator.unregister_listener(run_id, event_handler)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
