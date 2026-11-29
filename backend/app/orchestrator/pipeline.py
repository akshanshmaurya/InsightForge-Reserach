import asyncio
import datetime
import uuid
import json
from typing import Dict, Any, List, Callable, Optional
from sqlalchemy.orm import Session
from ..models.db_models import ResearchRun, Article, MarketReport, Newsletter
from ..agents.collector_agent import CollectorAgent
from ..agents.verifier_agent import VerifierAgent
from ..agents.sentiment_agent import SentimentAgent
from ..agents.report_agent import ReportAgent

class MultiAgentPipeline:
    def __init__(self):
        self.collector = CollectorAgent()
        self.verifier = VerifierAgent()
        self.sentiment = SentimentAgent()
        self.reporter = ReportAgent()
        self.active_listeners: Dict[str, List[Callable]] = {}

    def register_listener(self, run_id: str, callback: Callable):
        if run_id not in self.active_listeners:
            self.active_listeners[run_id] = []
        self.active_listeners[run_id].append(callback)

    def unregister_listener(self, run_id: str, callback: Callable):
        if run_id in self.active_listeners and callback in self.active_listeners[run_id]:
            self.active_listeners[run_id].remove(callback)

    def _broadcast(self, run_id: str, event_data: Dict[str, Any]):
        listeners = self.active_listeners.get(run_id, [])
        for cb in listeners:
            try:
                cb(event_data)
            except Exception:
                pass

    @staticmethod
    def _parse_datetime(value: Any) -> Optional[datetime.datetime]:
        if isinstance(value, datetime.datetime):
            return value
        if isinstance(value, str) and value:
            try:
                return datetime.datetime.fromisoformat(value)
            except ValueError:
                return None
        return None

    async def execute_run(
        self,
        run_id: str,
        industry: str,
        db: Session,
        custom_keywords: Optional[List[str]] = None,
        max_articles: int = 10,
        trigger_type: str = "manual",
        study_mode: Optional[bool] = None,
        verified_only: Optional[bool] = None,
    ):
        run_record = db.query(ResearchRun).filter(ResearchRun.id == run_id).first()
        if not run_record:
            run_record = ResearchRun(
                id=run_id,
                industry=industry,
                status="collecting",
                trigger_type=trigger_type,
                execution_log=[]
            )
            db.add(run_record)
            db.commit()

        logs = []

        def log_event(entry: Dict[str, Any]):
            logs.append(entry)
            self._broadcast(run_id, {"type": "log", "data": entry})

        pipeline_state: Dict[str, Any] = {
            "run_id": run_id,
            "industry": industry,
            "custom_keywords": custom_keywords or [],
            "max_articles": max_articles
        }
        if study_mode is not None:
            pipeline_state["study_mode"] = study_mode
        if verified_only is not None:
            pipeline_state["verified_only"] = verified_only

        try:
            # Stage 1: Collector Agent
            run_record.status = "collecting"
            db.commit()
            self._broadcast(run_id, {"type": "stage_change", "stage": "collecting", "message": "Agent 1: Harvesting news..."})
            pipeline_state = await self.collector.run(pipeline_state, event_callback=log_event, study_mode=study_mode)

            # Stage 2: Verification Agent
            run_record.status = "verifying"
            db.commit()
            self._broadcast(run_id, {"type": "stage_change", "stage": "verifying", "message": "Agent 2: Verifying facts & credibility..."})
            pipeline_state = await self.verifier.run(pipeline_state, event_callback=log_event, verified_only=verified_only)

            # Stage 3: Sentiment & Trend Agent
            run_record.status = "analyzing"
            db.commit()
            self._broadcast(run_id, {"type": "stage_change", "stage": "analyzing", "message": "Agent 3: Analyzing sentiment & market signals..."})
            pipeline_state = await self.sentiment.run(pipeline_state, event_callback=log_event)

            # Stage 4: Report & Newsletter Agent
            run_record.status = "generating"
            db.commit()
            self._broadcast(run_id, {"type": "stage_change", "stage": "generating", "message": "Agent 4: Generating reports & newsletter..."})
            pipeline_state = await self.reporter.run(pipeline_state, event_callback=log_event)

            # Persistence to Database
            verified_articles = pipeline_state.get("verified_articles", [])
            for art_data in verified_articles:
                art = Article(
                    id=art_data.get("id", f"art_{uuid.uuid4().hex[:8]}"),
                    run_id=run_id,
                    title=art_data.get("clean_title") or art_data.get("title", "Untitled"),
                    url=art_data.get("url", ""),
                    source=art_data.get("source", "Web"),
                    published_date=art_data.get("published_date", ""),
                    summary=art_data.get("summary", ""),
                    raw_content=art_data.get("raw_content", ""),
                    industry=industry,
                    credibility_score=art_data.get("credibility_score", 0.85),
                    is_verified=art_data.get("is_verified", True),
                    sentiment_label=art_data.get("sentiment_label", "Neutral"),
                    sentiment_score=art_data.get("sentiment_score", 0.0),
                    key_facts=art_data.get("key_facts", []),
                    key_stats=art_data.get("key_stats", []),
                    entities=art_data.get("entities", []),
                    tags=art_data.get("tags", []),
                    sentiment_signals=art_data.get("sentiment_signals", {}),
                    feed_url=art_data.get("feed_url"),
                    fetched_at=self._parse_datetime(art_data.get("fetched_at")),
                    http_status=art_data.get("http_status"),
                    source_type=art_data.get("source_type", "live"),
                )
                db.add(art)

            daily = pipeline_state.get("daily_report")
            if daily:
                rep_daily = MarketReport(
                    id=daily["id"],
                    run_id=run_id,
                    industry=industry,
                    report_type="daily",
                    title=daily["title"],
                    executive_summary=daily["executive_summary"],
                    macro_takeaways=daily["macro_takeaways"],
                    category_breakdowns=daily["category_breakdowns"],
                    risk_radar=daily["risk_radar"],
                    opportunity_outlook=daily["opportunity_outlook"]
                )
                db.add(rep_daily)

            weekly = pipeline_state.get("weekly_summary")
            if weekly:
                rep_weekly = MarketReport(
                    id=weekly["id"],
                    run_id=run_id,
                    industry=industry,
                    report_type="weekly",
                    title=weekly["title"],
                    executive_summary=weekly["executive_summary"],
                    macro_takeaways=weekly["macro_takeaways"],
                    category_breakdowns=weekly["category_breakdowns"],
                    risk_radar=weekly["risk_radar"],
                    opportunity_outlook=weekly["opportunity_outlook"]
                )
                db.add(rep_weekly)

            nl = pipeline_state.get("newsletter")
            if nl:
                newsletter_rec = Newsletter(
                    id=nl["id"],
                    run_id=run_id,
                    industry=industry,
                    title=nl["title"],
                    edition_name=nl["edition_name"],
                    html_content=nl["html_content"],
                    markdown_content=nl["markdown_content"],
                    key_metrics=nl["key_metrics"],
                    sent_count=0
                )
                db.add(newsletter_rec)

            run_record.status = "completed"
            run_record.completed_at = datetime.datetime.utcnow()
            run_record.total_articles = len(verified_articles)
            run_record.sentiment_summary = pipeline_state.get("sentiment_summary", {})
            run_record.execution_log = logs
            db.commit()

            self._broadcast(run_id, {
                "type": "completed",
                "run_id": run_id,
                "total_articles": len(verified_articles),
                "sentiment": pipeline_state.get("sentiment_summary", {})
            })

        except Exception as e:
            run_record.status = "failed"
            run_record.error_message = str(e)
            run_record.execution_log = logs
            db.commit()
            self._broadcast(run_id, {"type": "error", "message": str(e)})
            raise e

pipeline_orchestrator = MultiAgentPipeline()
