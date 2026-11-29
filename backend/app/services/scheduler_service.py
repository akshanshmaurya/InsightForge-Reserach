import asyncio
import uuid
import datetime
from apscheduler.schedulers.background import BackgroundScheduler
from ..database import SessionLocal
from ..models.db_models import ScheduleConfig, ResearchRun

class SchedulerService:
    def __init__(self):
        self.scheduler = BackgroundScheduler()
        self.is_running = False

    def start(self):
        if not self.is_running:
            self.scheduler.start()
            self.is_running = True

    def shutdown(self):
        if self.is_running:
            self.scheduler.shutdown()
            self.is_running = False

    def add_scheduled_job(self, config_id: str, industry: str, cron_time: str, frequency: str = "daily"):
        """Schedules recurring research pipeline execution."""
        from ..orchestrator.pipeline import pipeline_orchestrator

        hour, minute = [int(x) for x in cron_time.split(":")]

        def job_function():
            db = SessionLocal()
            try:
                run_id = f"sch_{uuid.uuid4().hex[:8]}"
                asyncio.run(pipeline_orchestrator.execute_run(
                    run_id=run_id,
                    industry=industry,
                    db=db,
                    max_articles=8,
                    trigger_type="scheduled"
                ))
                config = db.query(ScheduleConfig).filter(ScheduleConfig.id == config_id).first()
                if config:
                    config.last_run_at = datetime.datetime.utcnow()
                    db.commit()
            except Exception as e:
                print(f"[Scheduler Error] Job {config_id} failed: {e}")
            finally:
                db.close()

        # Add to APScheduler
        if frequency == "weekly":
            self.scheduler.add_job(
                job_function,
                "cron",
                day_of_week="mon",
                hour=hour,
                minute=minute,
                id=config_id,
                replace_existing=True
            )
        else:
            self.scheduler.add_job(
                job_function,
                "cron",
                hour=hour,
                minute=minute,
                id=config_id,
                replace_existing=True
            )

    def remove_job(self, config_id: str):
        if self.scheduler.get_job(config_id):
            self.scheduler.remove_job(config_id)

scheduler_service = SchedulerService()
