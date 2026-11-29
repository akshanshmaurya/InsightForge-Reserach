import os
from pathlib import Path
from pydantic import BaseModel
from typing import List

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "insightforge.db"


def _parse_bool_env(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


class Settings(BaseModel):
    PROJECT_NAME: str = "InsightForge AI"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")
    STUDY_MODE: bool = _parse_bool_env("STUDY_MODE", "false")
    
    # Supported Industries
    DEFAULT_INDUSTRIES: List[str] = [
        "Artificial Intelligence",
        "Healthcare & Biotech",
        "Fintech & Banking",
        "Clean Energy & EV",
        "Cybersecurity",
        "Cloud & Enterprise Software",
        "Quantum & Semiconductor"
    ]
    
    # LLM & AI Keys (Optional - Intelligent built-in engine works out-of-the-box!)
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    DEFAULT_LLM_PROVIDER: str = os.getenv("DEFAULT_LLM_PROVIDER", "auto") # auto, openai, gemini, groq, local
    
    # Email / SMTP Settings (for newsletter dispatch)
    SMTP_SERVER: str = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USERNAME: str = os.getenv("SMTP_USERNAME", "")
    SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")
    SENDER_EMAIL: str = os.getenv("SENDER_EMAIL", "newsletter@insightforge.ai")

settings = Settings()
