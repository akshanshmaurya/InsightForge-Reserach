from abc import ABC, abstractmethod
from typing import Dict, Any, Callable, Optional
import datetime

class BaseAgent(ABC):
    def __init__(self, name: str, role: str):
        self.name = name
        self.role = role

    def log(self, message: str, level: str = "INFO", details: Optional[Dict[str, Any]] = None, callback: Optional[Callable] = None):
        log_entry = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "agent": self.name,
            "role": self.role,
            "level": level,
            "message": message,
            "details": details or {}
        }
        if callback:
            callback(log_entry)
        return log_entry

    @abstractmethod
    async def run(self, state: Dict[str, Any], event_callback: Optional[Callable] = None) -> Dict[str, Any]:
        """Execute the agent logic and update pipeline state."""
        pass
