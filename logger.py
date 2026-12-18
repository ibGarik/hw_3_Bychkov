"""
Модуль забезпечує JSON-логування траєкторії роботи агента.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TrajectoryLogger:
    """Клас зберігає події виконання агента та записує їх у JSON-файл."""

    def __init__(self, query: str = "") -> None:
        self.query = query
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.events: list[dict[str, Any]] = []
        self.final_answer = ""
        self.status = "running"

    def log(self, event_type: str, step: int, payload: dict[str, Any]) -> None:
        """Метод додає новий запис про подію до списку траєкторії."""
        self.events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "step": step,
                "event_type": event_type,
                "payload": payload,
            }
        )

    def finish(self, final_answer: str, status: str = "completed") -> None:
        """Метод фіксує завершення роботи агента та фінальну відповідь."""
        self.final_answer = final_answer
        self.status = status

    def to_dict(self) -> dict[str, Any]:
        """Метод повертає траєкторію у вигляді словника."""
        return {
            "query": self.query,
            "started_at": self.started_at,
            "status": self.status,
            "total_events": len(self.events),
            "events": self.events,
            "final_answer": self.final_answer,
        }

    def save(self, filepath: str | Path) -> None:
        """Метод зберігає траєкторію у вказаний JSON-файл."""
        Path(filepath).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
