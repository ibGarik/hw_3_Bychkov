"""
Модуль містить захисні механізми для ReAct-агента:
обмеження кроків, обмеження часу виконання та детекцію повторних викликів.
"""

import json
import time
from typing import Any

MAX_STEPS = 10
TIMEOUT_SECONDS = 120.0


class LoopDetector:
    """Клас відстежує повторні виклики інструментів із однаковими аргументами."""

    def __init__(self, max_repeats: int = 2) -> None:
        self.max_repeats = max_repeats
        self._counts: dict[str, int] = {}

    def is_loop(self, tool_name: str, args: dict[str, Any]) -> bool:
        """Метод реєструє виклик та повертає True, якщо ліміт повторів перевищено."""
        key = f"{tool_name}:{json.dumps(args or {}, sort_keys=True, ensure_ascii=False)}"
        self._counts[key] = self._counts.get(key, 0) + 1
        return self._counts[key] > self.max_repeats


def is_max_steps_reached(step_count: int, max_steps: int = MAX_STEPS) -> bool:
    """Функція перевіряє, чи досягнуто максимальну кількість кроків."""
    return step_count >= max_steps


def is_timeout_reached(start_time: float, timeout_seconds: float = TIMEOUT_SECONDS) -> bool:
    """Функція перевіряє, чи перевищено дозволений час виконання."""
    return (time.monotonic() - start_time) >= timeout_seconds
