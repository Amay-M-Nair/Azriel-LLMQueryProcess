"""How many questions one visitor may ask (ROADMAP 2.5).

Held in memory: right for one server instance, which is what a free host
runs. A visitor is an IP address. Two windows: a burst limit per minute and a
daily one, so a single visitor can neither hammer the API nor use up the day's
Groq quota alone (9.5 adds a cap across all visitors).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Callable


class RateLimiter:
    def __init__(self, per_minute: int, per_day: int, clock: Callable[[], float] = time.time):
        self.per_minute, self.per_day, self.clock = per_minute, per_day, clock
        self._recent: dict[str, deque[float]] = {}
        self._daily: dict[str, tuple[str, int]] = {}   # visitor -> (UTC day, questions)
        self._lock = threading.Lock()

    def check(self, visitor: str) -> float | None:
        """Count a question. None when allowed, else seconds until it would be."""
        now = self.clock()
        day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        with self._lock:
            recent = self._recent.setdefault(visitor, deque())
            while recent and recent[0] <= now - 60:
                recent.popleft()
            today, count = self._daily.get(visitor, (day, 0))
            if today != day:
                count = 0
            if count >= self.per_day:
                tomorrow = (int(now // 86_400) + 1) * 86_400
                return tomorrow - now
            if len(recent) >= self.per_minute:
                return recent[0] + 60 - now
            recent.append(now)
            self._daily[visitor] = (day, count + 1)
            self._forget_idle(now)
            return None

    def _forget_idle(self, now: float) -> None:
        """Keep memory bounded: drop visitors with nothing in the last minute
        whose daily count is from an earlier day."""
        if len(self._recent) < 10_000:
            return
        day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        for visitor in [v for v, q in self._recent.items() if not q]:
            del self._recent[visitor]
            if self._daily.get(visitor, (day,))[0] != day:
                self._daily.pop(visitor, None)
