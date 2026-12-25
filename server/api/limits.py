"""What one visitor, and the whole site, may ask: a few questions a minute (`RateLimiter`, in memory), and on the public
site so many a day and so much credit in all (`Allowance`, in the database)."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Callable

import psycopg


class RateLimiter:
    """Questions a minute, for each visitor. Held in memory: right for one instance."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.time):
        self.per_minute, self.clock = per_minute, clock
        self._recent: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, visitor: str) -> float | None:
        """Count a question. None when allowed, else seconds until it would be."""
        now = self.clock()
        with self._lock:
            recent = self._recent.setdefault(visitor, deque())
            while recent and recent[0] <= now - 60:
                recent.popleft()
            if len(recent) >= self.per_minute:
                return recent[0] + 60 - now
            recent.append(now)
            if len(self._recent) > 10_000:                       # keep memory bounded
                self._recent = {v: q for v, q in self._recent.items() if q and q[-1] > now - 60}
            return None


class Refused(Exception):
    """A question over a limit: what the visitor is told, and in how many seconds to come back."""

    def __init__(self, message: str, seconds: int):
        super().__init__(message)
        self.seconds = seconds


@dataclass(frozen=True)
class Ticket:
    """A question let in: the row it was counted in."""

    day: date
    visitor: str


#: One question at a time is counted, so that two cannot both be the day's last. Any constant.
LOCK_ID = 2_001_202_612


class Allowance:
    """How many questions a day the site answers, in all and for one visitor, and how much credit it may spend.

    Each question holds `reserve` dollars from the start until its cost is known. One that never says (the visitor left,
    the instance stopped) keeps it, so the credit counted is never less than the credit spent.
    """

    def __init__(self, per_day: int, per_visitor: int, credit: float, reserve: float, key: str,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self.per_day, self.per_visitor, self.credit, self.reserve = per_day, per_visitor, credit, reserve
        self.key, self.now = key.encode("utf-8"), now

    def take(self, conn: psycopg.Connection, address: str) -> Ticket:
        """Count a question from `address`, or raise `Refused`. Addresses are never stored."""
        now = self.now()
        day = now.date()
        midnight = datetime.combine(day + timedelta(days=1), datetime.min.time(), timezone.utc)
        wait = int((midnight - now).total_seconds()) + 1
        visitor = hmac.new(self.key, f"{day}|{address}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
            asked, mine, spent = conn.execute(
                "SELECT coalesce(sum(questions) FILTER (WHERE day = %(day)s), 0),"
                " coalesce(sum(questions) FILTER (WHERE day = %(day)s AND visitor = %(visitor)s), 0),"
                " coalesce(sum(cost_usd), 0) FROM usage", {"day": day, "visitor": visitor}).fetchone()
            if spent + self.reserve > self.credit:
                raise Refused("This site has used up its budget for answers, so it is resting for now.", 86_400)
            if asked >= self.per_day:
                raise Refused(f"This site answers {self.per_day} questions a day, and today's are used up. "
                              "It opens again at midnight UTC.", wait)
            if mine >= self.per_visitor:
                raise Refused(f"That was your {self.per_visitor} questions for today. "
                              "You can ask again after midnight UTC.", wait)
            conn.execute(
                "INSERT INTO usage (day, visitor, questions, cost_usd) VALUES (%s, %s, 1, %s) ON CONFLICT (day, visitor)"
                " DO UPDATE SET questions = usage.questions + 1, cost_usd = usage.cost_usd + excluded.cost_usd",
                (day, visitor, self.reserve))
        return Ticket(day, visitor)

    def settle(self, conn: psycopg.Connection, ticket: Ticket, cost: float) -> None:
        """Put what the question cost in place of what was held for it."""
        conn.execute("UPDATE usage SET cost_usd = greatest(cost_usd + %s, 0) WHERE day = %s AND visitor = %s",
                     (cost - self.reserve, ticket.day, ticket.visitor))
