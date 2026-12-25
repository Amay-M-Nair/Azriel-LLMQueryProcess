"""What a visitor, and the whole site, may ask: a few questions a minute, counted in memory; and on the public site so many a
day and so much credit ever, counted in the database, which outlives the instance (ROADMAP 9.5)."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone
from functools import partial
from typing import Callable

import psycopg

from utils import config, logs

log = logs.get(__name__)

#: One question at a time is counted, so that two cannot both be the day's last. Any constant.
LOCK_ID = 2_001_202_612


class Refused(Exception):
    """A question over a limit: what the visitor is told, and in how many seconds to come back."""

    def __init__(self, message: str, seconds: float):
        super().__init__(message)
        self.seconds = int(seconds) + 1


class Limits:
    """Each question holds `API_QUESTION_RESERVE_USD` from the start until its cost is known. One that never says (the
    visitor left, the instance stopped) keeps it, so the credit counted is never less than the credit spent."""

    def __init__(self, connect, key: str = "", clock: Callable[[], float] = time.time):
        """`connect` lends a database connection. `key` hashes the visitors' addresses, which are never stored."""
        self.connect, self.key, self.clock = connect, key.encode("utf-8"), clock
        self._recent: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def take(self, address: str) -> Callable[[float], None]:
        """Count a question from `address`, or raise `Refused`. What it returns is to be told the question's cost."""
        self._this_minute(address)
        if not config.API_QUESTIONS_PER_DAY:
            return lambda _cost: None
        now = datetime.fromtimestamp(self.clock(), timezone.utc)
        day = now.date()
        until_midnight = (datetime.combine(day + timedelta(days=1), datetime.min.time(), timezone.utc) - now).total_seconds()
        visitor = hmac.new(self.key, f"{day}|{address}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]
        with self.connect() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
            asked, mine, spent = conn.execute(
                "SELECT coalesce(sum(questions) FILTER (WHERE day = %(day)s), 0),"
                " coalesce(sum(questions) FILTER (WHERE day = %(day)s AND visitor = %(visitor)s), 0),"
                " coalesce(sum(cost_usd), 0) FROM usage", {"day": day, "visitor": visitor}).fetchone()
            if spent + config.API_QUESTION_RESERVE_USD > config.API_CREDIT_USD:
                raise Refused("This site has used up its budget for answers, so it is resting for now.", 86_400)
            if asked >= config.API_QUESTIONS_PER_DAY:
                raise Refused(f"This site answers {config.API_QUESTIONS_PER_DAY} questions a day, and today's are used up. "
                              "It opens again at midnight UTC.", until_midnight)
            if mine >= config.API_QUESTIONS_PER_VISITOR:
                raise Refused(f"That was your {config.API_QUESTIONS_PER_VISITOR} questions for today. "
                              "You can ask again after midnight UTC.", until_midnight)
            conn.execute(
                "INSERT INTO usage (day, visitor, questions, cost_usd) VALUES (%s, %s, 1, %s) ON CONFLICT (day, visitor)"
                " DO UPDATE SET questions = usage.questions + 1, cost_usd = usage.cost_usd + excluded.cost_usd",
                (day, visitor, config.API_QUESTION_RESERVE_USD))
        return partial(self._settle, day, visitor)

    def _this_minute(self, address: str) -> None:
        now = self.clock()
        with self._lock:
            recent = self._recent.setdefault(address, deque())
            while recent and recent[0] <= now - 60:
                recent.popleft()
            if len(recent) >= config.API_RATE_PER_MINUTE:
                wait = recent[0] + 60 - now
                raise Refused(f"Too many questions in a minute. Please try again in {int(wait) + 1} seconds.", wait)
            recent.append(now)
            if len(self._recent) > 10_000:                       # keep memory bounded
                self._recent = {a: times for a, times in self._recent.items() if times and times[-1] > now - 60}

    def _settle(self, day: date, visitor: str, cost: float) -> None:
        """Put what the question cost in place of what was held for it."""
        try:
            with self.connect() as conn:
                conn.execute("UPDATE usage SET cost_usd = greatest(cost_usd + %s, 0) WHERE day = %s AND visitor = %s",
                             (cost - config.API_QUESTION_RESERVE_USD, day, visitor))
        except psycopg.Error as error:                           # what was held stays counted
            log.warning("a question's cost was not recorded: %s", logs.redact(error))
