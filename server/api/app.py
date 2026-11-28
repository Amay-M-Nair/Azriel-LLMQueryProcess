"""The FastAPI app (ROADMAP 2.5).

    uvicorn api.app:app --port 8000        # from server/ (hosts set the port through $PORT)

Endpoints:
- `POST /ask`     a question, answered as a stream of NDJSON events (api/events.py)
- `GET /filings`  what is stored: company, form, fiscal year and period, filing date
- `GET /health`   is the process up (never touches Neon, so it never wakes it);
                  `?deep=1` checks the database too

Guards: CORS for the allowed origins only, a per-visitor rate limit, and caps
on the request's size, the question's length and the history's.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Callable

import anyio
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from api.events import ask_events
from api.limits import RateLimiter
from api.services import Services
from db.store import Filters
from utils import config, logs

log = logs.get(__name__)


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=config.API_MAX_QUESTION_CHARS)
    answer: str = Field("", max_length=config.API_MAX_HISTORY_CHARS)


class FilterChoice(BaseModel):
    """The UI's company / form / year / quarter filter. Empty lists mean "any"."""

    model_config = ConfigDict(extra="forbid")
    tickers: list[str] = Field(default_factory=list, max_length=20)
    forms: list[str] = Field(default_factory=list, max_length=5)
    fiscal_years: list[int] = Field(default_factory=list, max_length=10)
    fiscal_periods: list[str] = Field(default_factory=list, max_length=4)

    @field_validator("tickers", "forms", "fiscal_periods")
    @classmethod
    def tidy(cls, values: list[str]) -> list[str]:
        if any(not v or len(v) > 12 for v in values):
            raise ValueError("each value must be 1-12 characters")
        return [v.strip().upper() for v in values]

    def to_filters(self) -> Filters:
        return Filters(tickers=self.tickers, forms=self.forms, fiscal_years=self.fiscal_years,
                       fiscal_periods=self.fiscal_periods)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=config.API_MAX_QUESTION_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=config.API_MAX_HISTORY_TURNS)
    filters: FilterChoice | None = None


def client_address(request: Request) -> str:
    if config.API_TRUST_FORWARDED_FOR:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class TooLarge(Exception):
    pass


async def read_capped(request: Request, cap: int) -> bytes:
    """The body, refusing anything over `cap` bytes without reading it all."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > cap:
        raise TooLarge
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > cap:
            raise TooLarge
    return bytes(body)


def create_app(start: Callable[[], Services] = Services.start) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = await anyio.to_thread.run_sync(start)   # connects, loads the index
        try:
            yield
        finally:
            app.state.services.close()

    app = FastAPI(title="Grounded QA for SEC Filings", version="0.2", lifespan=lifespan)
    app.state.limiter = RateLimiter(config.API_RATE_PER_MINUTE, config.API_RATE_PER_DAY)
    app.add_middleware(CORSMiddleware, allow_origins=config.API_ALLOWED_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.get("/health")
    def health(deep: bool = False):
        if not deep:
            return {"status": "ok"}
        with app.state.services.connect() as conn:
            chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return {"status": "ok", "database": "ok", "chunks": chunks}

    @app.get("/filings")
    def filings():
        with app.state.services.connect() as conn:
            rows = conn.execute(
                "SELECT ticker, company, form, fiscal_year, fiscal_period, filed, period_end, accession"
                " FROM filings ORDER BY ticker, filed").fetchall()
        return {"filings": [
            {"ticker": t, "company": c, "form": f, "fiscal_year": y, "fiscal_period": p,
             "filed": filed.isoformat(), "period_end": end.isoformat() if end else None, "accession": a}
            for t, c, f, y, p, filed, end, a in rows]}

    @app.post("/ask")
    async def ask(request: Request):
        try:
            body = await read_capped(request, config.API_MAX_BODY_BYTES)
        except TooLarge:
            return JSONResponse({"detail": f"request larger than {config.API_MAX_BODY_BYTES} bytes"}, status_code=413)
        try:
            asked = AskRequest.model_validate_json(body)
        except ValidationError as error:
            # Without the context: a validator's ValueError sits there, and is not JSON.
            detail = error.errors(include_url=False, include_input=False, include_context=False)
            return JSONResponse({"detail": detail}, status_code=422)
        wait = app.state.limiter.check(client_address(request))
        if wait is not None:
            seconds = max(1, int(wait + 0.999))
            return JSONResponse({"detail": "too many questions; try again later", "retry_after": seconds},
                                status_code=429, headers={"Retry-After": str(seconds)})
        filters = asked.filters.to_filters() if asked.filters else None
        history = [turn.model_dump() for turn in asked.history]
        return StreamingResponse(
            ask_events(asked.question, history, filters or None, app.state.services),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
