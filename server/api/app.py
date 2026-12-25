"""The FastAPI app (ROADMAP 2.5): `uvicorn api.app:app --port 8000`, from server/.

- `POST /ask`: a question, answered as a stream of NDJSON events (api/events.py)
- `GET /filings`: what is stored
- `GET /health`: is the process up; it does not wake Neon
- `GET /`: the page, on the deployed site (`config.WEB_DIR`)
"""

from __future__ import annotations

import ipaddress
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

import anyio
import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.staticfiles import StaticFiles

from api.events import ask_events
from api.limits import Limits, Refused
from api.services import Services
from db.connection import LIVE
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


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=config.API_MAX_QUESTION_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=config.API_MAX_HISTORY_TURNS)
    filters: FilterChoice | None = None


def client_address(request: Request) -> str:
    """The visitor's address. The deployed site is behind the host's proxy, which adds it at the end of X-Forwarded-For;
    the ones before it are whatever the visitor sent. IPv6 is counted by its /64, which one visitor has to pick from."""
    address = request.client.host if request.client else ""
    if config.WEB_DIR:
        address = ",".join(request.headers.getlist("x-forwarded-for")).split(",")[-1].strip() or address
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return "unknown"
    return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else str(ip)


class Page(StaticFiles):
    """The built page. It loads nothing from another site, and none may show it in a frame. Its own files are named by
    their content, so a browser keeps them for good."""

    def file_response(self, full_path, *args, **kwargs):
        response = super().file_response(full_path, *args, **kwargs)
        response.headers.update({
            "Cache-Control": "public, max-age=31536000, immutable" if Path(full_path).parent.name == "assets" else "no-cache",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none';"
                                       " form-action 'none'; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"})
        return response


def create_app(start: Callable[[], Services] = Services.start) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = await anyio.to_thread.run_sync(start)   # loads the search model
        app.state.limits = Limits(app.state.services.connect, os.environ.get(LIVE, ""))
        try:
            yield
        finally:
            app.state.services.close()

    # The public site does not show the API's own docs.
    docs = {"docs_url": None, "redoc_url": None, "openapi_url": None} if config.WEB_DIR else {}
    app = FastAPI(title="Grounded QA for SEC Filings", version="0.3", lifespan=lifespan, **docs)
    listed: dict = {"until": 0.0, "body": None}                  # the last answer of /filings

    @app.exception_handler(psycopg.Error)
    def no_database(_request: Request, error: psycopg.Error):
        log.error("the database did not answer: %s", logs.redact(error))
        return JSONResponse({"detail": "The filings could not be reached. Please try again in a moment."}, 503)

    @app.exception_handler(Refused)
    def over_a_limit(_request: Request, refused: Refused):
        return JSONResponse({"detail": str(refused)}, 429, {"Retry-After": str(refused.seconds)})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/filings")
    def filings():
        if listed["until"] > time.monotonic():
            return listed["body"]
        with app.state.services.connect() as conn:
            rows = conn.execute(
                "SELECT ticker, company, form, fiscal_year, fiscal_period, filed, period_end, accession"
                " FROM filings ORDER BY ticker, filed").fetchall()
        body = {"filings": [
            {"ticker": t, "company": c, "form": f, "fiscal_year": y, "fiscal_period": p,
             "filed": filed.isoformat(), "period_end": end.isoformat() if end else None, "accession": a}
            for t, c, f, y, p, filed, end, a in rows]}
        listed.update(until=time.monotonic() + config.API_FILINGS_CACHE_SECONDS, body=body)
        return body

    @app.post("/ask")
    async def ask(request: Request):
        # Another site's page can post plain text here from a visitor's browser, but not JSON.
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return JSONResponse({"detail": "send the question as application/json"}, 415)
        body = bytearray()
        async for part in request.stream():
            body += part
            if len(body) > config.API_MAX_BODY_BYTES:
                return JSONResponse({"detail": f"request larger than {config.API_MAX_BODY_BYTES} bytes"}, 413)
        try:
            asked = AskRequest.model_validate_json(bytes(body))
        except ValidationError as error:
            # Without the context: a validator's ValueError sits there, and is not JSON.
            return JSONResponse({"detail": error.errors(include_url=False, include_input=False, include_context=False)}, 422)
        settle = await anyio.to_thread.run_sync(app.state.limits.take, client_address(request))
        filters = Filters(**asked.filters.model_dump()) if asked.filters else None
        history = [turn.model_dump() for turn in asked.history]
        return StreamingResponse(
            ask_events(asked.question, history, filters or None, app.state.services, settle),
            media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    if config.WEB_DIR:
        app.mount("/", Page(directory=config.WEB_DIR, html=True))   # last: the API's own paths come first
    return app


app = create_app()
