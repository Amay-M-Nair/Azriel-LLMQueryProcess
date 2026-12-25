"""The FastAPI app (ROADMAP 2.5): `uvicorn api.app:app --port 8000`, from server/ (hosts set the port through $PORT).

- `POST /ask`: a question, answered as a stream of NDJSON events (api/events.py)
- `GET /filings`: what is stored
- `GET /health`: is the process up, without waking Neon; `?deep=1` checks the database too, but not on the public site
- `GET /`: the page, on the deployed site (`config.WEB_DIR`)
"""

from __future__ import annotations

import ipaddress
import os
import time
from contextlib import asynccontextmanager
from typing import Callable

import anyio
import psycopg
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.datastructures import MutableHeaders
from starlette.staticfiles import StaticFiles

from api.events import ask_events
from api.limits import Allowance, RateLimiter, Refused, Ticket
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

    def to_filters(self) -> Filters:
        return Filters(tickers=self.tickers, forms=self.forms, fiscal_years=self.fiscal_years,
                       fiscal_periods=self.fiscal_periods)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=config.API_MAX_QUESTION_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=config.API_MAX_HISTORY_TURNS)
    filters: FilterChoice | None = None


def client_address(request: Request) -> str:
    """The visitor's address. Behind a proxy it is the last in X-Forwarded-For, which the proxy added; the ones before it
    are whatever the visitor sent. An IPv6 visitor has a whole /64 network to pick addresses from, so that is counted."""
    address = request.client.host if request.client else ""
    if config.API_TRUST_FORWARDED_FOR:
        address = ",".join(request.headers.getlist("x-forwarded-for")).split(",")[-1].strip() or address
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return "unknown"
    return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else str(ip)


class SiteHeaders:
    """What browsers are told about the deployed page: load nothing from another site, and let none show it in a frame.
    The page's own files are named by their content, so they are kept for good."""

    HEADERS = {
        "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none';"
                                   " form-action 'none'; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.update(self.HEADERS)
                kept = message["status"] == 200 and scope["path"].startswith("/assets/")
                headers.setdefault("Cache-Control", "public, max-age=31536000, immutable" if kept else "no-cache")
            await send(message)

        await self.app(scope, receive, with_headers if scope["type"] == "http" else send)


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

    site = config.WEB_DIR                                        # set: the deployed, public site
    docs = {"docs_url": None, "redoc_url": None, "openapi_url": None} if site else {}
    app = FastAPI(title="Grounded QA for SEC Filings", version="0.3", lifespan=lifespan, **docs)
    app.state.limiter = RateLimiter(config.API_RATE_PER_MINUTE)
    app.state.allowance = Allowance(
        config.API_QUESTIONS_PER_DAY, config.API_QUESTIONS_PER_VISITOR, config.API_CREDIT_USD,
        config.API_QUESTION_RESERVE_USD, key=os.environ.get(LIVE, "")) if config.API_QUESTIONS_PER_DAY else None
    app.add_middleware(CORSMiddleware, allow_origins=config.API_ALLOWED_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    if site:
        app.add_middleware(SiteHeaders)
    listed: dict = {"until": 0.0, "body": None}                  # the last answer of /filings

    @app.exception_handler(psycopg.Error)
    def no_database(_request: Request, error: psycopg.Error):
        log.error("the database did not answer: %s", logs.redact(error))
        return JSONResponse({"detail": "The filings could not be reached. Please try again in a moment."}, status_code=503)

    @app.get("/health")
    def health(deep: bool = False):
        if site or not deep:
            return {"status": "ok"}
        with app.state.services.connect() as conn:
            chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return {"status": "ok", "database": "ok", "chunks": chunks}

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

    def take(address: str) -> Ticket:
        with app.state.services.connect() as conn:
            return app.state.allowance.take(conn, address)

    def settling(ticket: Ticket) -> Callable[[float], None]:
        def settle(cost: float) -> None:
            try:
                with app.state.services.connect() as conn:
                    app.state.allowance.settle(conn, ticket, cost)
            except psycopg.Error as error:                       # what was held for the question stays counted
                log.warning("a question's cost was not recorded: %s", logs.redact(error))
        return settle

    @app.post("/ask")
    async def ask(request: Request):
        # Another site's page can post plain text here from a visitor's browser, but not JSON.
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return JSONResponse({"detail": "send the question as application/json"}, status_code=415)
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
        address, settle = client_address(request), None
        wait = app.state.limiter.check(address)
        if wait is not None:
            seconds = max(1, int(wait + 0.999))
            return JSONResponse({"detail": "too many questions; try again later", "retry_after": seconds},
                                status_code=429, headers={"Retry-After": str(seconds)})
        if app.state.allowance is not None:
            try:
                settle = settling(await anyio.to_thread.run_sync(take, address))
            except Refused as refused:
                return JSONResponse({"detail": str(refused)}, status_code=429,
                                    headers={"Retry-After": str(refused.seconds)})
        filters = asked.filters.to_filters() if asked.filters else None
        history = [turn.model_dump() for turn in asked.history]
        return StreamingResponse(
            ask_events(asked.question, history, filters or None, app.state.services, settle),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if site:
        app.mount("/", StaticFiles(directory=site, html=True))   # last: the API's own paths come first
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
