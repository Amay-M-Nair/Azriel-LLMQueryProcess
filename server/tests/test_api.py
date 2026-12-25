"""The FastAPI service (ROADMAP 2.5): the real app and pipeline over two small made-up filings in a throwaway schema, with
a stand-in answer model and embedder."""

import hashlib
import json
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone

import psycopg
import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from api import app as api_app
from api.limits import Limits, Refused
from api.services import Services
from backend.providers.base import ProviderError
from db import ingest
from tests.fakes import INTENT, FakeProvider, facets_reply
from tests.test_db_ingest import fake_embed
from utils import config

pytestmark = pytest.mark.roadmap("2.5")

# The stand-in's answer, as a model in strict mode would send it (3.3).
ANSWER = {"claims": [{"text": "Total net sales were $478.8 billion.", "citations": [1]},
                     {"text": "Services grew.", "citations": [1, 2]}],
          "declined": False, "decline_reason": None}
ANSWER_TEXT = "Total net sales were $478.8 billion. [1] Services grew. [1, 2]"
# Both companies, so the search reads both made-up filings and the answer's two citations have two excerpts to point at.
FACETS = facets_reply(("AAPL", 2025, "FY"), ("MSFT", 2025, "FY"), metric="total net sales")
BY_STAGE = {
    "classify": INTENT, "facets": FACETS, "answer": json.dumps(ANSWER),
    "rewrite": '{"question": "What were Apple\'s net sales in fiscal 2024?"}',
    "check": json.dumps({"checks": [{"claim": 1, "verdict": "supported", "reason": ""},
                                    {"claim": 2, "verdict": "unsupported", "reason": "it says nothing of services"}]}),
}


class Staged(FakeProvider):
    """Gives each stage its fixed reply."""

    def __init__(self, **replies):
        super().__init__(usage={"model": "fake", "prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 5,
                                "reasoning_tokens": 0})
        self.by_stage = BY_STAGE | replies

    def reply(self):
        return self.by_stage[self.stage]


def html(company, title, paragraphs):
    body = "".join(f"<p>{company} {title} paragraph {n}. Total net sales and services revenue grew in the "
                   f"Americas, Europe and Greater China during the fiscal year.</p>" for n in range(paragraphs))
    return f"<html><body><h1>{company} {title}</h1>{body}</body></html>".encode()


@pytest.fixture(scope="module")
def db(neon_migrated, tmp_path_factory):
    conn = neon_migrated
    conn.execute("TRUNCATE filings, tables, eval_runs CASCADE")
    folder = tmp_path_factory.mktemp("filings")
    sources = []
    for ticker, cik, accession in [("AAPL", "0000320193", "0000320193-25-000079"),
                                   ("MSFT", "0000789019", "0000950170-25-000100")]:
        content = html(ticker, "10-K FY2025", 6)
        path = folder / f"{ticker}.htm"
        path.write_bytes(content)
        sources.append(ingest.Source({
            "ticker": ticker, "cik": cik, "company": ticker + " Inc.", "form": "10-K", "accession": accession,
            "filing_date": "2025-10-31", "report_date": "2025-09-27", "primary_document": path.name,
            "fiscal_year_end": "0927", "fiscal_year": 2025, "fiscal_period": "FY",
            "sha256": hashlib.sha256(content).hexdigest()}, path))
    ingest.ingest(conn, sources, embed=fake_embed)
    return conn


@pytest.fixture
def client_for(db, monkeypatch):
    """A factory: a TestClient over the real app, with the given provider."""
    monkeypatch.setattr("ingestion.embedder.embed", fake_embed)
    clients = []

    def make(provider=None, **settings):
        for name, value in settings.items():
            monkeypatch.setattr(config, name, value)
        services = Services(lambda: nullcontext(db), provider or Staged())
        client = TestClient(api_app.create_app(start=lambda: services))
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def ask(client, **body):
    with client.stream("POST", "/ask", json=body) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["content-type"].startswith("application/x-ndjson")
        return [json.loads(line) for line in response.iter_lines() if line]


# --- /ask streams the pipeline -----------------------------------------------------

def test_ask_streams_stages_route_sources_tokens_then_done(client_for):
    events = ask(client_for(), question="What were Apple's total net sales in fiscal 2025?")
    types = [e["type"] for e in events]
    assert types[0] == "stage" and types[-1] == "done"
    assert types.index("route") < types.index("sources") < types.index("token") < types.index("answer")
    assert "".join(e["text"] for e in events if e["type"] == "token") == ANSWER_TEXT
    assert [e for e in events if e["type"] == "token"][0]["text"] == "Total net sales were $478.8 billion. [1]", \
        "a claim at a time"
    assert next(e for e in events if e["type"] == "answer")["answer"] == ANSWER

    route = next(e for e in events if e["type"] == "route")
    assert route["route"] == "retrieval" and route["searched_for"].startswith("What were Apple")
    sources = next(e for e in events if e["type"] == "sources")["items"]
    assert [s["n"] for s in sources] == list(range(1, len(sources) + 1)), "numbered as the answer cites them"
    assert {s["ticker"] for s in sources} == {"AAPL", "MSFT"}
    assert all(s["text"] and s["accession"] and s["end_char"] > s["start_char"] for s in sources)
    done = events[-1]
    # Two calls, the facets and the answer: the question names Apple, so the
    # classifier's rule settles it for free.
    assert done["api_calls"] == 2 and done["tokens"]["prompt_tokens"] == 20 and "answer" in done["seconds"]
    assert route["facets"] == json.loads(FACETS), "what the question asks about, for the trace panel"
    assert done["invalid_replies"] == 0


def test_the_verdict_event_follows_the_answer_with_a_mark_for_each_claim(client_for):
    """7.4: after the answer, both checks read it. The made-up filings print no $478.8 billion, so the verifier
    marks claim 1 unsupported although the model-checker passed it; claim 2 has no figure, so the checker decides."""
    events = ask(client_for(VERDICT=True), question="What were Apple's total net sales in fiscal 2025?")
    types = [e["type"] for e in events]
    assert types.index("answer") < types.index("verdict") < types.index("done")
    verdict = next(e for e in events if e["type"] == "verdict")
    assert verdict["verdict"] == "partly unsupported"
    assert [(c["n"], c["status"], c["by"]) for c in verdict["claims"]] == [(1, "unsupported", "verifier"),
                                                                           (2, "unsupported", "checker")]
    assert "$478.8 billion is not in the passages this claim cites" in verdict["claims"][0]["reasons"][0]
    assert verdict["counts"] == {"supported": 0, "check": 0, "unsupported": 2, "unchecked": 0}
    done = events[-1]
    assert done["api_calls"] == 3 and "verdict" in done["seconds"], "the checker's one call, and its own stage"


def test_there_is_no_verdict_event_when_it_is_off(client_for):
    events = ask(client_for(VERDICT=False), question="What were Apple's total net sales in fiscal 2025?")
    assert "verdict" not in [e["type"] for e in events]


def test_filters_narrow_the_search(client_for):
    events = ask(client_for(), question="What were total net sales?", filters={"tickers": ["msft"]})
    sources = next(e for e in events if e["type"] == "sources")["items"]
    assert sources and {s["ticker"] for s in sources} == {"MSFT"}


def test_history_reaches_the_pipeline(client_for):
    provider = Staged()
    ask(client_for(provider), question="And the year before?",
        history=[{"question": "What were Apple's net sales in fiscal 2025?", "answer": "$478.8 billion."}])
    rewrite_prompts = [prompt for stage, (_, prompt) in zip(provider.stages, provider.prompts) if stage == "rewrite"]
    assert rewrite_prompts and "Apple's net sales in fiscal 2025" in rewrite_prompts[0]


def test_a_failing_answer_ends_with_an_error_not_done(client_for):
    events = ask(client_for(Staged(answer=ProviderError("Groq is rate limited; try in 20s"))),
                 question="What were Apple's total net sales?")
    assert events[-1] == {"type": "error", "message": "Groq is rate limited; try in 20s"}
    assert "done" not in [e["type"] for e in events]


def test_an_unexpected_failure_says_little_and_logs_the_rest(client_for):
    events = ask(client_for(Staged(answer=KeyError("internal detail"))), question="Net sales?")
    assert events[-1]["type"] == "error" and "internal detail" not in events[-1]["message"]


# --- Guards ---------------------------------------------------------------------------

def test_oversized_and_invalid_requests_are_refused(client_for):
    client = client_for()
    assert client.post("/ask", content=b'{"question": "' + b"x" * 9000 + b'"}',
                       headers={"content-type": "application/json"}).status_code == 413
    for body in [{"question": ""}, {"question": "x" * 1001}, {"question": "hi", "surprise": 1},
                 {"question": "hi", "history": [{"question": "q", "answer": "a"}] * 5},
                 {"question": "hi", "filters": {"tickers": ["WAY-TOO-LONG-TICKER"]}}]:
        assert client.post("/ask", json=body).status_code == 422, body
    assert client.post("/ask", content=b"not json", headers={"content-type": "application/json"}).status_code == 422


def test_over_a_limit_is_a_429_that_says_when_to_come_back(client_for):
    client = client_for(API_RATE_PER_MINUTE=2)
    for _ in range(2):
        ask(client, question="Net sales?")
    over = client.post("/ask", json={"question": "Net sales?"})
    assert over.status_code == 429 and 1 <= int(over.headers["retry-after"]) <= 61 and "seconds" in over.json()["detail"]


def test_a_page_elsewhere_cannot_ask_from_a_visitors_browser(client_for):
    """A browser lets any site post plain text to another. JSON it asks about first, and nothing here gives leave."""
    client = client_for()
    assert client.post("/ask", content=b'{"question": "Net sales?"}', headers={"content-type": "text/plain"}).status_code == 415
    asked_first = client.options("/ask", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in asked_first.headers


def address_of(*sent: str, header="cf-connecting-ip"):
    headers = [(header.encode(), value.encode()) for value in sent]
    return api_app.client_address(Request({"type": "http", "headers": headers, "client": ("10.0.0.1", 1)}))


@pytest.mark.roadmap("9.5")
def test_a_visitor_cannot_claim_another_address(monkeypatch):
    assert address_of("1.2.3.4") == "10.0.0.1", "with no proxy in front, the header is anyone's to write"
    monkeypatch.setattr(config, "WEB_DIR", "/app/web")
    assert address_of("203.0.113.7") == "203.0.113.7", "Cloudflare, in front of the site, writes it"
    assert address_of("1.2.3.4", "203.0.113.7") == address_of("1.2.3.4, 203.0.113.7") == "203.0.113.7", "its own is the last"
    for header in ("x-forwarded-for", "true-client-ip", "x-real-ip"):
        assert address_of("1.2.3.4", header=header) == "10.0.0.1", "a visitor can write this one"
    assert address_of("2001:db8:1:2:aaaa::1") == address_of("2001:db8:1:2:bbbb::9") == "2001:db8:1:2::/64"
    assert address_of("not an address") == "unknown"


# --- The limits; the public site's are kept in the database (9.5) ----------------------

TEN_PM = datetime(2026, 12, 25, 22, tzinfo=timezone.utc).timestamp()


@pytest.fixture
def limited(db, monkeypatch):
    """A factory: the public site's limits over an empty `usage` table, with a clock of their own."""
    db.execute("TRUNCATE usage")

    def make(clock, per_day=100, per_visitor=100, credit=1.0):
        for name, value in {"QUESTIONS_PER_DAY": per_day, "QUESTIONS_PER_VISITOR": per_visitor, "CREDIT_USD": credit}.items():
            monkeypatch.setattr(config, f"API_{name}", value)
        return Limits(lambda: nullcontext(db), "key", lambda: clock[0])

    return make


def refused(limits, address) -> Refused:
    with pytest.raises(Refused) as caught:
        limits.take(address)
    return caught.value


@pytest.mark.roadmap("9.5")
def test_a_visitor_has_so_many_questions_a_minute(monkeypatch):
    monkeypatch.setattr(config, "API_RATE_PER_MINUTE", 2)
    clock = [TEN_PM]
    limits = Limits(connect=None, clock=lambda: clock[0])        # off the public site no database is asked
    limits.take("a"), limits.take("a")
    assert 0 < refused(limits, "a").seconds <= 61, "the third in a minute waits"
    limits.take("b")                                             # visitors are counted apart
    clock[0] += 61
    limits.take("a")


@pytest.mark.roadmap("9.5")
def test_a_visitor_and_the_site_have_so_many_questions_a_day(limited):
    clock = [TEN_PM]
    limits = limited(clock, per_day=3, per_visitor=2)
    limits.take("1.1.1.1"), limits.take("1.1.1.1")
    mine = refused(limits, "1.1.1.1")
    assert "your 2 questions" in str(mine) and mine.seconds == 2 * 3600 + 1, "until midnight UTC"
    limits.take("2.2.2.2")
    assert "3 questions a day" in str(refused(limits, "3.3.3.3")), "the site's own limit"
    another = Limits(limits.connect, "key", limits.clock)
    assert "3 questions a day" in str(refused(another, "3.3.3.3")), "a new instance counts on"
    clock[0] += 3 * 3600
    limits.take("1.1.1.1")


@pytest.mark.roadmap("9.5")
def test_the_credit_limit_never_counts_less_than_was_spent(limited, db):
    limits = limited([TEN_PM], credit=0.05)
    limits.take("1.1.1.1")(0.005)
    spent = lambda: db.execute("SELECT sum(cost_usd) FROM usage").fetchone()[0]
    assert spent() == pytest.approx(0.005), "what it cost, in place of what was held"
    limits.take("1.1.1.1")                                       # its reader left: its cost is never known
    assert spent() == pytest.approx(0.025)
    limits.take("2.2.2.2")
    assert "budget" in str(refused(limits, "3.3.3.3")), "0.045 is counted, and the next one could pass 0.05"


@pytest.mark.roadmap("9.5")
def test_no_address_is_stored_and_none_can_be_followed_from_day_to_day(limited, db):
    clock = [TEN_PM]
    limits = limited(clock)
    limits.take("203.0.113.7")
    clock[0] += 86_400
    limits.take("203.0.113.7")
    kept = db.execute("SELECT visitor FROM usage").fetchall()
    assert len(set(kept)) == 2 and "203.0.113.7" not in str(kept)


@pytest.mark.roadmap("9.5")
def test_the_site_counts_a_question_and_what_it_cost(client_for, limited, db):
    limited([0.0], per_day=2)
    provider, question = Staged(), "What were Apple's total net sales in fiscal 2025?"
    provider.usage |= {"model": config.GROQ_MODEL}
    client, counted = client_for(provider), lambda: db.execute("SELECT questions, cost_usd FROM usage").fetchone()
    done = ask(client, question=question)[-1]
    assert done["cost"] > 0 and counted() == (1, pytest.approx(done["cost"]))
    provider.by_stage["answer"] = ProviderError("the connection dropped")
    ask(client, question=question)
    assert counted() == (2, pytest.approx(done["cost"] + config.API_QUESTION_RESERVE_USD)), "it may still be billed"
    assert "2 questions a day" in client.post("/ask", json={"question": "Net sales?"}).json()["detail"]


# --- The deployed site --------------------------------------------------------------

@pytest.fixture
def site(tmp_path, monkeypatch, client_for):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<title>Azriel</title>")
    (tmp_path / "assets" / "index-1a2b.js").write_text("1")
    return client_for(WEB_DIR=str(tmp_path))


@pytest.mark.roadmap("9.4")
def test_the_site_serves_the_page_beside_the_api(site):
    page = site.get("/")
    assert page.status_code == 200 and "Azriel" in page.text and page.headers["cache-control"] == "no-cache"
    assert "immutable" in site.get("/assets/index-1a2b.js").headers["cache-control"]
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert len(site.get("/filings").json()["filings"]) == 2 and ask(site, question="Net sales?")[-1]["type"] == "done"
    assert site.get("/../../.env").status_code == site.get("/nothing").status_code == 404


@pytest.mark.roadmap("9.4")
def test_the_site_shows_no_docs(site):
    assert site.get("/docs").status_code == site.get("/openapi.json").status_code == 404


def test_without_its_database_the_service_says_so():
    @contextmanager
    def down():
        raise psycopg.OperationalError("connection to postgresql://me:secret@host failed")
        yield

    with TestClient(api_app.create_app(start=lambda: Services(down, Staged()))) as client:
        answer = client.get("/filings")
    assert answer.status_code == 503 and "secret" not in answer.text


# --- The other endpoints ------------------------------------------------------------

def test_only_the_list_of_filings_wakes_the_database_and_once(db):
    lent = []
    with TestClient(api_app.create_app(start=lambda: Services(lambda: lent.append(1) or nullcontext(db), Staged()))) as client:
        assert client.get("/health").json() == {"status": "ok"} and lent == []
        assert client.get("/filings").json() == client.get("/filings").json() and lent == [1]


def test_filings_lists_what_is_stored(client_for):
    filings = client_for().get("/filings").json()["filings"]
    assert [(f["ticker"], f["form"], f["fiscal_year"], f["fiscal_period"]) for f in filings] == [
        ("AAPL", "10-K", 2025, "FY"), ("MSFT", "10-K", 2025, "FY")]
    assert filings[0]["filed"] == "2025-10-31" and filings[0]["period_end"] == "2025-09-27"

