"""The FastAPI service (ROADMAP 2.5).

Done when: API tests pass and /ask streams locally. These run the real app
and the real pipeline against two small made-up filings in a throwaway schema
on the Neon test branch, with a stand-in answer model and embedder: the event
stream, filters, failures, the guards (size, validation, rate limit, CORS),
the other endpoints, and the keyword index's disk cache. Streaming against the
real data and Groq is checked by hand (NEO.md).
"""

import copy
import hashlib
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import app as api_app
from api.limits import RateLimiter
from api.services import Services, lend
from backend.providers.base import Provider, ProviderError
from db import ingest
from db.keyword import KeywordIndex, fingerprint
from utils import config

pytestmark = pytest.mark.roadmap("2.5")

# The stand-in's answer, as a model in strict mode would send it (3.3).
ANSWER = {"claims": [{"text": "Total net sales were $478.8 billion.", "citations": [1]},
                     {"text": "Services grew.", "citations": [1, 2]}],
          "declined": False, "decline_reason": None}
ANSWER_TEXT = "Total net sales were $478.8 billion. [1] Services grew. [1, 2]"
# Both companies, so the facet filter (4.3) searches both made-up filings and the
# answer's two citations have two excerpts to point at. (Until 4.5 the whole
# index was sent, being under 4,000 words, and the filter was never reached.)
FACETS = {"periods": [{"ticker": "AAPL", "fiscal_year": 2025, "fiscal_period": "FY"},
                      {"ticker": "MSFT", "fiscal_year": 2025, "fiscal_period": "FY"}], "metric": "total net sales"}


def fake_embed(texts, **_):
    out = np.zeros((len(texts), config.EMBED_DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        rng = np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))
        v = rng.normal(size=config.EMBED_DIM).astype(np.float32)
        out[i] = v / np.linalg.norm(v)
    return out


class FakeProvider(Provider):
    """Classifies everything as a filing question and gives a fixed answer."""

    name = "fake"

    def __init__(self, fail_answer=None):
        self.fail_answer, self.prompts = fail_answer, []

    def for_stage(self, stage):
        staged = copy.copy(self)
        staged.stage = stage
        return staged

    def stream(self, system, prompt):
        self.prompts.append((self.stage, prompt))
        self._report_usage({"model": "fake", "prompt_tokens": 10, "cached_tokens": 0,
                            "completion_tokens": 5, "reasoning_tokens": 0})
        if self.stage == "answer":
            if self.fail_answer:
                yield '{"claims": ['
                raise self.fail_answer
            yield json.dumps(ANSWER)
        elif self.stage == "rewrite":
            yield '{"question": "What were Apple\'s net sales in fiscal 2024?"}'
        elif self.stage == "facets":
            yield json.dumps(FACETS)
        elif self.stage == "check":
            yield json.dumps({"checks": [{"claim": 1, "verdict": "supported", "reason": ""},
                                         {"claim": 2, "verdict": "unsupported", "reason": "it says nothing of services"}]})
        else:
            yield '{"intent": "document_query", "requires_retrieval": true}'

    def check_ready(self):
        return None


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
def client_for(db, monkeypatch, tmp_path):
    """A factory: a TestClient over the real app, with the given provider."""
    monkeypatch.setattr("ingestion.embedder.embed", fake_embed)
    monkeypatch.setattr(config, "KEYWORD_CACHE_DIR", tmp_path / "keyword_cache")
    clients = []

    def make(provider=None, **settings):
        for name, value in settings.items():
            monkeypatch.setattr(config, name, value)
        services = Services(lambda: lend(db), provider or FakeProvider())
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
    assert route["facets"] == FACETS, "what the question asks about, for the debug panel"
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
    provider = FakeProvider()
    ask(client_for(provider), question="And the year before?",
        history=[{"question": "What were Apple's net sales in fiscal 2025?", "answer": "$478.8 billion."}])
    rewrite_prompts = [p for stage, p in provider.prompts if stage == "rewrite"]
    assert rewrite_prompts and "Apple's net sales in fiscal 2025" in rewrite_prompts[0]


def test_a_failing_answer_ends_with_an_error_not_done(client_for):
    events = ask(client_for(FakeProvider(fail_answer=ProviderError("Groq is rate limited; try in 20s"))),
                 question="What were Apple's total net sales?")
    assert events[-1] == {"type": "error", "message": "Groq is rate limited; try in 20s"}
    assert "done" not in [e["type"] for e in events]


def test_an_unexpected_failure_says_little_and_logs_the_rest(client_for):
    events = ask(client_for(FakeProvider(fail_answer=KeyError("internal detail"))), question="Net sales?")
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


def test_the_rate_limit_answers_429_with_retry_after(client_for):
    client = client_for(API_RATE_PER_MINUTE=2)
    for _ in range(2):
        ask(client, question="Net sales?")
    refused = client.post("/ask", json={"question": "Net sales?"})
    assert refused.status_code == 429 and 1 <= int(refused.headers["retry-after"]) <= 60


def test_cors_allows_only_the_configured_origins(client_for):
    client = client_for(API_ALLOWED_ORIGINS=["http://localhost:5173"])
    preflight = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    ok = client.options("/ask", headers={"Origin": "http://localhost:5173", **preflight})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    other = client.options("/ask", headers={"Origin": "https://evil.example", **preflight})
    assert "access-control-allow-origin" not in other.headers


def test_limiter_windows():
    now = [1_000_000.0]
    limiter = RateLimiter(per_minute=2, per_day=3, clock=lambda: now[0])
    assert limiter.check("a") is None and limiter.check("a") is None
    assert 0 < limiter.check("a") <= 60, "third in a minute waits"
    assert limiter.check("b") is None, "visitors are counted apart"
    now[0] += 61
    assert limiter.check("a") is None
    now[0] += 61
    assert limiter.check("a") > 60, "the fourth of the day waits for tomorrow"
    now[0] += 86_400
    assert limiter.check("a") is None


# --- The other endpoints ------------------------------------------------------------

def test_health_does_not_touch_the_database_unless_asked(client_for, db):
    lent = []
    services = Services(lambda: lent.append(1) or lend(db), FakeProvider(), keyword=KeywordIndex([], []))
    with TestClient(api_app.create_app(start=lambda: services)) as client:
        assert client.get("/health").json() == {"status": "ok"} and lent == []
        deep = client.get("/health", params={"deep": 1}).json()
        assert deep["database"] == "ok" and deep["chunks"] > 0 and lent == [1]


def test_filings_lists_what_is_stored(client_for):
    filings = client_for().get("/filings").json()["filings"]
    assert [(f["ticker"], f["form"], f["fiscal_year"], f["fiscal_period"]) for f in filings] == [
        ("AAPL", "10-K", 2025, "FY"), ("MSFT", "10-K", 2025, "FY")]
    assert filings[0]["filed"] == "2025-10-31" and filings[0]["period_end"] == "2025-09-27"


# --- The keyword index's disk cache -------------------------------------------------

def test_the_keyword_cache_is_reused_until_the_chunks_change(db, tmp_path):
    built, from_cache = KeywordIndex.cached(db, cache_dir=tmp_path)
    assert not from_cache and len(list(tmp_path.glob("*.npz"))) == 1
    again, from_cache = KeywordIndex.cached(db, cache_dir=tmp_path)
    assert from_cache
    ids = [i for (i,) in db.execute("SELECT id FROM chunks ORDER BY id").fetchall()]
    for query in ["total net sales", "Greater China", "nothing here", ""]:
        assert np.array_equal(again.scores(query, ids), built.scores(query, ids)), "the cache is the same index"

    before = fingerprint(db)
    add_extra_filing(db)
    try:
        assert fingerprint(db) != before
        rebuilt, from_cache = KeywordIndex.cached(db, cache_dir=tmp_path)
        assert not from_cache and len(rebuilt) == len(ids) + 1
    finally:
        remove_extra_filing(db)


def test_the_service_rebuilds_the_index_when_the_chunks_change(db, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "KEYWORD_CACHE_DIR", tmp_path)
    now = [0.0]
    services = Services(lambda: lend(db), FakeProvider(), clock=lambda: now[0])
    first = services.keyword_index(db)
    now[0] += config.API_KEYWORD_RECHECK_SECONDS - 1
    assert services.keyword_index(db) is first, "not rechecked before it is due"
    now[0] += 2
    assert services.keyword_index(db) is first, "rechecked, unchanged: kept"
    add_extra_filing(db)
    try:
        now[0] += config.API_KEYWORD_RECHECK_SECONDS
        assert len(services.keyword_index(db)) == len(first) + 1, "rebuilt with the new chunk"
    finally:
        remove_extra_filing(db)


EXTRA = "0000000001-25-000001"


def add_extra_filing(db):
    """One more filing with one chunk: what an ingest or the refresh would add."""
    db.execute("INSERT INTO filings (accession, cik, ticker, company, form, fiscal_year, fiscal_period, filed,"
               " primary_document, sha256, embed_model) VALUES (%s, '0000000001', 'ZZZ', 'Z', '10-K', 2025, 'FY',"
               " '2025-01-01', 'z.htm', %s, %s)", (EXTRA, "d" * 64, config.EMBED_MODEL))
    db.execute("INSERT INTO chunks (chunk_id, accession, ticker, cik, form, fiscal_year, fiscal_period, start_char,"
               " end_char, start_word, end_word, words, text, embedding) VALUES ('z1', %s, 'ZZZ', '0000000001',"
               " '10-K', 2025, 'FY', 0, 5, 0, 1, 1, 'zebra', %s)", (EXTRA, fake_embed(["z"])[0]))


def remove_extra_filing(db):
    db.execute("DELETE FROM filings WHERE accession = %s", (EXTRA,))
