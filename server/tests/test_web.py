"""The page (ROADMAP 9.1-9.3): it has what the plan asks for, and it reads what the service really sends. How it behaves is
tested beside it (web/src/api.test.ts), which GitHub runs with the build on every push; these need no Node.js."""

import json
import re
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from api.app import AskRequest, FilterChoice
from api.events import ask_events
from backend import verdict
from backend.providers.base import ProviderError
from evaluation import golden
from ingestion.chunker import Chunk
from tests.fakes import INTENT, NO_FACETS, FakeProvider, TinyStore, answer_reply
from utils import config

pytestmark = pytest.mark.verdict_on

WEB = config.REPO_ROOT / "web"


def page(path: str) -> str:
    return (WEB / "src" / path).read_text(encoding="utf-8")


def shape(name: str) -> str:
    """One of the page's types, as web/src/api.ts writes it."""
    return re.search(rf"^(?:export )?type {name} = \{{\n(.*?)^\}};", page("api.ts"), re.M | re.S).group(1)


def fields(name: str) -> set[str]:
    return set(re.findall(r"^  (\w+):", shape(name), re.M))


@pytest.fixture
def sent(plain_search) -> dict[str, dict]:
    """One of each event the service sends, by its type: from an answer, an empty question and a failure."""
    store = TinyStore([Chunk("Refunds are available within 30 days.", "refunds.pdf", 1, "chunk0")], np.ones((1, 3), "float32"))
    checked = json.dumps({"checks": [{"claim": 1, "verdict": "supported", "reason": ""}]})
    events = {}
    for question, replies in [("What is the refund window?", [INTENT, NO_FACETS, answer_reply("Within 30 days.", 1), checked]),
                              ("   ", []),
                              ("What is the refund window?", [INTENT, NO_FACETS, ProviderError("busy")])]:
        services = SimpleNamespace(connect=lambda: nullcontext(None), store=lambda conn, filters: store,
                                   provider=FakeProvider(*replies))
        for line in ask_events(question, [], None, services, settle=lambda cost: None):
            event = json.loads(line)
            events[event["type"]] = event
    return events


@pytest.mark.roadmap("9.1")
def test_a_react_app_reads_the_stream_and_filters_by_company_year_and_quarter(sent):
    package = json.loads((WEB / "package.json").read_text(encoding="utf-8"))
    assert {"react", "vite", "typescript"} <= package["dependencies"].keys() | package["devDependencies"].keys()

    read = set(re.findall(r'^    case "(\w+)":', page("api.ts"), re.M))
    assert read == set(sent), "the page has a case for every event the service sends, and no other"

    asked = re.search(r"JSON\.stringify\(\{ (.+?) \}\)", page("api.ts")).group(1).split(", ")
    assert set(asked) == set(AskRequest.model_fields) and fields("FilterChoice") == set(FilterChoice.model_fields)
    rows = re.findall(r'<Chips label="([^"]+)".*?chosen=\{filters\.(\w+)\}', page("components/FilterPanel.tsx"), re.S)
    assert rows == [("Company", "tickers"), ("Form", "forms"), ("Fiscal year", "fiscal_years"), ("Quarter", "fiscal_periods")]


@pytest.mark.roadmap("9.2")
def test_a_citation_opens_its_passage_or_table_and_the_badge_knows_every_verdict(sent):
    assert fields("Source") == set(sent["sources"]["items"][0])
    answer, card, badge = page("components/TurnView.tsx"), page("components/SourceCard.tsx"), page("components/Badge.tsx")
    assert "aria-expanded={on}" in answer and "<SourceCard" in answer, "a citation is a button that opens its source"
    assert re.search(r"isTable\(source\) \? <TableView .*? : <Passage ", card)

    assert fields("VerdictEvent") == set(sent["verdict"]) and fields("ClaimMark") == set(sent["verdict"]["claims"][0])
    marks = re.search(r"^  status: (.+);", shape("ClaimMark"), re.M).group(1)
    assert set(re.findall(r'"(\w+)"', marks)) == set(verdict.MARKS)
    assert set(re.findall(r'verdict === "([^"]+)"', badge)) == {verdict.ANSWER_SUPPORTED, verdict.ANSWER_PARTLY}
    assert {"Supported", "Partly unsupported", "Declined", "Not checked"} <= set(re.findall(r'label: "([^"]+)"', badge))
    assert "<Badge" in answer


@pytest.mark.roadmap("9.3")
def test_the_trace_shows_how_it_was_answered_and_every_question_type_has_one_sample(sent):
    assert fields("RouteEvent") == set(sent["route"]) and fields("DoneEvent") == set(sent["done"])
    shown = set(re.findall(r"<dt>(.+?)</dt>", page("components/TracePanel.tsx")))
    assert {"Intent", "Route", "Searched for", "Chunks", "Tokens", "Cost", "Timings"} <= shown
    assert "<TracePanel" in page("components/TurnView.tsx") and "SAMPLES.map" in page("components/SampleQuestions.tsx")

    samples = re.findall(r'\btype: "([^"]+)".*?\bquestion:\s*"([^"]+)"', page("samples.ts"), re.S)
    cases = golden.load()
    assert sorted(kind for kind, _question in samples) == sorted({case.type for case in cases})
    assert set(samples) <= {(case.type, case.question) for case in cases}, "each is one the evaluation measures"
