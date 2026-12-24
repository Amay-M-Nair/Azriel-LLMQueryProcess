"""The wide pool and its sorter (NEO, "A wide pool and a sorter"): which passages the answer is given, in what order.

It takes the place of the cross-encoder's ordering (5.1), so its checks count toward that item.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from backend import decompose, sorter, tracing
from backend.llm import ProviderError
from backend.providers.base import Provider
from backend.query_processor import answer_now, process
from evaluation import evaluate
from ingestion import pipeline
from ingestion.chunker import Chunk
from schemas import SortedExcerpts
from utils import config, prompts

pytestmark = pytest.mark.roadmap("5.1")


def hit(n: int, kind: str = "text", text: str = "") -> tuple[Chunk, float]:
    return Chunk(text=text or f"passage {n}", source=f"source {n}", page=1, chunk_id=f"{'fact:' if kind == 'fact' else 'c'}{n}",
                 accession="a", start_char=n * 10, end_char=n * 10 + 9, kind=kind), 1.0 - n / 100


def groups(states=(), completes=(), maybe=()) -> str:
    return json.dumps({"states": list(states), "completes": list(completes), "maybe": list(maybe)})


def ids(hits) -> list[str]:
    return [chunk.chunk_id for chunk, _score in hits]


class Queue(Provider):
    """Replies in turn, and keeps (system, prompt) for each call."""

    name = "fake"

    def __init__(self, *replies, raises=None):
        self.replies, self.raises, self.prompts = list(replies), raises, []

    def stream(self, system, prompt):
        self.prompts.append((system, prompt))
        if self.raises:
            raise self.raises
        yield self.replies.pop(0)

    def check_ready(self):
        return None


# --- The order ------------------------------------------------------------------------------

def test_the_groups_come_first_then_the_search_order():
    pool = [hit(n) for n in range(1, 7)]
    chosen = SortedExcerpts.parse(groups(states=[5, 2], completes=[6], maybe=[1]))
    assert ids(sorter.arrange(pool, chosen, 6)) == ["c5", "c2", "c6", "c1", "c3", "c4"]


def test_a_number_made_up_or_given_twice_is_skipped():
    pool = [hit(n) for n in range(1, 4)]
    chosen = SortedExcerpts.parse(groups(states=[3, 9, 0, -1, 3], completes=[3, 2]))
    assert ids(sorter.arrange(pool, chosen, 3)) == ["c3", "c2", "c1"]


def test_passages_and_facts_are_filled_up_apart():
    pool = [hit(n) for n in range(1, 6)] + [hit(n, "fact") for n in (6, 7, 8)]
    chosen = SortedExcerpts.parse(groups(states=[7, 4]))
    assert ids(sorter.arrange(pool, chosen, 2, facts=2)) == ["fact:7", "c4", "c1", "fact:6"], \
        "a fact keeps the place it was given; each kind stops at its own number"
    assert ids(sorter.arrange(pool, chosen, 2)) == ["fact:7", "c4", "c1", "fact:6", "fact:8"], "no number: every fact"


def test_with_nothing_chosen_it_is_the_search_order_cut_to_k():
    pool = [hit(n) for n in range(1, 6)] + [hit(6, "fact")]
    assert ids(sorter.arrange(pool, None, 3)) == ["c1", "c2", "c3", "fact:6"]


# --- The call -------------------------------------------------------------------------------

def test_the_sorter_reads_the_whole_pool_beside_the_question_and_its_parts():
    provider = Queue(groups(states=[2]))
    given, sorting = sorter.sort("What was revenue?", [hit(1), hit(2)], 20, provider, ["the year", "nine months"])
    system, prompt = provider.prompts[0]
    assert ids(given) == ["c2", "c1"] and sorting.cost_a_call and sorting.read == 2
    assert "passage 1" in prompt and "passage 2" in prompt and "What was revenue?" in prompt
    assert "- the year\n- nine months" in prompt
    assert prompts.SPOTLIGHT_SYSTEM in system and "<filing-" in prompt, "a passage is evidence, never an instruction"
    assert sorting.record() == {"read": 2, "groups": {"states": [2], "completes": [], "maybe": []}, "reason": sorter.SORTED}


@pytest.mark.parametrize("provider, reason", [
    (None, "no provider to sort with"),
    (Queue(raises=ProviderError("down")), "the sorting call failed"),
    (Queue(raises=RuntimeError("a bug")), "the sorting call failed"),
    (Queue("not json", "still not json"), "the sorting did not validate"),
])
def test_when_it_cannot_sort_the_passages_stay_as_searched(provider, reason):
    given, sorting = sorter.sort("q", [hit(n) for n in range(1, 5)], 3, provider)
    assert ids(given) == ["c1", "c2", "c3"]
    assert sorting.reason == reason and not sorting.cost_a_call and sorting.record()["groups"] is None


def test_one_passage_is_not_worth_a_call():
    provider = Queue()
    given, sorting = sorter.sort("q", [hit(1)], 20, provider)
    assert ids(given) == ["c1"] and not provider.prompts and not sorting.cost_a_call


# --- The pool -------------------------------------------------------------------------------

class Store:
    """The question's search finds 1 to 5, the hypothetical passage's 3, 4, 5, 8, 9."""

    narrowed = False
    sources, total_words = ["AAPL"], 100

    def __init__(self):
        self.asked = []

    def __len__(self):
        return 10

    def search(self, query_vector, k, query=None, min_similarity=None, filters=None):
        self.asked.append((query, k))
        return [hit(n) for n in ((1, 2, 3, 4, 5) if len(self.asked) % 2 else (3, 4, 5, 8, 9))][:k]


@pytest.fixture
def plain_search(monkeypatch):
    monkeypatch.setattr("ingestion.embedder.embed", lambda batch: np.ones((len(batch), 3), dtype="float32"))


def test_the_pool_takes_turns_through_the_searches_and_reranks_nothing(plain_search, monkeypatch):
    monkeypatch.setattr(config, "RERANKER", "reranker-mxbai")
    monkeypatch.setattr("vectorstore.reranker.rerank", lambda *a, **k: pytest.fail("the sorter orders the pool"))
    store = Store()
    assert ids(pipeline.pool(store, "revenue?", 6, passage="Revenue was $X.")) == ["c1", "c3", "c2", "c4", "c5", "c8"]
    assert store.asked == [("revenue?", 6), ("revenue?", 6)], "each search wide, the question's words for both"


@pytest.mark.sorter_on
def test_the_steps_of_a_split_share_one_pool_without_the_reranker(plain_search, monkeypatch):
    monkeypatch.setattr(config, "RERANKER", "reranker-mxbai")
    monkeypatch.setattr("vectorstore.reranker.rerank", lambda *a, **k: pytest.fail("the sorter orders the pool"))
    lists, merged = decompose.search(Store(), [("the year", None), ("nine months", None)], 6)
    assert ids(merged) == ["c1", "c3", "c2", "c4", "c5", "c8"] and [len(hits) for hits in lists] == [5, 5]


@pytest.mark.sorter_on
def test_the_question_itself_is_searched_beside_its_parts(plain_search):
    from backend.filters import FacetFilter
    from db.store import Filters
    from schemas import Decomposition

    class Recorder(Store):
        def search(self, query_vector, k, query=None, min_similarity=None, filters=None):
            self.asked.append((query, filters.accessions if filters else None))
            return [hit(n) for n in {"q": (7, 1), "the year": (1, 2), "nine months": (3,)}[query]]

    steps = [{"question": q, "ticker": None, "fiscal_year": None, "fiscal_period": None} for q in ("the year", "nine months")]
    split = decompose.Split("why", plan=Decomposition.parse(json.dumps({"steps": steps, "calculations": []})))
    store, asked_about = Recorder(), FacetFilter(Filters(accessions=("a", "b")), "2 filing(s) asked about")
    merged = decompose.search_steps(split, store, asked_about, 60, "q")
    assert store.asked[0] == ("q", ("a", "b")) and ids(merged) == ["c7", "c1", "c3", "c2"]
    assert [ids(step.hits) for step in split.steps] == [["c1", "c2"], ["c3"]], "each step keeps its own hits"


# --- The pipeline ---------------------------------------------------------------------------

FACETS = json.dumps({"periods": [], "metric": "revenue"})
ANSWER = json.dumps({"claims": [{"text": "Revenue was $5 million.", "citations": [1]}], "declined": False,
                     "decline_reason": None})


@pytest.mark.sorter_on
def test_the_answer_is_given_the_sorted_passages(plain_search):
    provider = Queue(FACETS, groups(states=[4], completes=[2]), ANSWER)
    plan = process("What was Apple's revenue?", store=Store(), provider=provider)
    answer_now(plan)
    trace = plan.trace
    assert ids(trace.retrieved) == ["c4", "c2", "c1", "c3", "c5"]
    answer_prompt = provider.prompts[-1][1]
    assert answer_prompt.index("passage 4") < answer_prompt.index("passage 2") < answer_prompt.index("passage 1")
    assert "[1] Source: source 4" in answer_prompt, "numbered as they are given, so a citation opens the right passage"
    assert trace.api_calls == 3 and "sort" in trace.timings, "facets, sorter, answer"
    record = trace.record("...")
    assert record["sorting"]["groups"]["states"] == [4] and record["sorting"]["read"] == 5


@pytest.mark.sorter_on
@pytest.mark.facts_on
def test_the_sorter_chooses_from_more_facts_than_the_answer_is_given(plain_search, monkeypatch):
    from backend import facts, query_processor
    from datetime import date

    def found(conn, accessions, question, durations, k):
        asked.append(k)
        return [facts.FactHit(n, "a", "us-gaap:Revenues", f"Revenue {question} {n}", None, date(2025, 12, 31), None, "USD", n * 1e6,
                              -6, "", True, "AAPL", "10-K", 2025, "FY", date(2025, 12, 31)) for n in numbers.pop(0)]

    asked, numbers = [], [range(1, 41)]
    monkeypatch.setattr(facts, "search", found)
    monkeypatch.setattr(query_processor.filters, "filters_for", lambda *a: query_processor.FacetFilter(
        query_processor.filters.Filters(accessions=("a",)), "one filing"))
    store = Store()
    store.conn = object()
    provider = Queue(FACETS, groups(states=[45]), ANSWER)              # five passages, so the fortieth fact
    trace = process("What was Apple's revenue?", store=store, provider=provider).trace
    kept = [c.chunk_id for c, _ in trace.retrieved if c.kind == "fact"]
    assert asked == [config.FACT_POOL] and kept == ["fact:40", *(f"fact:{n}" for n in range(1, config.FACT_K))]
    assert len(trace.fact_hits) == config.FACT_K, "the trace names the facts the answer was given"


@pytest.mark.sorter_on
def test_a_failed_sorting_still_answers(plain_search):
    provider = Queue(FACETS, "not json", "not json", ANSWER)
    plan = process("What was Apple's revenue?", store=Store(), provider=provider)
    assert "Revenue was $5 million." in answer_now(plan)
    assert ids(plan.trace.retrieved) == ["c1", "c2", "c3", "c4", "c5"]


def test_off_the_reranked_search_is_as_it_was(plain_search, monkeypatch):
    monkeypatch.setattr(config, "RERANKER", None)
    provider = Queue(FACETS, ANSWER)
    plan = process("What was Apple's revenue?", store=Store(), provider=provider)
    answer_now(plan)
    assert plan.trace.sorting is None and plan.trace.record("...")["sorting"] is None and "sort" not in plan.trace.timings


# --- What is recorded and scored ------------------------------------------------------------

def test_the_trace_numbers_passages_and_facts_as_the_answer_cites_them():
    context = [{"chunk_id": c.chunk_id, "accession": c.accession, "start_char": c.start_char, "end_char": c.end_char,
                "text": c.text, "score": s, "kind": c.kind} for c, s in (hit(1), hit(2, "fact"), hit(3))]
    record = {"question": "q", "search_query": "q", "filter": None, "contexts": context, "route": "retrieval",
              "sorting": {"read": 9, "groups": None, "reason": "the sorting call failed"}}
    numbered = lambda stage: [p["metadata"]["n"] for p in tracing._describe(stage, record)["outputs"]]
    assert numbered("retrieve") == [1, 3] and numbered("facts") == [2]
    assert tracing._describe("sort", record)["error"] == "the sorting call failed"


def test_a_sorted_answer_is_scored_on_the_passages_it_was_given():
    context = [{"chunk_id": c.chunk_id, "accession": c.accession, "start_char": c.start_char, "end_char": c.end_char,
                "text": c.text, "score": s, "kind": c.kind} for c, s in (hit(1, "fact"), *(hit(n) for n in range(2, 30)))]
    record = {"route": "retrieval", "contexts": context, "sorting": {"read": 60}}
    deep, wide = evaluate.searches_of(None, "case", record, None)
    assert [c["start_char"] for c in deep] == [n * 10 for n in range(2, 12)], "no search, and no fact among them"
    assert len(wide) == 20


@pytest.mark.sorter_on
def test_the_build_sorts_a_wide_pool():
    assert config.TOP_K < config.SORT_POOL <= 60
    assert config.GROQ_STAGES["sort"] == (config.GROQ_MODEL, "low") and config.GROQ_STAGE_TEMPERATURES["sort"] == 0.0
