"""Stand-ins for the model and the index, shared by the tests."""

import copy
import json

import numpy as np

from backend.providers.base import Provider, validate_reply

INTENT = '{"intent": "document_query", "requires_retrieval": true}'
NO_FACETS = '{"periods": [], "metric": null}'


def answer_reply(text: str, *citations: int) -> str:
    """A structured answer of one claim, as a model in strict mode would send it."""
    return json.dumps({"claims": [{"text": text, "citations": list(citations)}],
                       "declined": False, "decline_reason": None})


def facets_reply(*periods: tuple, metric: str | None = None) -> str:
    return json.dumps({"periods": [{"ticker": t, "fiscal_year": y, "fiscal_period": p} for t, y, p in periods],
                       "metric": metric})


class FakeProvider(Provider):
    """Replies in turn, raising a reply that is an exception. Keeps every (system, prompt) and its stage."""

    def __init__(self, *replies, raises: Exception | None = None, usage: dict | None = None):
        self.replies, self.raises, self.usage = list(replies), raises, usage
        self.prompts, self.stages = [], []          # shared with the staged and metered copies

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def for_stage(self, stage):
        staged = copy.copy(self)
        staged.stage = stage
        return staged

    def reply(self):
        return self.raises or (self.replies.pop(0) if self.replies else "")

    def complete_structured(self, system, prompt, schema, sources=None):
        self.prompts.append((system, prompt))
        self.stages.append(self.stage)
        if self.usage:
            self._report_usage(self.usage)
        reply = self.reply()
        if isinstance(reply, Exception):
            raise reply
        return validate_reply(schema, reply, sources)


class TinyStore:
    """A few chunks in memory, ranked by inner product, with the store interface the pipeline uses."""

    narrowed = False

    def __init__(self, chunks, vectors):
        self.chunks, self.vectors = chunks, vectors

    def __len__(self):
        return len(self.chunks)

    @property
    def sources(self):
        return list(dict.fromkeys(c.source for c in self.chunks))

    def search(self, query_vector, k, query=None, min_similarity=None, filters=None):
        scores = self.vectors @ np.asarray(query_vector, dtype="float32")
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in order
                if min_similarity is None or scores[i] >= min_similarity]


class FilingStore:
    """Finds the same hits for any question, and keeps the filters each search was given."""

    narrowed = False

    def __init__(self, *hits, filings=(), ends=None, sources=("AAPL 10-K FY2026",)):
        self.hits, self._filings, self.sources, self.searched = list(hits), list(filings), list(sources), []
        if ends is not None:
            self.period_ends = lambda: ends

    def __len__(self):
        return max(1, len(self.hits))

    def filings(self):
        return self._filings

    def search(self, query_vector, k, query=None, min_similarity=None, filters=None):
        self.searched.append(filters)
        return self.hits[:k]
