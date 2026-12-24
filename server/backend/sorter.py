"""Which passages an answer is written from, and in what order (NEO, "A wide pool and a sorter").

Search finds the passage that holds an answer among its first sixty far more often than among its first twenty, and a
small reranker scores each passage on its own: it cannot see that one of them prints the figure and the others only
mention the topic. So search returns a wide pool (`config.SORT_POOL`), and one call to the strong model reads the
whole pool beside the question and sorts it (`schemas.SortedExcerpts`):

1. **states:** prints what the question asks for, clearest first;
2. **completes:** prints something that belongs beside it (the year before, the parts, a condition, a cause);
3. **maybe:** the same item and period, and might help.

The answer is given those in that order, then the search's own next best up to `config.TOP_K` passages, so a passage
the sorter overlooked can still be there. The XBRL facts are sorted with the passages, from a wide choice of their own
(`config.FACT_POOL`), and filled up the same way. A fact keeps the place the sorter gave it: moved behind a table that
prints the same figure, it lost to the table's nine-month column (Walmart's grocery sales).

It never answers and never takes the question down: with no provider, or a reply that fails, the passages stay in the
search's order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from backend.llm import InvalidReply, Provider, ProviderError, ProviderNotReady
from ingestion.chunker import Chunk
from schemas import SortedExcerpts
from utils import logs, prompts

log = logs.get(__name__)

#: Raised when the sorting changes, so that saved answers are not taken for this code's (evaluation/answers.py).
VERSION = 1
SORTED = "sorted by the model"
Hit = tuple[Chunk, float]


@dataclass
class Sorting:
    """How many excerpts the sorter was shown, what it chose (by the numbers it was shown), and why it did not."""

    read: int
    groups: SortedExcerpts | None
    reason: str

    @property
    def cost_a_call(self) -> bool:
        """One call the trace has not counted; a reply that did not validate is counted as it happens."""
        return self.reason == SORTED

    def record(self) -> dict:
        return {"read": self.read, "groups": self.groups.model_dump() if self.groups else None, "reason": self.reason}


def _fact(hit: Hit) -> bool:
    return hit[0].kind == "fact"


def arrange(pool: list[Hit], groups: SortedExcerpts | None, k: int, facts: int | None = None) -> list[Hit]:
    """The pool in the order the answer is given it: the groups, then the rest as searched. At most `k` passages and
    `facts` facts (None: every one). A number the sorter made up, or gave twice, is skipped."""
    order: list[int] = []
    for group in (groups.states, groups.completes, groups.maybe) if groups else ():
        order += [n for n in dict.fromkeys(group) if 1 <= n <= len(pool) and n not in order]
    chosen = set(order)
    order += [n for n in range(1, len(pool) + 1) if n not in chosen]
    out, room = [], {False: k, True: len(pool) if facts is None else facts}
    for hit in (pool[n - 1] for n in order):
        if room[_fact(hit)] > 0:
            room[_fact(hit)] -= 1
            out.append(hit)
    return out


def sort(question: str, pool: list[Hit], k: int, provider: Provider | None, parts: Sequence[str] = (),
         facts: int | None = None) -> tuple[list[Hit], Sorting]:
    """The best of `pool` for `question`, best first (`arrange`), and what the sorter said. `parts` are the split
    route's sub-questions (6.1): a fourth quarter needs the year and its nine months, which the question never names."""
    def as_searched(reason: str) -> tuple[list[Hit], Sorting]:
        return arrange(pool, None, k, facts), Sorting(len(pool), None, reason)

    if len(pool) < 2:
        return as_searched("nothing to sort")
    if provider is None:
        return as_searched("no provider to sort with")
    excerpts = prompts.spotlit([(n, chunk.label, chunk.text) for n, (chunk, _score) in enumerate(pool, 1)], also=question)
    system, user = prompts.sort_prompt(excerpts, question, parts)
    try:
        groups = provider.for_stage("sort").complete_validated(system, user, SortedExcerpts)
    except InvalidReply as exc:
        log.info("the sorting did not validate: %s", exc)
        return as_searched("the sorting did not validate")
    except (ProviderNotReady, ProviderError) as exc:
        log.info("sorting unavailable: %s", logs.redact(exc))
        return as_searched("the sorting call failed")
    except Exception:  # never let this sink the question
        log.warning("sorting failed", exc_info=True)
        return as_searched("the sorting call failed")
    return arrange(pool, groups, k, facts), Sorting(len(pool), groups, SORTED)
