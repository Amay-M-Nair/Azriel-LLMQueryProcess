"""Is each claim one fact? (ROADMAP 7.1) A claim is **compound** when it states two different figures or runs to two
sentences. A rule on the text, not its meaning: "revenue rose and margins fell" passes."""

from __future__ import annotations

import re

from backend import numeric_check as nc
from schemas import Answer
from utils import numbers

_SENTENCE = re.compile(r"(?<=[a-z0-9)%])\.\s+(?=[A-Z])")


def compound(text: str) -> list[str]:
    """Why a claim is more than one fact ("figures", "sentences"); empty when it is one."""
    why = []
    distinct: list[nc.ClaimFigure] = []
    for f in nc.read_figures(text):
        if nc.checkable(f) and not any(numbers.same((f.value, f.places), (d.value, d.places)) for d in distinct):
            distinct.append(f)
    if len(distinct) > 1:
        why.append("figures")
    if len(_SENTENCE.split(text.strip())) > 1:
        why.append("sentences")
    return why


def answer_of(record: dict) -> Answer | None:
    """A cached record's answer, or None when it declined or holds none."""
    if record.get("declined") or not record.get("answer"):
        return None
    answer = Answer.model_validate(record["answer"])
    return answer if answer.claims else None


def scores(record: dict) -> dict[str, float | None]:
    """One answer's `claims` (how many) and `compound_claim_rate`; both None when it declined."""
    answer = answer_of(record)
    if answer is None:
        return {"claims": None, "compound_claim_rate": None}
    texts = [c.text for c in answer.claims]
    return {"claims": float(len(texts)), "compound_claim_rate": sum(bool(compound(t)) for t in texts) / len(texts)}
