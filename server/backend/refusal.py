"""The refusal path (ROADMAP 5.4): "The filing does not say".

A filing question the filings do not answer is declined, never answered from
the model's own knowledge (D7 since 3.3). This module gives every decline the
same opening, so a reader can tell at a glance that the system looked and the
filings are silent, rather than that it failed:

- the answer model's `decline_reason` (declined, or the part a partial answer
  leaves open, rule 4 and 5 of `prompts.RAG_SYSTEM`) is reworded by `worded`;
- a filing search that finds nothing is declined with `NOTHING_FOUND`, with no
  answer call (it used to be answered unaided);
- a period outside the index is declined before searching (R3, `filters.outside_index`).

"Excerpts" is the model's word for what it was shown; the reader never sees
excerpts, so the reworded reason speaks of the filing.
"""

from __future__ import annotations

import re

from utils import prompts

OPENING = "The filing does not say"

#: Said when a filing search returns nothing that clears the similarity floor.
NOTHING_FOUND = f"{OPENING}: nothing in the filings searched matches the question."

#: "The excerpts do not give ...", "The filings do not say: ...", "Excerpt 3 does not
#: state ..." - the model's usual openings, replaced by OPENING with the rest kept.
_SAID_OTHERWISE = re.compile(
    r"^(?:the\s+)?(?:provided\s+|given\s+)?(?:excerpts?(?:\s+\d+)?|filings?|documents?|passages?|sources?)\s+"
    r"(?:do|does)\s+not\s+(?:say|give|provide|state|include|contain|cover|report|mention|disclose|specify|show)"
    r"(?:\s+(?:anything|any\s+information)\s+(?:about|on))?\b\s*(:?)\s*",
    re.IGNORECASE,
)


def worded(reason: str | None) -> str | None:
    """`reason` opening with OPENING: kept if it does, its opening replaced if it
    says the same in other words, otherwise OPENING and a colon before it."""
    if reason is None or not reason.strip():
        return reason
    reason = reason.strip()
    if reason.lower().startswith(OPENING.lower()) or reason.startswith((prompts.WITHHELD, prompts.CANNOT_SHARE)):   # 8.2
        return reason
    match = _SAID_OTHERWISE.match(reason)
    if match and reason[match.end():].strip():
        colon = ":" if match.group(1) else ""          # "...do not say: the index holds..." keeps its colon
        return f"{OPENING}{colon} {reason[match.end():].strip()}"
    return f"{OPENING}: {reason}"
