"""The refusal path (ROADMAP 5.4): every decline opens "The filing does not say", so a reader can tell that the system
looked and the filings are silent, not that it failed."""

from __future__ import annotations

import re

from utils import prompts

OPENING = "The filing does not say"

#: Said when a filing search returns nothing that clears the similarity floor.
NOTHING_FOUND = f"{OPENING}: nothing in the filings searched matches the question."

#: The model's usual openings ("The excerpts do not give ..."), replaced by OPENING.
_SAID_OTHERWISE = re.compile(
    r"^(?:the\s+)?(?:provided\s+|given\s+)?(?:excerpts?(?:\s+\d+)?|filings?|documents?|passages?|sources?)\s+"
    r"(?:do|does)\s+not\s+(?:say|give|provide|state|include|contain|cover|report|mention|disclose|specify|show)"
    r"(?:\s+(?:anything|any\s+information)\s+(?:about|on))?\b\s*(:?)\s*",
    re.IGNORECASE,
)


def worded(reason: str | None) -> str | None:
    """`reason` opening with OPENING: kept if it does, its opening replaced if it says the same in other words,
    otherwise OPENING and a colon before it."""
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
