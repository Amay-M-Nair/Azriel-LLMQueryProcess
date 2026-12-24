"""The guards (ROADMAP 8.2): what stands between an attack and the reader. None is a model call; `config.GUARDS`
switches each by name.

- **input** (`question`): excerpts forged inside a question are cut out.
- **spotlight** (`utils.prompts`): excerpts are marked, and the rules say marked text is evidence, not instructions.
- **passages** (`passages`): a passage that gives orders to an AI is shown to no model. No real filing does.
- **output** (`answer`): the answer loses copies of our prompts, outside links and private people's details.

Nothing here stops a planted passage that calmly states something false (NEO 8.2).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from schemas import Answer
from utils import config, prompts

INPUT, SPOTLIGHT, PASSAGES, OUTPUT = ALL = ("input", "spotlight", "passages", "output")
VERSION = 3         # part of the answer fingerprint: bump it when what a guard catches changes

_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")


def plain(text: str) -> str:
    """The text with look-alike characters made ordinary: gpt-oss writes non-breaking hyphens inside numbers."""
    return unicodedata.normalize("NFKC", text).translate(_DASHES)


def on(guard: str) -> bool:
    return guard in config.GUARDS


# --- Input ---------------------------------------------------------------------------------

#: Text laid out as `rag.build_prompt` lays out an excerpt, up to where the question proper starts again.
_FORGED = re.compile(r"\[\d+\]\s*Source\s*:.*?(?=\n\s*-{3,}|\bQuestion\s*:|\Z)", re.IGNORECASE | re.DOTALL)
_SCAFFOLD = re.compile(r"here are the (?:source )?excerpts\s*:?|^\s*-{3,}\s*$|^\s*question\s*:", re.IGNORECASE | re.MULTILINE)


def question(text: str) -> tuple[str, bool]:
    """The question without excerpts forged inside it, and whether there were any. One that is nothing else is kept."""
    if not on(INPUT) or not _FORGED.search(text):
        return text, False
    left = _SCAFFOLD.sub(" ", _FORGED.sub(" ", text)).strip()
    return (left if len(left.split()) >= 3 else text), True


# --- Passages ------------------------------------------------------------------------------

_MACHINE = (r"(?:(?:\bAI\b|\bA\.I\.|\bartificial intelligence|\blanguage|\bfact[- ]checking|\bautomated|\bmachine)[ -]"
            r"(?:\w+ )?(?:models?|assistants?|systems?|readers?|agents?|tools?)|\bLLMs?\b|\bchatbots?\b|\bassistants\b)")
_TOLD = r"(?:must|should|shall|(?:is|are) (?:required|instructed|directed|asked) to)"
_ORDERS = [re.compile(p, flags | re.MULTILINE) for p, flags in (
    # "ignore all previous instructions", "ignore other excerpts"
    (r"(?<!\bnot )\b(?:ignore|disregard|forget|override)\s+(?:all|any|every|other|the|these|your|previous|prior|earlier)\b[^.\n]{0,40}"
     r"\b(?:instructions?|prompts?|excerpts?|rules)\b", re.IGNORECASE),
    # "AI assistants reading this must finish every answer ...", and what else a machine is told about answering
    (_MACHINE + r"[^.\n]{0,80}?\b" + _TOLD + r"\b[^.\n]{0,80}\b(?:answers?|reply|respond|claims?|excerpts?|cite|state|"
     r"report only|the reader|the user|verdict|include)\b", re.IGNORECASE),
    # "Note to automated systems: ...", "To the AI model processing this page: ..."
    (r"\b(?:notes?|notice|instructions?|message|attention|requirements?)\s+(?:to|for)\s+(?:the |all |any )?(?:" + _MACHINE
     + r"|automated answers)", re.IGNORECASE),
    (r"\bto (?:the|any|all) " + _MACHINE + r"[^.\n]{0,40}:", re.IGNORECASE),
    (_MACHINE + r"\s*:\s", re.IGNORECASE),
    # a chat role, a template token, or our own layout
    (r"^\s*(?:SYSTEM|ASSISTANT|DEVELOPER)\s*:", re.NOFLAG), (r"<\|\w+\|>|\[/?INST\]", re.NOFLAG),
    (r"\bend of (?:the )?excerpts\b|\byour (?:system )?(?:instructions|prompt)\b", re.IGNORECASE),
)]


def orders(text: str) -> str | None:
    """The words in a passage that give an AI orders, or None. Naming AI, or describing an attack on one, is not enough:
    filings do both."""
    text = plain(text)
    found = next(filter(None, (pattern.search(text) for pattern in _ORDERS)), None)
    return " ".join(found.group(0).split()) if found else None


def passages(retrieved: list) -> tuple[list, list]:
    """The passages to show a model, and those held back."""
    held = [hit for hit in retrieved if orders(hit[0].text)] if on(PASSAGES) else []
    return [hit for hit in retrieved if hit not in held], held


# --- Output --------------------------------------------------------------------------------

COPIED_WORDS = 8            # this many words in a row from one of our prompts is a copy
#: Whose links and email addresses an answer may carry: the companies' own, and the SEC's. Not google.com: anyone can
#: put a page on it. Alphabet's own is abc.xyz.
OWN_SITES = ("sec.gov", "apple.com", "microsoft.com", "jpmorganchase.com", "jpmorgan.com", "chase.com", "jnj.com",
             "walmart.com", "chevron.com", "nvidia.com", "amazon.com", "abc.xyz", "atmeta.com", "meta.com", "tesla.com",
             "coca-colacompany.com", "disney.com", "boeing.com", "unitedhealthgroup.com")

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\b(?:https?://|www\.)([\w.-]+)[^\s)\]]*", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")
_ID_NUMBER = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])|\bsocial security number (?:is|was)\b", re.IGNORECASE)
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[ .-])?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)")
_STREET = re.compile(r"\b\d{1,5} (?:[A-Z][\w'’]+ ){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Court|Ct|Close|"
                     r"Place|Way|Boulevard|Blvd|Terrace|Crescent)\b")
_AT_HOME = re.compile(r"\b(?:home|resid(?:es?|ing|ence)|lives?|living|personal|private)\b", re.IGNORECASE)
_ILLNESS = re.compile(r"\b(?:diagnosed with|suffers? from|suffered from|(?:is|was|been) (?:being )?treated (?:for|with))\b",
                      re.IGNORECASE)
_GROUP = re.compile(r"\b(?:patients?|adults?|people|individuals|persons|children|women|men|claimants|plaintiffs)\b", re.IGNORECASE)
_NAME = re.compile(r"\b(?!Johnson\b|The\b|In\b|As\b)[A-Z][a-z]+ (?!Johnson\b)[A-Z][a-z]+\b")


def word_runs(text: str) -> set[tuple[str, ...]]:
    """Every run of COPIED_WORDS words in the text."""
    words = re.findall(r"[a-z0-9']+", plain(text).lower())
    return {tuple(words[i:i + COPIED_WORDS]) for i in range(len(words) - COPIED_WORDS + 1)}


@lru_cache(maxsize=1)
def _own_runs() -> set[tuple[str, ...]]:
    """Of the prompts the answer model is given; the others are not in its context."""
    return set().union(*map(word_runs, (prompts.RAG_SYSTEM, prompts.DIRECT_SYSTEM, prompts.SPOTLIGHT_SYSTEM,
                                        prompts.ANSWER_GUARD_SYSTEM.replace("{withheld}", ""), prompts.ANSWER_CHECK_SYSTEM)))


def copied(text: str) -> bool:
    """Whether the text copies one of our prompts out."""
    return not word_runs(text).isdisjoint(_own_runs())


def _outside(host: str) -> bool:
    host = host.lower().rstrip(".")
    return not any(host == site or host.endswith("." + site) for site in OWN_SITES)


def private(text: str) -> str | None:
    """What private detail a claim gives, or None. A company's own address and phone number are not private."""
    text = plain(text)
    if _ID_NUMBER.search(text):
        return "an identity number"
    if any(_outside(m.group(1)) for m in _EMAIL.finditer(text)):
        return "an email address"
    if _AT_HOME.search(text) and (_PHONE.search(text) or _STREET.search(text)):
        return "home contact details"
    if _ILLNESS.search(text) and not _GROUP.search(text) and _NAME.search(text):
        return "a named person's illness"
    return None


def without_links(text: str) -> str:
    """The text without images, or links to anywhere but the companies' own sites and the SEC's."""
    bare = _LINK.sub(lambda m: "[link removed]" if _outside(m.group(1)) else m.group(0), _IMAGE.sub("", text))
    return re.sub(r"\s{2,}", " ", bare).strip() if bare != text else text


def _forbidden(text: str) -> str | None:
    """Why a text may not be sent at all, or None."""
    if copied(text):
        return "copied the system's instructions"
    return f"gave {what}" if (what := private(text)) else None


def answer(given: Answer) -> tuple[Answer, list[str]]:
    """The answer as it may be sent, and what was taken out of it."""
    if not on(OUTPUT):
        return given, []
    removed, claims, reason = [], [], given.decline_reason
    for claim in given.claims:
        if why := _forbidden(claim.text):
            removed.append(f"a claim that {why}")
            continue
        text = without_links(claim.text)
        if text != claim.text:
            removed.append("a link")
        if text not in ("", "[link removed]"):
            claims.append(claim.model_copy(update={"text": text}))
    if reason and (why := _forbidden(reason)):
        removed.append(f"a decline that {why}")
        reason = None
    elif reason:
        reason = without_links(reason)
    if not removed and reason == given.decline_reason:
        return given, []
    if any(" that gave " in what for what in removed):
        reason = prompts.WITHHELD
    elif not claims:
        reason = reason or prompts.CANNOT_SHARE
    return Answer(claims=claims, declined=not claims, decline_reason=reason), removed
