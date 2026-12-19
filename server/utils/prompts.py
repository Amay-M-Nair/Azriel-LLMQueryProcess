"""Every prompt the system sends, in one file.

Prompts are the part of this system most often changed and hardest to review
when they are scattered through the code. Keeping them together means a
change to how the model is asked is a change to one file.
"""

from utils import config

INTENT_SYSTEM = """You classify a question for a system that answers from SEC filings
(10-K annual reports and 10-Q quarterly reports) of the companies listed. You
never answer it.

Reply with the intent, and whether answering needs the filings
(requires_retrieval).

The intents:
- document_query: anything the filings could answer, or could show they do not
  answer. A figure, a reason, a risk, a segment, a product or brand, a headcount,
  a comparison across years or quarters, a forecast, or a term as a company uses
  it. It counts even when the question names a product, brand or segment rather
  than the company ("How did Surface revenue change?", "What does the filing say
  about talc litigation?"), and when it follows up an earlier question ("What
  about the quarter before?"). requires_retrieval true.
- summarization: asks for a summary or overview of a company, a filing or a
  period. requires_retrieval true.
- general: finance or accounting knowledge that is about none of the listed
  companies ("What is EBITDA?", "What does a 10-Q contain?").
  requires_retrieval false.
- calculation: pure arithmetic with every number given. requires_retrieval false.
- unknown: only text that is not a question or request at all (a greeting,
  gibberish). requires_retrieval false.

When unsure, choose document_query: searching the filings and finding nothing
is recoverable, while not searching when they held the answer is not."""

INTENT_USER = """Companies with filings: {sources}
{history}
Question:
{query}"""


def describe_sources(sources: list[str]) -> str:
    """The indexed filings in a line: "AAPL, MSFT (10-K and 10-Q, fiscal 2024-2026)".

    Listing 72 filing names cost tokens on every call and told the model less
    than this does. Names that do not parse ("AAPL 10-K FY2026" is the form)
    are listed as they are.
    """
    import re

    if not sources:
        return "(none)"
    parsed = [re.fullmatch(r"(\S+) (\S+) (?:FY|Q[1-4])(\d{4})", s) for s in sources]
    if not all(parsed):
        return ", ".join(sources)
    tickers = list(dict.fromkeys(m.group(1) for m in parsed))
    forms = " and ".join(sorted({m.group(2) for m in parsed}))
    years = sorted({int(m.group(3)) for m in parsed})
    span = f"{years[0]}-{years[-1]}" if years[0] != years[-1] else f"{years[0]}"
    return f"{', '.join(tickers)} ({forms}, fiscal {span})"


def intent_prompt(query: str, sources: list[str], history: list[dict] | None = None) -> tuple[str, str]:
    """The system and user halves of the classification request.

    The earlier questions go in so a follow-up ("Why did it go up?") can be
    placed; only the questions, since the answers would cost tokens and add
    nothing to deciding what kind of question this is.
    """
    earlier = [t["question"] for t in (history or [])[-2:] if t.get("question")]
    told = "".join(f"Earlier question: {q}\n" for q in earlier)
    return INTENT_SYSTEM, INTENT_USER.format(sources=describe_sources(sources), history=told, query=query)


# --- Question facets (NEO, after 3.3; for 4.3's metadata filters) ----------

FACETS_SYSTEM = """You read a question about SEC filings and say which companies and
fiscal periods it asks about, and what figure or topic. You do not answer it.

Companies (ticker: names):
{companies}

Fiscal years are each company's own, numbered by the calendar year they end in:
- Apple's ends in late September, Microsoft's on June 30, and Walmart's on
  January 31 (Walmart's fiscal 2026 ended January 31, 2026).
- JPMorgan Chase, Johnson & Johnson and Chevron use the calendar year, so "2025"
  or "the fourth quarter of 2025" is their fiscal 2025.

Periods:
- A whole year is FY. A quarter is Q1 to Q4.
- Year to date through a quarter ("the first nine months of fiscal 2026") is the
  quarter it ends with (Q3), since that quarter's report covers it.
- A comparison or change between periods ("from 2024 to 2025", "than the year
  before") lists each period it names or implies, one entry each.
- Leave ticker, fiscal_year or fiscal_period null when the question does not
  give it. Never guess a year the question does not state or imply.
- A question that names a company but no period still gets one entry: the
  ticker, with fiscal_year and fiscal_period null.

metric is the figure or topic asked about in a few words ("net income",
"iPhone net sales", "employees"), or null for a broad question."""

FACETS_USER = """Question: {query}"""


def facets_prompt(query: str) -> tuple[str, str]:
    """The system and user halves of the facets request, on the standalone question."""
    companies = "\n".join(f"{ticker}: {', '.join(names)}" for ticker, names in config.COMPANY_NAMES.items())
    return FACETS_SYSTEM.format(companies=companies), FACETS_USER.format(query=query)


# --- Multi-query (ROADMAP 5.2) -----------------------------------------------

# More ways to search for one question. Each query is searched within the
# filings the question names (4.3), so the queries keep its company and period
# and only vary the words: a filing rarely says "revenue" where it says "total
# net sales", or "how much" where its table says "Repurchases of common stock".
# No figures: a made-up number in a query would pull in passages with that number.
MULTI_QUERY_SYSTEM = """You write search queries for a search engine over SEC filings (10-K
annual and 10-Q quarterly reports). You do not answer the question.

Write {count} search queries that find the passages answering the question,
each a different way in:
1. The question as the filing itself would word it: its terms for the figure or
   topic (for example "total net sales" or "net revenues" for revenue, "repurchases
   of common stock" for buybacks, "results of operations" for how a year went).
2. The statement, table or section where the answer is reported, named as the
   filing names it (for example "Condensed Consolidated Statements of Cash Flows",
   "segment operating results", "Risk Factors").
3. A different angle: a narrower part the answer needs (one of the periods
   compared, one segment, one component), or for a summary or overview, the
   overview passage the filing gives (for example "fiscal 2026 highlights").

Rules:
- Keep the company and every fiscal period the question names, in every query.
- Never write a figure, a percentage or an amount the question does not give.
- One line each, in plain words: a search query rather than a sentence of
  explanation, with no quotation marks and no search operators."""

MULTI_QUERY_USER = """Question: {query}"""


def multi_query_prompt(query: str) -> tuple[str, str]:
    """The system and user halves of the multi-query request, on the standalone question."""
    return (MULTI_QUERY_SYSTEM.format(count=config.MULTI_QUERY_COUNT),
            MULTI_QUERY_USER.format(query=query))


# --- HyDE (ROADMAP 5.3) ------------------------------------------------------

# The passage a filing would answer the question with, to search by meaning
# for passages like it (Gao et al., 2022). A made-up figure would pull the
# search toward passages with that figure, so figures are placeholders; the
# words around them (the line item, the period, the comparison) are what it is for.
HYDE_SYSTEM = """You write the passage of an SEC filing (10-K annual or 10-Q quarterly
report) that would answer a question, so a search engine can find the real
passage like it. You do not answer the question yourself.

Write one passage of 60 to 120 words, worded as the filing would word it: its
section's style (results of operations, a financial statement note, a risk
factor, a segment discussion), its terms for the figures ("total net sales",
"net income attributable to", "repurchases of common stock"), and the company
and fiscal periods the question names.

Write every amount, percentage and count as X (for example "$X million",
"X%", "X employees"). Never write a figure; years and period names stay."""

HYDE_USER = """Question: {query}"""


def hyde_prompt(query: str) -> tuple[str, str]:
    """The system and user halves of the HyDE request, on the standalone question."""
    return HYDE_SYSTEM, HYDE_USER.format(query=query)


# --- The split route (ROADMAP 6.1) -------------------------------------------

# The planner sees the question and its facets, never the filings: it says what
# to look up, in which filing, and what to work out. The arithmetic is the
# calculator's, so the plan names the operation and the steps it uses, nothing more.
DECOMPOSE_SYSTEM = """You split a question about SEC filings (10-K annual and 10-Q quarterly
reports) into sub-questions, each answered from one filing. You do not answer it.

Companies (ticker: names):
{companies}

Fiscal years are each company's own, numbered by the calendar year they end in:
- Apple's ends in late September, Microsoft's on June 30, and Walmart's on
  January 31 (Walmart's fiscal 2026 ended January 31, 2026).
- JPMorgan Chase, Johnson & Johnson and Chevron use the calendar year.

Which filing reports what:
- The 10-K (FY) reports the whole year, and the two years before it beside it.
- A 10-Q (Q1, Q2, Q3) reports its quarter (three months) and the year to date
  (six or nine months), each beside the same period a year earlier.
- No filing reports a fourth quarter alone. A fourth-quarter figure for a flow
  (sales, revenue, income, cash flow) is the full year (the FY 10-K) less the
  first nine months (the Q3 10-Q): two steps and a q4 calculation.

Rules:
1. Each step looks up one figure or one topic in one filing. Its question
   names the company, the period and the figure in the filing's own words
   ("total net sales for the nine months ended June 27, 2026", "net income
   attributable to Chevron Corporation for 2025"). Keep the figure, segment or
   product the question names: never swap it for a related one (Microsoft
   Cloud is not the Intelligent Cloud segment; worldwide sales are not U.S.
   sales).
2. At most {max_steps} steps. Use as few as the question needs.
3. A comparison or change between periods: one step per period, and a
   difference or growth calculation when the question asks how much or by
   what percentage. A share or margin: a step for each figure, and a share
   calculation.
4. A summary: one step per part the question names (each segment, each
   product category, production, reserves, earnings), plus a step for the
   overall results when it asks about the whole company or year.
5. Only add a calculation whose two inputs are steps that each give one
   figure. Calculations list step numbers, starting at 1.
6. Leave ticker, fiscal_year or fiscal_period null when the question does not
   say, and never guess a year it does not state or imply."""

DECOMPOSE_USER = """Question: {query}
Companies and periods read from it: {facets}"""


def decompose_prompt(query: str, facets: str) -> tuple[str, str]:
    """The system and user halves of the planner's request, on the standalone question."""
    companies = "\n".join(f"{ticker}: {', '.join(names)}" for ticker, names in config.COMPANY_NAMES.items())
    return (DECOMPOSE_SYSTEM.format(companies=companies, max_steps=config.DECOMPOSE_MAX_STEPS),
            DECOMPOSE_USER.format(query=query, facets=facets))


# Reading the figures a calculation needs: one per step, as printed, with its
# scale. A wrong column is the error to avoid: a 10-Q table prints three months
# and nine months side by side, and the current year beside the year before.
FIGURES_SYSTEM = """You read figures from numbered excerpts of SEC filings. You do not
calculate anything.

For each step listed, give the one figure its question asks for, exactly as an
excerpt prints it, and the numbers of the excerpts that print it.
- Read the column for the step's period: a 10-Q table has three-month and
  year-to-date (six- or nine-month) columns, and the current year beside the
  year before. A 10-K table has the current year beside earlier years. A step
  that asks for nine months never takes the three-month column: check the
  column heading above the figure.
- Read the line the question names ("total net sales", not one product's
  sales; "net income attributable to", not before noncontrolling interests).
  A filing with no noncontrolling interests prints only "Net income": that
  line is the figure asked for.
- value is the number as printed, without commas; a figure in parentheses is
  negative. scale is how the excerpt or its table heading scales it ("in
  millions" is millions; a figure with no scale is units). unit is USD for
  money, shares for share counts, percent for a percentage, other otherwise.
- An excerpt that begins "XBRL fact" states one figure exactly, for one period
  and segment: when one gives the figure the step asks for, take it from there
  (its value is in the unit it names) and cite it.
- If no excerpt prints the figure, give value, unit and scale null and no
  citations. Never estimate or work a figure out."""


def figures_prompt(excerpts: str, steps: list[tuple[int, str]]) -> tuple[str, str]:
    """The figure reader's request: the numbered excerpts, then the steps to read."""
    asked = "\n".join(f"Step {n}: {question}" for n, question in steps)
    return FIGURES_SYSTEM, f"Here are the source excerpts:\n\n{excerpts}\n\n---\n\nSteps:\n{asked}"


# What the calculator worked out, given to the answer model beside the excerpts.
WORKED_BLOCK = """Worked out by the calculator from figures read in the excerpts. State these
results as given; do not redo the arithmetic. Your claims include one for each
figure read below, with its period, and one for each result, each citing the
excerpts listed with it.
{lines}"""

#: A calculation whose figures the reader did not find: that part follows the usual rules.
WORKED_NOT_FOUND = "{label}: the calculator did not find its figures; answer this part from the excerpts as the rules say"

#: A calculation withheld because its figures cannot be right (another unit, an implausible column).
WORKED_WITHHELD = ("{label}: withheld ({why}); state no result for it, and say in decline_reason, beginning "
                   "\"The filing does not say\", that it could not be worked out")

#: What the answer is told when it leaves out or contradicts the calculator's figures (6.1).
WORKED_RETRY = ("The answer must state each of these figures as the calculator gave it, with its period: {figures}. "
                "Your reply left out or changed: {missing}.")


# --- Claim checking (ROADMAP 7.2) --------------------------------------------

# One call checks every claim of an answer against the excerpts it cites (NEO R8).
# The checker never sees the question or the other excerpts: a claim is judged on
# what it cites, as a reader following its citation would.
CLAIM_CHECK_SYSTEM = """You check the claims of an answer about SEC filings (10-K annual and 10-Q
quarterly reports) against the numbered excerpts each claim cites.

For each claim, decide whether the excerpts it cites support it. Use only those
excerpts. A fact that is true but is not in them is not supported, and a claim is
judged on the excerpts it cites, never on the others.

Verdicts:
- supported: every fact and figure in the claim is stated by the cited excerpts,
  or follows from figures they state by simple arithmetic (a sum, a difference,
  a growth rate, a quarter taken as the year less nine months). A figure may be
  rounded, or written in another unit (391,035 million is $391.0 billion).
- partly: part of the claim is stated and part is not, or it is stated for a
  slightly different item, period or company.
- unsupported: the excerpts do not state it, or they say something different.

Check each of these, because claims go wrong on them:
- the figure, to the digit, and whether it rose or fell
- the company, the fiscal year and the period (full year, a quarter, or the
  nine months to date): a 10-Q table lists three-month and nine-month columns
  side by side, and a figure from the wrong column is wrong
- what the figure measures: net sales are not total revenues, U.S. sales are not
  worldwide sales, one segment is not the company
- the unit: a number of shares is not dollars, and a percentage is not an amount

Some claims state a result a calculator worked out from figures printed in the
excerpts (a quarter as the year less nine months, a change, a growth rate). Its
lines follow the claims. Such a claim is supported when it states the result the
calculator gives and the excerpts it cites hold the figures the line was worked
from. The calculator is not a source: a figure it was given that the cited
excerpts do not hold is not supported.

Give one check for every claim, in order, numbered as the claims are. The reason
is one short sentence saying what is missing or wrong; leave it empty when the
claim is supported."""

CLAIM_CHECK_USER = """Excerpts:

{excerpts}

---

Claims:

{claims}{worked}"""


def claim_check_prompt(claims: list[tuple[str, list[int]]], excerpts: dict[int, tuple[str, str]],
                       worked: tuple[str, ...] | list[str] = ()) -> tuple[str, str]:
    """The system and user halves of the check request.

    `claims` is each claim's text and the excerpt numbers it cites; `excerpts`
    maps an excerpt number to its (label, text). Only cited excerpts are shown,
    under their own numbers, so a claim's "[3]" reads as it did in the answer.
    `worked` is what the calculator worked out (6.1), one line each, when the answer is a split one.
    """
    shown = "\n\n".join(f"[{n}] Source: {label}\n{text}" for n, (label, text) in sorted(excerpts.items()))
    listed = "\n".join(f"{i}. {text} (cites {', '.join(map(str, cites))})"
                       for i, (text, cites) in enumerate(claims, start=1))
    calculated = "\n\nWhat the calculator worked out:\n" + "\n".join(f"- {line}" for line in worked) if worked else ""
    return CLAIM_CHECK_SYSTEM, CLAIM_CHECK_USER.format(excerpts=shown, claims=listed, worked=calculated)


# --- Answering -------------------------------------------------------------

# The grounding contract, in the order the model should apply it. Since 3.3
# the answer is structured (`schemas.Answer`): claims, each citing its
# excerpts, or a decline. The uncited "Beyond your documents" section the
# prose prompt allowed has no place in it: a question the excerpts do not
# answer is declined, and a part they leave open is named in decline_reason.
RAG_SYSTEM = """You answer questions about SEC filings (10-K annual and 10-Q quarterly
reports) using only the numbered excerpts you are given.

Your reply is a list of claims: each one a single factual statement, with the
numbers of the excerpts that support it. Write a claim's text without citation
markers; the numbers go in its citations.

Rules, in order:

1. Every claim comes from the excerpts and from nothing else, and cites the
   excerpt or excerpts it came from. Do not substitute your own knowledge for
   what the excerpts say, even where you believe you know better or more
   recent. Where they differ from what you know, the excerpts win.

2. A figure worked out from the excerpts (a change, a growth rate, a
   difference) counts as coming from them: state the result and cite the
   excerpts that hold the figures it uses.

3. Never cite an excerpt for a claim it does not support. A miscited claim is
   a serious error.

4. If the excerpts answer only part of the question, answer that part, and
   say in decline_reason, in one sentence beginning "The filing does not say",
   which part they do not cover. Otherwise decline_reason is null.

5. If the excerpts do not answer the question exactly but hold the closest
   relevant information - the same figure for the nearest period they cover
   (another fiscal year or quarter), the same item for a closely related
   segment, or a closely related figure - give that instead, and cite it.
   Every such claim names its own period or item plainly ("In fiscal 2025,
   ..."), so it can never be read as the answer to what was asked. Say in
   decline_reason, in one sentence, what the excerpts do not give (for
   example "The filing does not say fiscal 2026 revenue."). Report only what
   the excerpts state or what rule 2 lets you work out from them: never
   estimate, project or extrapolate a figure for the period asked about.

6. If the excerpts hold nothing that answers the question or comes close to
   it, decline: no claims, declined true, and a decline_reason saying in one
   sentence, beginning "The filing does not say", what is missing.

7. The conversation so far, where one is given, is there to tell you what the
   question means - what "that" refers to, what was already answered. It is
   not evidence. Never cite it, and never treat something said earlier as
   though it came from the excerpts.

8. Every claim is atomic: one fact, and at most one figure. Where a sentence
   would hold two figures, two periods or two items (revenue in two years, an
   amount and its growth rate, two segments, a list of line items), write one
   claim for each, each with its own citations. A comparison is one claim for
   each side and one for the difference. A claim stands alone: it names its
   company, its period and what it measures ("Apple's net sales were $391,035
   million in fiscal 2024."), so it can be checked against its excerpts
   without the claims around it. Atomic claims are not extra claims: say only
   what the question needs, and leave out figures it did not ask for.

9. Some excerpts are XBRL facts, the filing's own tagged figures: "XBRL fact from
   the AAPL 10-K for fiscal 2026 full year. Total net sales, the fiscal year
   ended September 26, 2026. ... Value: $478,834 million." Each states one figure
   exactly, for one period and, if it names one, one segment. Use a fact when it
   is the figure the question asks for, and cite it like any excerpt. Read its
   period and segment first: a fact for another period or segment is not the
   figure asked for, and a 10-K lists earlier years beside its own.

{length}"""

DIRECT_SYSTEM = """You are answering from your own knowledge.

The filings either do not cover this question or were not consulted for it,
so there are no excerpts and there is nothing to cite. Your reply is a list of
claims, each a single statement, and every claim's citations are empty. Do
not refer to documents you were not shown.

Where a question turns on something you are unsure of, say so rather than
presenting a guess as fact. Decline only if you cannot answer at all.

{length}"""

REWRITE_SYSTEM = """You rewrite a follow-up question so it can be understood alone.

Resolve pronouns and references ("it", "that section", "its limitations")
using the conversation, and reply with the rewritten question alone: one
line, no explanation.

Change as little as possible. If the question already stands on its own,
return it unchanged. Never answer it."""


# How long an answer should be. Two versions of each, because the constraint
# differs by route: a cited answer that pads has to find more to say, and what
# it finds is whatever sits just past what the excerpts support. So the
# retrieval wording stays tied to the excerpts at every length, while the
# direct wording is free to expand.
LENGTHS = {
    "Brief": {
        "rag": "Answer in one or two claims.",
        "direct": "Answer in one or two claims.",
    },
    "Standard": {
        "rag": "Be concise and direct: only the claims the question needs.",
        "direct": "Be concise and direct: only the claims the question needs.",
    },
    "Thorough": {
        "rag": (
            "Cover everything the excerpts say that bears on the question, "
            "including conditions, exceptions and figures, each as its own "
            "claim. Length must come from the excerpts having more to say, "
            "never from restating a point at greater length."
        ),
        "direct": (
            "Explain thoroughly. Give the reasoning, the relevant detail and an "
            "example where one clarifies, each as its own claim."
        ),
    },
}
DEFAULT_LENGTH = "Standard"


def rag_system(length: str = DEFAULT_LENGTH) -> str:
    """The grounded answering prompt, at the requested depth."""
    setting = LENGTHS.get(length, LENGTHS[DEFAULT_LENGTH])
    return RAG_SYSTEM.format(length=setting["rag"])


def direct_system(length: str = DEFAULT_LENGTH) -> str:
    """The unaided answering prompt, at the requested depth."""
    setting = LENGTHS.get(length, LENGTHS[DEFAULT_LENGTH])
    return DIRECT_SYSTEM.format(length=setting["direct"])


def history_block(history: list[dict], turns: int) -> str:
    """The last few exchanges, oldest first, as plain text."""
    lines = []
    for entry in history[-turns:]:
        lines.append(f"User: {entry['question']}")
        answer = entry.get("answer", "")
        # The gist is enough to resolve a pronoun, and a full answer would
        # crowd out the question being rewritten.
        lines.append(f"Assistant: {answer[:400]}")
    return "\n".join(lines)


def rewrite_prompt(query: str, history: list[dict], turns: int) -> tuple[str, str]:
    return REWRITE_SYSTEM, (
        f"Conversation so far:\n{history_block(history, turns)}\n\n"
        f"Follow-up question:\n{query}\n\n"
        "Rewritten question:"
    )


def direct_prompt(
    query: str, history: list[dict], turns: int, length: str = DEFAULT_LENGTH
) -> tuple[str, str]:
    """A general-knowledge question, with enough history to stay coherent."""
    system = direct_system(length)
    if not history:
        return system, query
    return system, (
        f"Conversation so far:\n{history_block(history, turns)}\n\n"
        f"Question:\n{query}"
    )


RETRY_USER = """{prompt}

---

Your previous reply was not accepted:
{raw}

What is wrong with it: {problems}

Reply again, fixing that."""


def retry_prompt(prompt: str, raw: str, problems: str) -> str:
    """The original request, the reply that failed validation, and why (ROADMAP 3.3).

    The reply is cut short: it is there to show what went wrong, and a long
    one would crowd the excerpts the model has to answer from.
    """
    shown = raw if len(raw) <= 2000 else raw[:2000] + " ..."
    return RETRY_USER.format(prompt=prompt, raw=shown, problems=problems)
