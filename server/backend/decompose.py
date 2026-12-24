"""The split route (ROADMAP 6.1): sub-questions, each in its own filing, and the calculator.

So such a question is split:
1. **Plan** (`plan`): gpt-oss-120b (the "decompose" stage) writes at most
   `config.DECOMPOSE_MAX_STEPS` sub-questions, each naming one filing, and the
   calculations to make from their figures (`schemas.Decomposition`).
2. **Search** (`search`): each sub-question is searched only in its own filing
   (an earlier year in the newer filing that prints it beside its own,
   `comparatives`). The steps' lists, and the question's own, take turns in
   one pool, which the sorter puts in order for the whole question
   (`backend.sorter`).
3. **Figures** (`read_figures`): when the plan has a calculation, the figures
   it needs are read from those passages, one per step, as printed
   (`schemas.StepFigures`, the "figures" stage).
4. **Work out** (`work_out`): `backend.calculator` does the arithmetic (Q4 =
   the year less nine months, a change, a growth rate, a share). The answer
   model is given the results beside the passages (`worked_block`) and states
   them; it never does the sum itself.

Like the other stages it never takes the question down: a plan that fails or
does not validate sends the question down the ordinary retrieval route, and a
figure that cannot be read leaves its calculation out, said so to the answer
model, which then follows its own rules (answer the part it can, say what the
filing does not say).
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field

from backend import calculator, facts, filters, numeric_check, refusal
from backend.filters import FacetFilter
from backend.intent_classifier import SUMMARIZATION, Intent
from backend.llm import InvalidReply, Provider, ProviderError, ProviderNotReady
from backend.providers.base import OutOfTokens
from ingestion.chunker import Chunk
from ingestion.pipeline import interleave, retrieve
from schemas import (Answer, AskedPeriod, Calculation, Decomposition, QueryFacets, StepFigure, StepFigures,
                     SubQuestion)
from utils import config, logs, prompts
from utils.numbers import numbers_in

log = logs.get(__name__)

PLANNED = "planned by the model"
PLANNED_SHORTER = "planned by the model at medium effort, after high effort ran out of tokens"
READ = "read by the model"


@dataclass
class Step:
    """One sub-question, the filings it was searched in, and what came back."""

    sub: SubQuestion
    filter: FacetFilter
    hits: list[tuple[Chunk, float]] = field(default_factory=list)

    @property
    def accessions(self) -> list[str] | None:
        return list(self.filter.filters.accessions) if self.filter.filters else None


@dataclass
class Worked:
    """One calculation: its result as the answer model is told it, or why there is none."""

    calculation: Calculation
    line: str | None = None             # "Apple Q4 fiscal 2026 net sales = 478,834 - 364,357 = 114,477 million USD"
    citations: list[int] = field(default_factory=list)
    value: float | None = None
    unit: str | None = None
    missing: str | None = None          # why it could not be worked out
    withheld: bool = False              # figures read but impossible together: no result may be stated


@dataclass
class Split:
    """Everything the split route decided and found, for the trace and the evaluation."""

    why: str                             # why the question was split
    plan: Decomposition | None = None
    reason: str = ""                     # how the plan came to be, or why there is none
    steps: list[Step] = field(default_factory=list)
    figures: StepFigures | None = None
    figures_reason: str | None = None
    worked: list[Worked] = field(default_factory=list)
    sources: int = 0                     # how many passages the figures were read from

    @property
    def cost_a_call(self) -> bool:
        """The planner's call, which the trace has not counted yet."""
        return self.reason in (PLANNED, PLANNED_SHORTER)

    @property
    def figures_cost_a_call(self) -> bool:
        return self.figures_reason == READ

    def record(self) -> dict:
        """What the evaluation keeps: enough to search again exactly (`search`)."""
        return {
            "why": self.why,
            "reason": self.reason,
            "plan": self.plan.model_dump() if self.plan else None,
            "steps": [{"question": s.sub.question, "filter": s.accessions, "filter_reason": s.filter.reason,
                       "found": len(s.hits)} for s in self.steps],
            "figures": self.figures.model_dump() if self.figures else None,
            "figures_reason": self.figures_reason,
            "worked": [{"label": w.calculation.label, "operation": w.calculation.operation, "line": w.line,
                        "value": w.value, "unit": w.unit, "citations": w.citations, "missing": w.missing}
                       for w in self.worked],
        }


# --- 0. Which questions are split ----------------------------------------------------------

def wanted(intent: Intent | None, facets: QueryFacets | None) -> str | None:
    """Why this question goes down the split route, or None. A rule on what was
    already read, so deciding costs no call."""
    if facets is not None:
        if any(p.fiscal_period == "Q4" for p in facets.periods):
            return "a fourth quarter: the year less the first nine months"
        periods = {(p.ticker, p.fiscal_year, p.fiscal_period) for p in facets.periods
                   if p.fiscal_year or p.fiscal_period}
        if len(periods) >= 2:
            return "it compares periods or companies"
    if config.DECOMPOSE_SUMMARIES and intent is not None and intent.name == SUMMARIZATION:
        return "a summary, split into its parts"
    return None


# --- 1. Plan -------------------------------------------------------------------------------

def describe(facets: QueryFacets | None) -> str:
    """The facets as the planner is shown them."""
    if facets is None:
        return "(not read)"
    return json.dumps(facets.model_dump(), ensure_ascii=False)


def plan(question: str, facets: QueryFacets | None, why: str, provider: Provider | None,
         calendar: list[str] | tuple[str, ...] = ()) -> Split:
    """The sub-questions and calculations for `question`, or a Split with no plan and the reason. `calendar` says
    when the periods asked about ended (`filters.calendar`)."""
    if provider is None:
        return Split(why, reason="no provider to plan with")
    system, user = prompts.decompose_prompt(question, describe(facets), calendar)
    staged, reason = provider.for_stage("decompose"), PLANNED
    try:
        try:
            reply = staged.complete_validated(system, user, Decomposition)
        except OutOfTokens as exc:
            # High effort can think past the token cap (6.1's second full run:
            # jpm-q4-net-income lost its plan this way). Once more, thinking less.
            log.info("planning ran out of tokens; asking again at medium effort: %s", logs.redact(exc))
            staged, reason = copy.copy(staged), PLANNED_SHORTER
            staged.reasoning_effort = "medium"
            reply = staged.complete_validated(system, user, Decomposition)
    except InvalidReply as exc:
        log.info("the plan did not validate: %s", exc)
        return Split(why, reason="the plan did not validate")
    except (ProviderNotReady, ProviderError) as exc:
        log.info("planning unavailable: %s", logs.redact(exc))
        return Split(why, reason="the planning call failed")
    except Exception:  # never let this sink the question
        log.warning("planning failed", exc_info=True)
        return Split(why, reason="the planning call failed")
    return Split(why, plan=reply, reason=reason)


# --- 2. Search -----------------------------------------------------------------------------

def step_filter(sub: SubQuestion, store, fallback: FacetFilter) -> FacetFilter:
    """The filing a sub-question names, or the question's own filter when it names none the store holds."""
    if not (sub.ticker or sub.fiscal_year or sub.fiscal_period):
        return fallback
    facets = QueryFacets(periods=[AskedPeriod(ticker=sub.ticker, fiscal_year=sub.fiscal_year,
                                              fiscal_period=sub.fiscal_period)], metric=None)
    found = filters.filters_for(facets, store)
    return found if found.filters is not None else fallback


def comparatives(steps: list[SubQuestion]) -> list[SubQuestion]:
    """Each step for an earlier period searched in the newer filing that prints it beside its own."""
    out = []
    for s in steps:
        reach = 2 if s.fiscal_period == "FY" else 1
        newer = [o.fiscal_year for o in steps
                 if s.fiscal_year and o.fiscal_year and o.ticker == s.ticker and o.fiscal_period == s.fiscal_period
                 and 0 < o.fiscal_year - s.fiscal_year <= reach]
        out.append(s.model_copy(update={"fiscal_year": max(newer)}) if newer else s)
    return out


def merge(lists: list[list[tuple[Chunk, float]]], k: int) -> list[tuple[Chunk, float]]:
    """Every step's passages by the reranker's score, each chunk once (its best), the first k."""
    best: dict[str, tuple[Chunk, float]] = {}
    order: list[str] = []
    for hits in lists:
        for chunk, score in hits:
            if chunk.chunk_id not in best:
                order.append(chunk.chunk_id)
                best[chunk.chunk_id] = (chunk, score)
            elif score > best[chunk.chunk_id][1]:
                best[chunk.chunk_id] = (chunk, score)
    ranked = sorted(order, key=lambda key: -best[key][1])       # stable: ties keep the earlier step's order
    return [best[key] for key in ranked[:k]]


def search(store, steps: list[tuple[str, object]], k: int) -> tuple[list[list[tuple[Chunk, float]]],
                                                                   list[tuple[Chunk, float]]]:
    """Each (sub-question, Filters or None) searched for its own top k, and one list of k made of them: taking turns
    (`interleave`) for the sorter to read, or, with the sorter off, reranked and merged by the reranker's score (`merge`).

    Also how the evaluation searches a recorded plan again (recall@10, MRR, recall@20).
    """
    scored = config.RERANKER is not None and not config.SORT_POOL
    lists = [retrieve(store, question, k=k, filters=narrowed, rerank=scored, rerank_scores=scored)
             for question, narrowed in steps]
    return lists, merge(lists, k) if scored else interleave(lists, k)


def search_steps(split: Split, store, fallback: FacetFilter, k: int, question: str = "") -> list[tuple[Chunk, float]]:
    """Search every step of the plan; the `k` passages of all of them, for the sorter or for the answer.

    A pool for the sorter also takes its turn from the `question`'s own search, in every filing it asks about: a step
    the planner worded badly then costs its own passages, not the answer."""
    split.steps = [Step(sub, step_filter(searched, store, fallback))
                   for sub, searched in zip(split.plan.steps, comparatives(split.plan.steps))]
    own = [(question, fallback.filters)] if question and config.SORT_POOL else []
    lists, merged = search(store, own + [(s.sub.question, s.filter.filters) for s in split.steps], k)
    for step, hits in zip(split.steps, lists[len(own):]):
        step.hits = hits
    return merged


# --- 3. Figures ----------------------------------------------------------------------------

def needed(decomposition: Decomposition) -> list[int]:
    """The steps whose figures some calculation uses, in order."""
    return sorted({n for calc in decomposition.calculations for n in calc.inputs})


def excerpts(retrieved: list[tuple[Chunk, float]]) -> str:
    """The passages numbered as the answer model sees them (`rag.build_prompt`)."""
    return prompts.spotlit([(n, chunk.label, chunk.text) for n, (chunk, _s) in enumerate(retrieved, 1)])


def read_figures(split: Split, retrieved: list[tuple[Chunk, float]], provider: Provider | None) -> None:
    """Read the figures the calculations need from the passages, into `split.figures`."""
    steps = needed(split.plan)
    if not steps:
        return
    if provider is None:
        split.figures_reason = "no provider to read figures with"
        return
    system, user = prompts.figures_prompt(excerpts(retrieved),
                                          [(n, split.plan.steps[n - 1].question) for n in steps])
    try:
        split.figures = provider.for_stage("figures").complete_validated(system, user, StepFigures)
        split.figures_reason = READ
    except InvalidReply as exc:
        log.info("the figures did not validate: %s", exc)
        split.figures_reason = "the figures did not validate"
    except (ProviderNotReady, ProviderError) as exc:
        log.info("reading figures unavailable: %s", logs.redact(exc))
        split.figures_reason = "the figures call failed"
    except Exception:  # never let this sink the question
        log.warning("reading figures failed", exc_info=True)
        split.figures_reason = "the figures call failed"


def right_lengths(split: Split, hits: list[facts.FactHit], retrieved: list[tuple[Chunk, float]]) -> list[str]:
    """Swap a figure read for another length of time than its step asks for (nine months for the quarter) for the one
    of the right length: the same line, segment and closing day, filed as an XBRL fact and among the excerpts.

    Exact, as a fact states its period. A figure that is no fact's, or whose right one was not given, stays as read, and
    so does one for a step that could mean two lengths (a fourth quarter). Returns what was swapped, for the trace."""
    number = {chunk.chunk_id: n for n, (chunk, _score) in enumerate(retrieved, 1)}
    given = [(number[h.as_chunk().chunk_id], h) for h in hits if h.duration and h.as_chunk().chunk_id in number]
    swapped, figures = [], split.figures.figures if split.figures else []
    for i, fig in enumerate(figures):
        if fig.value is None or not 1 <= fig.step <= len(split.plan.steps):
            continue
        step = split.plan.steps[fig.step - 1]
        wanted = facts.wants_durations(step.question, [step.fiscal_period])
        size = fig.value * calculator.SCALES[fig.scale]
        slack = 0.5 * calculator.SCALES[fig.scale] * 10.0 ** -len(f"{fig.value:f}".rstrip("0").partition(".")[2])
        same = [h for _n, h in given if h.unit.split("/")[0] == fig.unit and abs(h.value - size) <= slack]
        if len(wanted) != 1 or not same or any(h.duration in wanted for h in same):
            continue
        line = {(h.accession, h.concept, h.dimensions, h.unit, h.end) for h in same}
        right = next(((n, h) for n, h in given if h.duration in wanted
                      and (h.accession, h.concept, h.dimensions, h.unit, h.end) in line), None)
        if right is not None:
            n, hit = right
            scale = hit.scale
            figures[i] = fig.model_copy(update={"value": hit.value / calculator.SCALES[scale], "scale": scale, "citations": [n]})
            swapped.append(f"step {fig.step}: {_number(fig.value)} was for {same[0].duration}, not "
                           f"{min(wanted)}; the filed figure is {_number(figures[i].value)}")
    return swapped


# --- 4. Work out ---------------------------------------------------------------------------

def _figure(split: Split, step: int, sources: int) -> StepFigure | None:
    if split.figures is None:
        return None
    for figure in split.figures.figures:
        if figure.step == step and figure.value is not None:
            cited = [n for n in figure.citations if 1 <= n <= sources]
            return figure.model_copy(update={"citations": cited}) if cited else None
    return None


def _number(value: float) -> str:
    return f"{int(value):,}" if value == int(value) else f"{value:,}"


#: A change asked about is given both ways: "how much did it grow" is read as an
#: amount as often as a rate (6.1's check: Apple Services' reference is $14,143
#: million, about 13%, and the plan worked out only the 13%).
COMPANIONS = {"difference": ("growth", "in percent"), "growth": ("difference", "in amount")}


def calculations(decomposition: Decomposition) -> list[Calculation]:
    """The plan's calculations, each change with its companion (`COMPANIONS`) unless the plan has it."""
    out = list(decomposition.calculations)
    have = {(c.operation, tuple(c.inputs)) for c in out}
    for calc in decomposition.calculations:
        if calc.operation in COMPANIONS:
            other, words = COMPANIONS[calc.operation]
            if (other, tuple(calc.inputs)) not in have:
                have.add((other, tuple(calc.inputs)))
                out.append(Calculation(operation=other, inputs=list(calc.inputs), label=f"{calc.label} ({words})"))
    return out


#: The share of a year's flow its first nine months may hold, for a Q4 to be worked out. On the golden
#: set nine months hold 73-78%; a quarter holds ~25% and six months ~50% (a wrong column was read).
NINE_MONTHS_SHARE = (0.6, 0.95)


def implausible(calc: Calculation, a: StepFigure, b: StepFigure) -> str | None:
    """Why the figures read cannot be the ones a Q4 needs, or None.

    A 10-Q prints the quarter beside the nine months, and reading the wrong
    column gives a confident, wrong Q4: 6.1's check read Chevron's third
    quarter (3,539) as its nine months and stated Q4 as 8,760 against 2,770.
    Another read Walmart's six months (355,702, 50% of the year) as its nine.
    On the golden set's six companies nine months hold 73% to 78% of the
    year; a quarter holds about 25% and six months about 50%. So when both
    figures are positive, nine months must hold 60% to 95% of the year;
    outside that the calculation is left out and the answer told why. A
    figure left out costs less than a wrong one stated.
    """
    if (calc.operation != "q4" or a.value is None or b.value is None or a.value <= 0 or b.value <= 0
            or a.unit != b.unit):                # different units: the calculator refuses them itself
        return None
    share = b.value * calculator.SCALES[b.scale] / (a.value * calculator.SCALES[a.scale])
    low, high = NINE_MONTHS_SHARE
    if low <= share < high:
        return None
    return (f"the nine-month figure read ({_number(b.value)}) is {share:.0%} of the year's ({_number(a.value)}), "
            "so it may be from the wrong column")


#: Two figures this far apart, one of them read with no scale, are not the same kind of reading.
SCALE_APART = 10_000


def unscaled(a: StepFigure, b: StepFigure) -> str | None:
    """Why one figure looks to have lost its scale, or None.

    A piece of a table cut off from its "in millions" heading prints 94,193 with no scale, and it was
    read as 94,193 dollars beside 69,629 million (J&J's fourth quarter).
    """
    if a.unit != b.unit or a.scale == b.scale or "units" not in (a.scale, b.scale):
        return None
    pa, pb = (abs(f.value) * calculator.SCALES[f.scale] for f in (a, b))
    if not pa or not pb or max(pa, pb) / min(pa, pb) < SCALE_APART:
        return None
    bare = a if a.scale == "units" else b
    return f"the figure read as {_number(bare.value)} came with no scale, so it may be in millions"


_FOURTH_QUARTER = re.compile(r"\bfourth[\s-]+quarter|\bq4\b|\b4q", re.IGNORECASE)


def _prints(p: numeric_check.Printed, fig: numeric_check.ClaimFigure) -> bool:
    """`p` is the claim's figure, printed at least as exactly as the claim states it.

    Stricter than the verifier's `agrees`, which takes the coarser rounding of the two: that let a table's
    "0.0" stand for $24.571 billion (0.02 in trillions), the very sum this is here to catch.
    """
    slack = fig.tolerance * (1 + 1e-9) + 1e-9
    if fig.unit == "percent" or p.unit == "percent":
        return (fig.unit == "percent" and p.unit in ("percent", None)          # "5.8 | %": the sign in its own cell
                and abs(fig.value - abs(p.value)) <= slack)
    if fig.scale == 1.0 and abs(fig.value - abs(p.value)) <= slack:            # the claim left out "million"
        return True
    scales = calculator.SCALES.values() if p.scale is None else (p.scale,)     # a table row does not say its scale
    return any(abs(fig.base - abs(p.value) * scale) <= slack for scale in scales)


def without_own_sums(answer: Answer, split: Split | None, texts: list[str]) -> Answer:
    """`answer` less the claims stating a figure the model worked out itself after the calculator withheld it.

    Only when a calculation was withheld. A figure counts as the model's own when no excerpt (`texts`) and
    no calculator line prints it. When a fourth quarter was withheld, a claim about one needs its figure
    printed as a fourth quarter's: among hundreds of figures, a rounded sum is printed somewhere by chance.
    """
    withheld = [w for w in split.worked if w.withheld] if split else []
    if answer.declined or not withheld:
        return answer
    printed = [p for n, text in enumerate(texts, 1) for p in numeric_check.prose_printed(n, text, False)]
    printed += numeric_check.calculator_results([w.line for w in split.worked if w.line])
    fourth = [p for p in printed if _FOURTH_QUARTER.search(p.label)]
    q4_withheld = any(w.calculation.operation == "q4" for w in withheld)

    def stands(text: str) -> bool:
        source = fourth if q4_withheld and _FOURTH_QUARTER.search(text) else printed
        return all(any(_prints(p, fig) for p in source)
                   for fig in numeric_check.read_figures(text) if numeric_check.checkable(fig))

    kept = [c for c in answer.claims if stands(c.text)]
    if len(kept) == len(answer.claims):
        return answer
    # The plan's own names: a companion ("... (in percent)") is the same gap said twice.
    planned = [c.label for c in split.plan.calculations]
    labels = [w.calculation.label for w in withheld]
    labels = [label for label in labels if label in planned] or labels
    reason = f"{refusal.OPENING} {'; '.join(dict.fromkeys(labels))}: it could not be worked out."
    if answer.decline_reason:                    # the model may have named another gap, or this one already
        said = "could not be worked out" in answer.decline_reason
        reason = answer.decline_reason if said else f"{answer.decline_reason} {reason}"
    return answer.model_copy(update={"claims": kept, "declined": not kept, "decline_reason": reason})


def _places(figure: StepFigure, texts: list[str]) -> int | None:
    """How many decimals the cited excerpts print the figure with, or None when they do not print it as read."""
    return max((places for n in figure.citations if n <= len(texts)
                for value, places, _, _ in numbers_in(texts[n - 1]) if value == abs(figure.value)), default=None)


def _misread(figure: StepFigure, texts: list[str]) -> bool:
    """No excerpt prints the figure: Chevron's 12,299 was once read as 12,399, and the change worked out from it."""
    return bool(texts) and not any(value == abs(figure.value) for text in texts for value, _, _, _ in numbers_in(text))


def work_out(split: Split, sources: int, texts: list[str] | None = None) -> None:
    """Every calculation the plan names (and each change's companion), from the figures read, into `split.worked`.

    `texts` is the excerpts the figures were read from: a figure none of them prints is not used, and they
    show how exactly each one is printed.
    """
    split.worked, split.sources = [], sources
    texts = texts or []
    for calc in calculations(split.plan):
        a, b = (_figure(split, n, sources) for n in calc.inputs)
        if a is None or b is None:
            gone = [n for n, f in zip(calc.inputs, (a, b)) if f is None]
            split.worked.append(Worked(calc, missing=f"no excerpt gives the figure for step "
                                                     f"{' or '.join(map(str, gone))}"))
            continue
        if wrong := [f for f in (a, b) if _misread(f, texts)]:
            split.worked.append(Worked(calc, missing=f"no excerpt prints the figure read for step "
                                                     f"{' or '.join(f'{f.step} ({_number(f.value)})' for f in wrong)}"))
            continue
        if (why := unscaled(a, b) or implausible(calc, a, b)) is not None:
            split.worked.append(Worked(calc, missing=why, withheld=True))
            continue
        try:
            value, unit, scale = calculator.work_out(calc.operation, (a.value, a.unit, a.scale),
                                                     (b.value, b.unit, b.scale),
                                                     (_places(a, texts), _places(b, texts)))
        except calculator.CannotWorkOut as exc:
            split.worked.append(Worked(calc, missing=str(exc), withheld=True))
            continue
        result = calculator.written(value, unit, scale)
        x, y = _number(a.value), _number(b.value)
        how = {"q4": f"{x} - {y}", "difference": f"{x} - {y}",
               "growth": f"({x} - {y}) / {y}", "share": f"{x} / {y}"}[calc.operation]
        if a.scale != b.scale:
            how += f" (in {a.scale} and {b.scale})"
        cited = sorted(set(a.citations) | set(b.citations))
        split.worked.append(Worked(calc, line=f"{calc.label} = {how} = {result}", citations=cited,
                                   value=value, unit=unit))


def worked_block(split: Split | None) -> str | None:
    """The calculator's results as the answer model is given them, or None when nothing was worked out.

    The figures they were worked out from come first, each with its step's
    question (which names its period) and excerpts, so the answer states them
    beside the result: a reader can check a sum they can see.
    """
    if split is None or not split.worked:
        return None
    lines = []
    used = sorted({n for w in split.worked if w.line for n in w.calculation.inputs})
    for n in used:
        f = _figure(split, n, split.sources)
        if f is not None:
            lines.append(f"- Read: {split.plan.steps[n - 1].question}: {calculator.written(f.value, f.unit, f.scale)}, "
                         f"excerpts {', '.join(map(str, f.citations))}")
    for w in split.worked:
        if w.line:
            lines.append(f"- {w.line}, from excerpts {', '.join(map(str, w.citations))}")
        elif w.withheld:
            lines.append("- " + prompts.WORKED_WITHHELD.format(label=w.calculation.label, why=w.missing))
        else:
            lines.append("- " + prompts.WORKED_NOT_FOUND.format(label=w.calculation.label))
    return prompts.WORKED_BLOCK.format(lines="\n".join(lines))


# --- 5. Check the answer against the calculator ----------------------------------------------

_NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.,])\d+(?:\.\d+)?")
_SCALES = (1.0, 1e-3, 1e3)


def _numbers(text: str) -> list[tuple[float, int]]:
    """Each number written in `text`, as (value, decimal places)."""
    out = []
    for m in _NUMBER.finditer(text):
        written = m.group().replace(",", "")
        out.append((float(written), len(written.split(".")[1]) if "." in written else 0))
    return out


def _states(numbers: list[tuple[float, int]], figure: tuple[float, int]) -> bool:
    """One of `numbers` is `figure`, rounded to the coarser of the two, or written a thousand times larger or smaller."""
    value, places = abs(figure[0]), figure[1]
    for stated, stated_places in numbers:
        for scale in _SCALES:
            if scale != 1.0 and stated < 10 and not stated_places:
                continue
            tolerance = max(0.5 * 10 ** -places * scale, 0.5 * 10 ** -stated_places) + 1e-9
            if abs(stated - value * scale) <= tolerance:
                return True
    return False


def required(split: Split | None) -> list[tuple[str, tuple[float, int]]]:
    """The figures the answer must state: every result worked out, and every figure it was worked out from,
    as (how it is written, (value, decimal places))."""
    if split is None or not split.worked:
        return []
    out: list[tuple[str, tuple[float, int]]] = []
    for n in sorted({n for w in split.worked if w.line for n in w.calculation.inputs}):
        f = _figure(split, n, split.sources)
        if f is not None:
            written = calculator.written(f.value, f.unit, f.scale)
            out.append((written, _numbers(written)[0]))
    for w in split.worked:
        if w.line:
            written = w.line.rsplit(" = ", 1)[1]
            out.append((written, _numbers(written)[0]))
    return out


def unstated(answer, figures: list[tuple[str, tuple[float, int]]]) -> list[str]:
    """The figures `answer` does not state, as written: none when it states them all, or declined."""
    if answer.declined or not figures:
        return []
    numbers = _numbers(" ".join(claim.text for claim in answer.claims))
    return [written for written, figure in figures if not _states(numbers, figure)]
