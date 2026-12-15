"""The pipeline's answers to golden-set questions, generated once and kept.

An answer is what the evaluation grades, so it has to stay fixed between
runs: the model is a sampler (the answer runs at temperature 0 since NEO D8,
and 6.2 measures higher ones), so a regenerated answer may be a different
answer, graded afresh. Each one is cached under a
fingerprint of everything that produced it (snapshot version, index, models,
retrieval settings), so changing any of those starts a new set rather than
mixing two.

Each record carries what the question cost (ROADMAP 1.7): every model call's
tokens and stage, its dollars, and its latency. `summarize` turns a set of them
into the $/query and p50/p95 latency every eval result reports.

    data/answer_cache/{fingerprint}/{case_id}.json
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from backend.llm import get_provider
from backend.query_processor import answer_now, process
from db.keyword import KeywordIndex, LakebaseKeyword
from db.keyword import fingerprint as keyword_fingerprint
from db.store import Filters, PgVectorStore, check_embed_model, where
from evaluation import golden
from evaluation import snapshot as snap
import schemas
from utils import config, prompts


# Bumped when what an answer record holds, or how it is produced, changes.
# 2: records carry usage, cost and latency, and the eval passes the configured
#    provider, so the classifier and the rewriter run (before, they were skipped).
# 3: the SEC classifier (NEO): new rules, history, temperature 0 for classify
#    and rewrite. The prompts themselves are hashed into the fingerprint too.
# 4: structured replies (ROADMAP 3.3): the answer is a validated `Answer`,
#    stored beside its text, with every reply that did not validate.
# 5: question facets (NEO, after 3.3): what each question asks about, read
#    before the search and scored against the golden `about`. The answer runs
#    at temperature 0 (config, NEO D8).
# 6: the search keeps to the filings the facets name (ROADMAP 4.3); records
#    say which.
# 7: the split route (ROADMAP 6.1): records hold its plan, each step's search
#    and filter, the figures read and what the calculator worked out.
RECORD_VERSION = 7


def fusion_settings() -> dict:
    """How hybrid search fuses its two halves (4.5), for the fingerprint.

    The blend is described as every answer set before 4.5 described it, with
    the retired full-context limit (it never fired on the snapshot), so those
    fingerprints, and their cached answers, stay valid.
    """
    if config.HYBRID_FUSION == "blend":
        return {"full_context_words": 4000}
    return {"fusion": {"method": config.HYBRID_FUSION, "k": config.RRF_K}}


def fingerprint(store: PgVectorStore, snapshot: dict | None = None) -> str:
    """A short hash of everything that decides what an answer will be.

    The index is described by the chunks the store searches (count, highest
    id, total words, scope) and its keyword engine, so the FAISS-era answers
    (whose fingerprint held the FAISS manifest) are never mixed with these.
    """
    snapshot = snapshot or snap.load()
    chunks = keyword_fingerprint(store.conn, store.scope)
    if store.scope.kinds == ("text",):
        # Before 4.2 every chunk was text, so a text-only scope is the search
        # every earlier answer set ran: described as before, its answers stay valid.
        clause, params = where(replace(store.scope, kinds=()))
        chunks["scope"] = [clause, [list(p) for p in params]]
    settings = {
        "record": RECORD_VERSION,
        "snapshot": snapshot["version"],
        "index": {"store": "postgres", "keyword": keyword_engine(store),
                  **{k: chunks[k] for k in ("scope", "count", "max_id", "words")}},
        "provider": config.PROVIDER,
        "stages": config.GROQ_STAGES,
        "temperature": config.GROQ_TEMPERATURE,
        "stage_temperatures": config.GROQ_STAGE_TEMPERATURES,
        "prompts": hashlib.sha256(Path(prompts.__file__).read_text(encoding="utf-8").encode("utf-8")).hexdigest()[:12],
        # The schemas are sent to the model with every structured call (3.2).
        "schemas": hashlib.sha256(Path(schemas.__file__).read_text(encoding="utf-8").encode("utf-8")).hexdigest()[:12],
        "structured_retries": config.STRUCTURED_RETRIES,
        "company_names": config.COMPANY_NAMES,
        "top_k": config.TOP_K,
        "facet_filters": config.FACET_FILTERS,
        "min_similarity": config.MIN_SIMILARITY,
        "keyword_weight": config.KEYWORD_WEIGHT,
        **fusion_settings(),
    }
    if config.EMBED_MODEL != config.MINILM:
        # Only for another model than MiniLM, so the answer sets before 4.6 keep their fingerprints.
        settings["embed_model"] = config.EMBED_MODEL
    if config.RERANKER:
        # Only when on, so the answer sets from before 5.1 keep their fingerprints.
        settings["reranker"] = {"model": config.RERANKER, "candidates": config.RERANK_CANDIDATES,
                                "header": config.RERANK_HEADER}
    if config.MULTI_QUERY:
        # Only when on, so the answer sets from before 5.2 keep their fingerprints.
        settings["multi_query"] = config.MULTI_QUERY_COUNT
    if config.HYDE:
        # Only when on, so the answer sets from before 5.3 keep their fingerprints.
        settings["hyde"] = True
    if (config.MULTI_QUERY or config.HYDE) and config.EXPANSION_POOL != "rrf":
        settings["expansion_pool"] = config.EXPANSION_POOL
    if config.DECOMPOSE:
        # Only when on: the split route (6.1) and its limits.
        settings["decompose"] = {"max_steps": config.DECOMPOSE_MAX_STEPS, "summaries": config.DECOMPOSE_SUMMARIES}
    if config.DECLINE_OUTSIDE_INDEX:
        # Only when on, so the answer sets from before R3 keep their fingerprints.
        settings["decline_outside_index"] = True
    if config.CHEAP_HOST:
        # Only when forced, as for the answer host below.
        settings["cheap_host"] = config.CHEAP_HOST
    if config.ANSWER_HOST:
        # Only when forced, so the fingerprints of Groq-first answer sets stay as they were.
        settings["answer_host"] = config.ANSWER_HOST
    blob = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def history_of(case: golden.GoldenCase) -> list[dict]:
    """The case's earlier turns in the shape the pipeline takes."""
    return [{"question": t.question, "answer": t.answer} for t in case.history]


def answer(case: golden.GoldenCase, store: PgVectorStore, cache_dir: Path, provider=None) -> dict:
    """The pipeline's answer to one case: from the cache, or generated and cached.

    The configured provider unless one is given. Never none: with no provider
    the pipeline skips the classifier and the rewriter, so a follow-up would go
    unrewritten and the evaluation would not measure the pipeline as it runs.
    """
    path = Path(cache_dir) / f"{case.id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    plan = process(case.question, store=store, history=history_of(case), provider=provider or get_provider())
    response = answer_now(plan)
    trace = plan.trace
    record = {
        "case_id": case.id,
        "question": case.question,
        "response": response,
        "contexts": [
            {"chunk_id": c.chunk_id, "accession": c.accession, "start_char": c.start_char,
             "end_char": c.end_char, "text": c.text, "score": score}
            for c, score in plan.sources
        ],
        "intent": trace.intent.name if trace.intent else None,
        "intent_method": trace.intent.method if trace.intent else None,
        "intent_reason": trace.intent.reason if trace.intent else None,
        "rewrite_reason": trace.rewrite.reason if trace.rewrite else None,
        "facets": trace.facets.result.model_dump() if trace.facets and trace.facets.result else None,
        "facets_reason": trace.facets.reason if trace.facets else None,
        "filter": list(trace.filter.filters.accessions) if trace.filter and trace.filter.filters else None,
        "filter_reason": trace.filter.reason if trace.filter else None,
        "route": trace.route.name if trace.route else None,
        "search_query": trace.search_query,
        "search_queries": trace.expansion.queries if trace.expansion else None,
        "hypothetical": trace.hypothetical.passage if trace.hypothetical else None,
        "split": trace.split.record() if trace.split else None,
        "timings": trace.timings,
        "seconds": trace.total_seconds,
        "api_calls": trace.api_calls,
        "answer": trace.answer.model_dump() if trace.answer else None,
        "declined": trace.answer.declined if trace.answer else None,
        "invalid": trace.invalid,
        "usage": trace.usage,
        "tokens": trace.tokens,
        "cost": trace.cost,
        "answered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


KEYWORD_ENGINES = ("bm25", "lakebase")


def keyword_engine(store: PgVectorStore) -> str:
    return "lakebase" if isinstance(store.keyword, LakebaseKeyword) else "bm25"


@contextmanager
def open_store(snapshot: dict | None = None, keyword: str | None = None) -> Iterator[PgVectorStore]:
    """The live index in Neon (DATABASE_URL), scoped to the pinned snapshot's
    filings, so filings the refresh job (2.7) adds never move a score.

    `keyword` picks the keyword half of hybrid search: our CompactBM25 (from
    the disk cache when the chunks are unchanged), or lakebase_text (NEO, 2.6).
    """
    from db import connection

    snapshot = snapshot or snap.load()
    keyword = keyword or config.KEYWORD_ENGINE
    if keyword not in KEYWORD_ENGINES:
        raise ValueError(f"keyword engine is one of {KEYWORD_ENGINES}, not {keyword!r}")
    with connection.connect() as conn:
        conn.autocommit = True
        check_embed_model(conn)
        scope = Filters.snapshot(snapshot)
        engine = (LakebaseKeyword.for_snapshot(conn, snapshot) if keyword == "lakebase"
                  else KeywordIndex.cached(conn, scope)[0])
        store = PgVectorStore(conn, scope=scope, keyword=engine)
        if len(store) == 0:
            raise LookupError("no snapshot chunks in Neon: run  python -m db.ingest --snapshot  (from server/)")
        yield store


def summarize(records: list[dict]) -> dict:
    """What a set of answers cost and how long they took: the 1.7 columns of every eval result.

    `cost_per_query` is None when any answer's cost is unknown (an unpriced
    model, or a call that reported no usage): a mean over the rest would look
    cheaper than the run was.
    """
    if not records:
        raise ValueError("no answers to summarize")
    seconds = np.array([r["seconds"] for r in records], dtype=float)
    costs = [r["cost"] for r in records]
    known = [c for c in costs if c is not None]
    unknown = len(costs) - len(known)
    tokens = {k: float(np.mean([r["tokens"][k] for r in records]))
              for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")}
    return {
        "questions": len(records),
        "cost_per_query": None if unknown else sum(known) / len(known),
        "cost_total": None if unknown else sum(known),
        "cost_unknown": unknown,
        "tokens_per_query": tokens,
        "structured": structured_summary(records),
        "p50_seconds": float(np.percentile(seconds, 50)),
        "p95_seconds": float(np.percentile(seconds, 95)),
        "prices_checked": config.PRICES_CHECKED,
    }


def structured_summary(records: list[dict]) -> dict:
    """How often a reply did not fit its schema: 3.3's *done when* is a rate of about 0.

    `invalid_rate` is invalid replies over every call the structured stages
    made, as metered (an invalid reply was a metered call too).
    `unrecovered` are the replies still invalid after the retry: the stage
    fell back, or the answer could not be given. Records from before 3.3 have
    no `invalid` key and count as none.
    """
    invalid = [event for r in records for event in r.get("invalid", [])]
    valid = sum(1 for r in records for u in r.get("usage", []) if u.get("stage") in STRUCTURED_STAGES)
    by_stage = Counter(event.get("stage", "?") for event in invalid)
    return {
        "invalid_replies": len(invalid),
        "unrecovered": sum(1 for event in invalid if not event.get("retried")),
        "questions_with_invalid": sum(1 for r in records if r.get("invalid")),
        "calls": valid,
        "invalid_rate": len(invalid) / valid if valid else 0.0,
        "invalid_by_stage": dict(by_stage),
        "declined": sum(1 for r in records if r.get("declined")),
    }


#: The stages whose replies are structured since 3.3 (facets since NEO, after 3.3; the split
#: route's plan and figures since 6.1).
STRUCTURED_STAGES = ("classify", "rewrite", "facets", "answer", "decompose", "figures")


def expand(keys: set[tuple]) -> set[tuple]:
    """The periods a filter must cover. No filing reports a fourth quarter on
    its own, so a Q4 question needs that year's 10-K and its Q3 10-Q (ROADMAP
    4.3), and the golden `about` lists all three."""
    out = set(keys)
    for ticker, year, period in keys:
        if period == "Q4":
            out |= {(ticker, year, "FY"), (ticker, year, "Q3")}
    return out


def _fits(asked: tuple, gold: tuple) -> bool:
    """`asked` names `gold`, where a null in `asked` (not said) fits anything."""
    return all(a is None or a == g for a, g in zip(asked, gold))


def facets_summary(cases: list[golden.GoldenCase], records: dict[str, dict]) -> dict:
    """How well the facets read match what each golden question is about.

    - `company`: the same set of companies.
    - `exact`: the same companies, years and periods (Q4 expanded as 4.3 will).
    - `consistent`: nothing read contradicts the golden periods, and each of
      them is named, a null fitting anything. A filter built from these
      would not exclude the filings the answer needs.
    Over the cases whose facets were read (the retrieval route).
    """
    read = [(c, records[c.id]["facets"]) for c in cases if records.get(c.id, {}).get("facets") is not None]
    company = exact = consistent = 0
    misses = []
    for case, facets in read:
        gold = {(p.ticker, p.fiscal_year, p.fiscal_period) for p in case.about}
        asked = expand({(p["ticker"], p["fiscal_year"], p["fiscal_period"]) for p in facets["periods"]})
        same_company = {g[0] for g in gold} == {a[0] for a in asked}
        company += same_company
        exact += asked == gold
        fits = (bool(asked) and all(any(_fits(a, g) for g in gold) for a in asked)
                and all(any(_fits(a, g) for a in asked) for g in gold))
        consistent += fits
        if asked != gold:
            misses.append({"case_id": case.id, "asked": sorted(asked, key=str), "gold": sorted(gold, key=str)})
    n = len(read)
    return {
        "read": n,
        "not_read": len(cases) - n,
        "company": company / n if n else None,
        "exact": exact / n if n else None,
        "consistent": consistent / n if n else None,
        "misses": misses,
    }
