"""The pipeline's answers to golden-set questions, generated once and kept."""

from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from backend import filters, guards, sorter
from backend.llm import get_provider
from backend.query_processor import answer_now, process
from db.keyword import LakebaseKeyword
from db.store import Filters, PgVectorStore, check_embed_model, where
from evaluation import golden
from evaluation import snapshot as snap
import schemas
from utils import config, prompts


#: Bumped when what an answer record holds, or how it is produced, changes.
RECORD_VERSION = 8
#: Bumped when how facts are worded or picked changes (`backend.facts`).
FACTS_VERSION = "3"


def digest(module) -> str:
    """A module's code and strings, whatever its comments say."""
    code = ast.dump(ast.parse(Path(module.__file__).read_text(encoding="utf-8")))
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]


def settings_of(store: PgVectorStore, snapshot: dict | None = None) -> dict:
    """Everything that decides what an answer will be: what `fingerprint` hashes, and an MLflow run's parameters."""
    snapshot = snapshot or snap.load()
    clause, params = where(store.scope)
    count, top, words = store.conn.execute(
        f"SELECT count(*), coalesce(max(id), 0), coalesce(sum(words), 0) FROM chunks{clause}", params).fetchone()
    facts, top_fact = store.conn.execute("SELECT count(*), coalesce(max(id), 0) FROM facts").fetchone()
    return {
        "record": RECORD_VERSION,
        "snapshot": snapshot["version"],
        "index": {"chunks": count, "max_id": top, "words": int(words), "embed_model": config.EMBED_MODEL,
                  "min_similarity": config.MIN_SIMILARITY, "keyword_weight": config.KEYWORD_WEIGHT},
        "stages": config.GROQ_STAGES,
        "stage_temperatures": config.GROQ_STAGE_TEMPERATURES,
        "prompts": digest(prompts),
        "schemas": digest(schemas),           # sent to the model with every structured call
        "structured_retries": config.STRUCTURED_RETRIES,
        "company_names": config.COMPANY_NAMES,
        "top_k": config.TOP_K,
        "sorter": {"version": sorter.VERSION, "pool": config.SORT_POOL,
                   "facts": [config.FACT_POOL, config.FACT_STEP_POOL]},
        "hyde": config.HYDE,
        "decompose": config.DECOMPOSE and config.DECOMPOSE_MAX_STEPS,
        "facts": config.FACTS and {"version": FACTS_VERSION, "k": config.FACT_K, "step_k": config.FACT_STEP_K,
                                   "candidates": config.FACT_CANDIDATES, "stored": facts, "max_id": top_fact},
        "decline_outside_index": config.DECLINE_OUTSIDE_INDEX,
        "periods": filters.VERSION,
        "guards": {"version": guards.VERSION, "on": sorted(config.GUARDS)},
        "hosts": [config.ANSWER_HOST, config.CHEAP_HOST],
    }


def fingerprint(store: PgVectorStore, snapshot: dict | None = None) -> str:
    """A short hash of `settings_of`: the name of the answer set these settings make."""
    blob = json.dumps(settings_of(store, snapshot), sort_keys=True, default=str)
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
    record = {"case_id": case.id, **plan.trace.record(response), "question": case.question,
              "answered_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


@contextmanager
def open_store(snapshot: dict | None = None) -> Iterator[PgVectorStore]:
    """The live index in Neon, scoped to the pinned snapshot's filings, so a refresh never moves a score."""
    from db import connection

    snapshot = snapshot or snap.load()
    with connection.connect() as conn:
        conn.autocommit = True
        check_embed_model(conn)
        store = PgVectorStore(conn, scope=Filters.snapshot(snapshot), keyword=LakebaseKeyword.for_snapshot(conn, snapshot))
        if len(store) == 0:
            raise LookupError("no snapshot chunks in Neon: run  python -m db.ingest --snapshot  (from server/)")
        yield store


def after_summary(records: list[dict]) -> dict:
    """p50 and p95 of the time spent after each answer was sent (the verdict)."""
    after = np.array([r["after_seconds"] for r in records if r.get("after_seconds")], dtype=float)
    if not len(after):
        return {"p50": None, "p95": None, "n": 0}
    return {"p50": float(np.percentile(after, 50)), "p95": float(np.percentile(after, 95)), "n": int(len(after))}


def summarize(records: list[dict]) -> dict:
    """What a set of answers cost and how long they took. `cost_per_query` is None when any answer's cost is unknown: a
    mean over the rest would look cheaper than the run was."""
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
    """How often a reply did not fit its schema."""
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


STRUCTURED_STAGES = ("classify", "rewrite", "facets", "answer", "decompose", "figures", "sort")


def expand(keys: set[tuple]) -> set[tuple]:
    """The periods a filter must cover: a Q4 question needs that year's 10-K and its Q3 10-Q too, as the golden `about`
    lists."""
    out = set(keys)
    for ticker, year, period in keys:
        if period == "Q4":
            out |= {(ticker, year, "FY"), (ticker, year, "Q3")}
    return out


def _fits(asked: tuple, gold: tuple) -> bool:
    """`asked` names `gold`, where a null in `asked` (not said) fits anything."""
    return all(a is None or a == g for a, g in zip(asked, gold))


def facets_summary(cases: list[golden.GoldenCase], records: dict[str, dict]) -> dict:
    """How well the facets read match what each golden question is about: `company` (the same companies), `exact` (the
    same years and periods too) and `consistent` (nothing read contradicts the golden periods, and each is named, a null
    fitting anything)."""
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
