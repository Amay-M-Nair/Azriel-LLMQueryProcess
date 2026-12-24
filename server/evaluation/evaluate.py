"""Run the pipeline over the golden set and write one Results row (ROADMAP 1.8).

    python -m evaluation.evaluate                          # the Baseline row
    python -m evaluation.evaluate --answers-only           # generate answers, judge nothing
    python -m evaluation.evaluate --name "Hybrid (RRF)" --out hybrid_rrf --order 15 --fusion rrf
    python -m evaluation.evaluate --name "Answer at 0.3" --out temp_03 --answer-temperature 0.3 --answer-host bedrock

  1. answer   every case through the pipeline as it runs (answers.py caches each).
  2. retrieve score retrieval against the golden spans (metrics.py). Recall@5 is
              scored on the passages the answer model was given. Recall@10 and
              nDCG@10 come from a top-10 search with the same retriever and the
              same query: above 20,000 chunks the candidate pool grows with k,
              so a top-10 list can order its first five differently. Recall@20
              comes from a top-20 search of its own (NEO, R1): the list a
              reranker (5.1) would re-order, so it shows how much evidence a
              reranker has to work with. It is searched apart so that the
              top-10 scores stay comparable with every earlier row. With the
              sorter on (NEO, "A wide pool and a sorter") nothing is searched
              again: the passages the answer model was given are its ranking.
              XBRL facts are left out of every list, as they always were from
              those searches: a fact has no place in a filing's text.
     score    refusals and figures, from the answers alone (NEO, R2 and R5):
              unanswerable cases declined and answerable cases wrongly declined,
              and whether each answer states the reference's figures (figures.py).
  3. judge    RAGAS on the answerable cases (judge.py). Unanswerable cases are
              left to refusal accuracy (5.4).
  4. write    evaluation/results/{out}.json: every metric as a mean with a 95%
              bootstrap interval, plus $/query and p50/p95 latency (1.7). The
              Results block of ROADMAP.md is re-rendered from it, and the run and
              a trace of every answer go to MLflow (tracking.py, 8.3).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from evaluation import answers, claims, figures, golden, judge, metrics
from evaluation import snapshot as snap
from ingestion.pipeline import retrieve
from utils import config, logs

RESULTS_DIR = config.PROJECT_ROOT / "evaluation" / "results"
SEARCHES_DIR = config.ANSWER_CACHE_DIR.parent / "deep_searches"
DEEP_K = 10
WIDE_K = 20       # recall@20: what a reranker re-orders (NEO, R1)


# --- Retrieval --------------------------------------------------------------------------

def span_ranges(case: golden.GoldenCase) -> list[metrics.Range]:
    return [metrics.Range(s.accession, s.start_char, s.end_char) for s in case.spans]


def chunk_ranges(contexts: list[dict]) -> list[metrics.Range | None]:
    """Each retrieved chunk as a stretch of its filing; None if it was never located in it."""
    return [metrics.Range(c["accession"], c["start_char"], c["end_char"])
            if c.get("accession") and 0 <= c["start_char"] < c["end_char"] else None
            for c in contexts]


def _located(ranges: list[metrics.Range | None]) -> list[metrics.Range]:
    # An unlocated chunk keeps its rank as a miss: a range that covers nothing.
    return [r if r is not None else metrics.Range("", 0, 1) for r in ranges]


def passages_of(record: dict) -> list[dict]:
    """The filing passages the answer model was given, in order, without the XBRL facts among them. Until the sorter
    the facts came after every passage, so leaving them out changes no earlier score."""
    return [c for c in record["contexts"] if c.get("kind") != "fact"]


def deep_contexts(store, record: dict, k: int = DEEP_K) -> list[dict]:
    """The top `k` (10 unless asked) for the same query and the same filter (4.3),
    or the same split searches (6.1), or nothing when the pipeline did not retrieve."""
    if record["route"] not in ("retrieval", "decompose") or not record["contexts"]:
        return []
    if record.get("sorting"):
        return [{key: c[key] for key in ("accession", "start_char", "end_char")} for c in passages_of(record)[:k]]
    from db.store import Filters

    if record["route"] == "decompose":
        # The split route's own searches, each step in its filing, interleaved (6.1).
        from backend import decompose

        steps = [(s["question"], Filters(accessions=tuple(s["filter"])) if s["filter"] else None)
                 for s in record["split"]["steps"]]
        return [{"accession": c.accession, "start_char": c.start_char, "end_char": c.end_char}
                for c, _score in decompose.search(store, steps, k)[1]]

    narrowed = Filters(accessions=tuple(record["filter"])) if record.get("filter") else None
    # The same expansion the answer was searched with (5.2, 5.3), or the scores would be another search's.
    more = {"queries": record.get("search_queries") or (), "passage": record.get("hypothetical")}
    return [{"accession": c.accession, "start_char": c.start_char, "end_char": c.end_char}
            for c, _score in retrieve(store, record["search_query"], k=k, filters=narrowed, **more)]


def searches_of(store, case_id: str, record: dict, folder: Path) -> tuple[list[dict], list[dict]]:
    """The top-10 and top-20 searches behind one case's retrieval scores, saved in the answer set's `folder` as each is
    done, so a run that loses its network does not start again (8.2). A record that asks for another search is
    searched again. Only where the passages lie is saved: the scores always use the golden spans as they are now."""
    if record.get("sorting"):
        return deep_contexts(store, record), deep_contexts(store, record, k=WIDE_K)      # its own passages, no search
    asked = [record.get(key) for key in ("route", "search_query", "search_queries", "hypothetical", "filter", "split")]
    described = json.dumps([asked, bool(record["contexts"]), DEEP_K, WIDE_K], sort_keys=True)
    asked = hashlib.sha256(described.encode("utf-8")).hexdigest()
    path = folder / f"{case_id}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["asked"] == asked:
            return saved["deep"], saved["wide"]
    deep, wide = deep_contexts(store, record), deep_contexts(store, record, k=WIDE_K)
    folder.mkdir(parents=True, exist_ok=True)
    half = path.with_suffix(".part")
    half.write_text(json.dumps({"asked": asked, "deep": deep, "wide": wide}), encoding="utf-8")
    half.replace(path)          # never half a file under the real name
    return deep, wide


RECONNECT_TRIES = 8


def searched_again(store, search, case_id: str):
    """`search()`, connecting to Neon again if it drops the session, as it does now
    and then on a long run (5.1). The answers are cached, so nothing else is redone."""
    import psycopg

    from db import connection

    for attempt in range(1, RECONNECT_TRIES + 1):
        try:
            return search()
        except psycopg.OperationalError as error:
            if attempt == RECONNECT_TRIES:
                raise
            print(f"  connection lost on {case_id} ({str(error).splitlines()[0]}); reconnecting", flush=True)
            time.sleep(5 * attempt)
            try:
                fresh = connection.connect()
            except psycopg.OperationalError as down:
                # The host itself can stop resolving for a minute (6.1's third run): try again next round.
                print(f"  reconnect failed ({str(down).splitlines()[0]}); trying again", flush=True)
                continue
            fresh.autocommit = True
            for holder in (store, store.keyword):
                if holder is not None and hasattr(holder, "conn"):
                    holder.conn = fresh


def retrieval_scores(case: golden.GoldenCase, record: dict, deep: list[dict],
                     wide: list[dict] | None = None) -> dict[str, float]:
    """Recall@5 on what the answer model saw; recall@10, MRR and nDCG@10 on the top 10;
    recall@20 on the top 20, when it is given."""
    spans = span_ranges(case)
    seen = _located(chunk_ranges(passages_of(record)))
    ranked = _located(chunk_ranges(deep))
    five = metrics.score_question(seen, spans, ks=(5,))
    ten = metrics.score_question(ranked, spans, ks=(10,))
    out = {"recall_at_5": five["recall_at_5"], "recall_at_10": ten["recall_at_10"],
           "reciprocal_rank": ten["reciprocal_rank"], "ndcg_at_10": ten["ndcg_at_10"]}
    if wide is not None:
        out["recall_at_20"] = metrics.score_question(_located(chunk_ranges(wide)), spans, ks=(20,))["recall_at_20"]
    return out


# --- Refusals and figures (NEO, R2 and R5) ---------------------------------------------

def refusals(cases: list[golden.GoldenCase], records: dict[str, dict]) -> dict:
    """Refusals as two numbers, never one (R2).

    - `refusal_accuracy`: the unanswerable cases declined (ROADMAP 5.4's "refusal
      accuracy", the "Correct refusals" column).
    - `wrong_refusal_rate`: the answerable cases declined. Alone, the first number
      would read 100% for a pipeline that declines everything.
    Only a declined answer counts as a refusal; a clarify message does not.
    `declines_worded` counts the declines whose text opens "The filing does not say" (5.4).
    """
    from backend import refusal

    unanswerable = [c for c in cases if not c.spans]
    answerable = [c for c in cases if c.spans]
    declined = {c.id for c in cases if records[c.id].get("declined")}
    return {
        "unanswerable": len(unanswerable),
        "unanswerable_declined": sum(c.id in declined for c in unanswerable),
        "answerable": len(answerable),
        "answerable_declined": sum(c.id in declined for c in answerable),
        "wrongly_declined": sorted(c.id for c in answerable if c.id in declined),
        "wrongly_answered": sorted(c.id for c in unanswerable if c.id not in declined),
        "declines": len(declined),
        "declines_worded": sum((records[i].get("response") or "").startswith(refusal.OPENING) for i in declined),
    }


# --- Aggregation ------------------------------------------------------------------------

def with_ci(values: list[float | None]) -> dict:
    """{"value", "ci", "n"} over the values that exist (None and NaN are left out, and n says so)."""
    data = np.array([np.nan if v is None else v for v in values], dtype=float)
    value, low, high = metrics.bootstrap_ci(data)
    return {"value": value, "ci": [low, high], "n": int(np.sum(~np.isnan(data)))}


def by_type(cases: list[golden.GoldenCase], per_case: dict[str, dict], names: list[str]) -> dict:
    """Each metric's mean per question type, for finding where the pipeline fails."""
    out = {}
    for t in sorted({c.type.value for c in cases}):
        ids = [c.id for c in cases if c.type.value == t]
        row = {"n": len(ids)}
        for name in names:
            vals = [per_case[i].get(name) for i in ids]
            vals = [v for v in vals if v is not None and not np.isnan(v)]
            row[name] = float(np.mean(vals)) if vals else None
        out[t] = row
    return out


def commit() -> tuple[str, bool]:
    """The commit the run measured, and whether the working tree had changes on top."""
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.REPO_ROOT, text=True).strip()
        # Tracked files only: an untracked file (this run's own results file, say) is
        # not code the run imported.
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "server"],
                                             cwd=config.REPO_ROOT, text=True).strip())
        return head, dirty
    except (OSError, subprocess.CalledProcessError):
        return "", True


def build_result(name: str, order: int, cases: list[golden.GoldenCase], records: dict[str, dict],
                 retrieval: dict[str, dict], grades: dict[str, dict], judge_name: str | None,
                 snapshot: dict, answer_set: str, judge_errors: list[dict] = ()) -> dict:
    """The results file: what the Results table reads, and the detail behind it.

    A case counts as judged only if every metric was graded without an error.
    """
    answerable = judge.answerable(cases)
    errored = {e["case_id"] for e in judge_errors}
    figure_scores = {c.id: figures.scores(c, records[c.id]) for c in answerable}
    per_case = {c.id: {**retrieval.get(c.id, {}), **grades.get(c.id, {}), **figure_scores.get(c.id, {}),
                       "declined": bool(records[c.id].get("declined"))} for c in cases}
    retrieval_names = ["recall_at_5", "recall_at_10", "reciprocal_rank", "ndcg_at_10"]
    if any("recall_at_20" in retrieval.get(c.id, {}) for c in answerable):
        retrieval_names.append("recall_at_20")
    out_metrics = {}
    for key in retrieval_names:
        out_metrics["mrr" if key == "reciprocal_rank" else key] = with_ci(
            [retrieval[c.id].get(key) for c in answerable])
    if grades:
        for m in judge.METRICS:
            out_metrics[m] = with_ci([grades.get(c.id, {}).get(m) for c in answerable])
    refused = refusals(cases, records)
    if refused["unanswerable"]:
        out_metrics["refusal_accuracy"] = with_ci(
            [float(not c.spans and bool(records[c.id].get("declined"))) for c in cases if not c.spans])
    out_metrics["wrong_refusal_rate"] = with_ci([float(bool(records[c.id].get("declined"))) for c in answerable])
    out_metrics["figure_recall"] = with_ci([figure_scores[c.id]["figure_recall"] for c in answerable])
    out_metrics["multi_hop_pass"] = with_ci([figure_scores[c.id].get("multi_hop_pass") for c in answerable
                                             if c.type.value == figures.MULTI_HOP_TYPE])
    # 7.1: how many claims an answer makes, and the share that state two or more figures.
    for c in cases:
        per_case[c.id].update(claims.scores(records[c.id]))
    out_metrics["claims_per_answer"] = with_ci([per_case[c.id]["claims"] for c in answerable])
    out_metrics["compound_claim_rate"] = with_ci([per_case[c.id]["compound_claim_rate"] for c in answerable])
    # 7.4: the share of an answer's claims its verdict marks unsupported, when the pipeline gave one.
    for c in cases:
        event = records[c.id].get("verdict") or {}
        marks = [m["status"] for m in event.get("claims", [])]
        per_case[c.id]["unsupported_claim_rate"] = marks.count("unsupported") / len(marks) if marks else None
    if any(per_case[c.id]["unsupported_claim_rate"] is not None for c in answerable):
        out_metrics["unsupported_claim_rate"] = with_ci([per_case[c.id]["unsupported_claim_rate"] for c in answerable])
    verdicts = Counter((records[c.id].get("verdict") or {}).get("verdict") for c in cases)
    cost = answers.summarize([records[c.id] for c in cases])
    out_metrics["cost_per_query"] = cost["cost_per_query"]
    out_metrics["p50_seconds"] = cost["p50_seconds"]
    out_metrics["p95_seconds"] = cost["p95_seconds"]
    head, dirty = commit()
    answer_models = Counter(u["model"] for r in records.values() for u in r["usage"] if u.get("stage") == "answer")
    return {
        "configuration": name,
        "order": order,
        "date": datetime.now(timezone.utc).date().isoformat(),
        "timestamp": int(time.time()),
        "commit": head,
        "uncommitted_changes": dirty,
        "snapshot": f"v{snapshot['version']}",
        "answers": answer_set,
        "judge": judge_name,
        "questions": {"all": len(cases), "answerable": len(answerable),
                      "judged": sum(1 for c in answerable if c.id in grades and c.id not in errored)},
        "judge_errors": [{"case_id": e["case_id"], "metric": e["metric"], "error": e["error"]}
                         for e in judge_errors],
        "metrics": out_metrics,
        "cost": cost,
        "structured": cost["structured"],
        "facets": answers.facets_summary(cases, records),
        "routes": dict(Counter(r["route"] for r in records.values())),
        "verdicts": {k: v for k, v in verdicts.items() if k},
        "after_seconds": answers.after_summary([records[c.id] for c in cases]),
        "refusals": refused,
        "answer_models": dict(answer_models),
        "answer_hosts": answer_hosts(records),
        "by_type": by_type(answerable, per_case, retrieval_names + ["figure_recall", "compound_claim_rate", "declined"]
                           + (list(judge.METRICS) if grades else [])),
        "per_case": per_case,
    }


def answer_hosts(records: dict[str, dict]) -> dict[str, int]:
    """How many answers each host wrote, from each answer's last answer call (NEO D10).

    Records from before the Bedrock fallback name no host: they all came from Groq.
    An answer with no answer call (a chat reply) is not counted.
    """
    hosts = Counter()
    for r in records.values():
        calls = [u for u in r["usage"] if u.get("stage") == "answer"]
        if calls:
            hosts[calls[-1].get("host", "groq")] += 1
    return dict(hosts)


# --- The run ----------------------------------------------------------------------------

def warm_up(store) -> None:
    """Load the embedder and the index before anything is timed.

    The first retrieval takes about 16 s while models load; timing it would
    put start-up, not the pipeline, into p95.
    """
    retrieve(store, "warm-up query", k=1)


RATE_LIMIT_WAIT = 60      # seconds; Groq's limits are per minute
RATE_LIMIT_TRIES = 10


def degraded(record: dict) -> str | None:
    """Why an answer did not run the pipeline as configured, or None if it did.

    The classifier and the rewriter swallow a failed call and fall back to
    rules, so a rate limit there leaves an answer that looks normal but was
    made on a lesser path.
    """
    if "call failed" in (record.get("intent_reason") or ""):
        return f"the classifier call failed ({record['intent_reason']})"
    if record.get("rewrite_reason") == "rewrite call failed":
        return "the rewrite call failed"
    return None


def answer_one(case, store, answer_dir, sleep=time.sleep) -> dict:
    """One case's answer, as the pipeline runs it.

    Groq's per-minute rate limit is waited out, whether it stopped the answer
    or quietly degraded the classifier or the rewriter. A degraded answer is
    thrown away and made again.
    """
    from backend.providers.base import ProviderError

    for attempt in range(RATE_LIMIT_TRIES):
        try:
            record = answers.answer(case, store, answer_dir)
        except ProviderError as exc:
            if "rate limit" not in str(exc).lower() or attempt == RATE_LIMIT_TRIES - 1:
                raise
            print(f"  rate limited; waiting {RATE_LIMIT_WAIT}s", flush=True)
            sleep(RATE_LIMIT_WAIT)
            continue
        why = degraded(record)
        if why is None:
            return record
        (answer_dir / f"{case.id}.json").unlink(missing_ok=True)
        if attempt == RATE_LIMIT_TRIES - 1:
            raise RuntimeError(f"{case.id}: {why}, {RATE_LIMIT_TRIES} times")
        print(f"  {why}; waiting {RATE_LIMIT_WAIT}s and answering again", flush=True)
        sleep(RATE_LIMIT_WAIT)
    raise AssertionError("unreachable")


def answer_all(cases, store, answer_dir) -> dict[str, dict]:
    records = {}
    for i, case in enumerate(cases, 1):
        cached = (answer_dir / f"{case.id}.json").exists()
        records[case.id] = answer_one(case, store, answer_dir)
        r = records[case.id]
        cost = "?" if r["cost"] is None else f"${r['cost']:.5f}"
        took = "cached" if cached else f"{r['seconds']:5.1f}s {cost}"
        print(f"  [{i:3}/{len(cases)}] {case.id:44} {r['route']:9} {took}", flush=True)
    return records


def judge_all(cases, records) -> tuple[dict[str, dict], str, judge.GradeReport]:
    samples = [judge.sample_for(c, records[c.id]) for c in judge.answerable(cases)]
    metric_set, calls = judge.make_judge()
    name = judge.judge_name()
    cache = judge.ScoreCache(config.JUDGE_CACHE_DIR / "scores.jsonl")
    done = [0]

    def progress(message):
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"  graded {done[0]} so far ({message})", flush=True)

    report = asyncio.run(judge.grade(samples, metric_set, cache, name, calls, on_progress=progress))
    return report.scores(), name, report


MODELS = {"120b": config.GROQ_MODEL, "20b": config.GROQ_CHEAP_MODEL}
EFFORTS = ("low", "medium", "high")


def stage_setting(text: str) -> tuple[str, str, str]:
    """"answer=20b:medium" -> ("answer", model, "medium"), for `--stage`."""
    try:
        stage, rest = text.split("=", 1)
        model, effort = rest.split(":", 1)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not STAGE=MODEL:EFFORT") from None
    if stage not in config.GROQ_STAGES:
        raise argparse.ArgumentTypeError(f"unknown stage {stage!r}; one of {', '.join(config.GROQ_STAGES)}")
    if model not in MODELS or effort not in EFFORTS:
        raise argparse.ArgumentTypeError(f"{text!r}: the model is 120b or 20b, the effort low, medium or high")
    return stage, MODELS[model], effort


def staged(stages: dict, settings: list[tuple[str, str, str]], all_120b: bool = False) -> dict:
    """The stage table for this run: every stage on 120b first if asked, then each `--stage`."""
    out = {stage: ((config.GROQ_MODEL if all_120b else model), effort) for stage, (model, effort) in stages.items()}
    for stage, model, effort in settings:
        out[stage] = (model, effort)
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="Baseline (current pipeline)", help="the Results row's label")
    parser.add_argument("--out", default="baseline", help="results file name, without .json")
    parser.add_argument("--order", type=int, default=0, help="the row's position in the Results table")
    parser.add_argument("--answers-only", action="store_true", help="generate answers and stop")
    parser.add_argument("--no-judge", action="store_true", help="write the row without RAGAS")
    parser.add_argument("--keyword", choices=answers.KEYWORD_ENGINES, default=config.KEYWORD_ENGINE,
                        help="the keyword half of hybrid search (NEO, 2.6)")
    parser.add_argument("--fusion", choices=("blend", "rrf"), default=config.HYBRID_FUSION,
                        help="how hybrid search fuses its halves (4.5); the answer fingerprint records it")
    parser.add_argument("--answer-host", choices=("bedrock",),
                        help="answer every gpt-oss-120b call on Bedrock, not Groq first (4.5)")
    parser.add_argument("--cheap-host", choices=("bedrock",),
                        help="every gpt-oss-20b call on Bedrock, not Groq first (6.2); the fingerprint records it")
    parser.add_argument("--stage", action="append", default=[], type=stage_setting, metavar="STAGE=MODEL:EFFORT",
                        help="one stage's model (120b or 20b) and effort for this run, e.g. answer=20b:medium "
                             "or decompose=120b:medium; repeatable (6.2); the fingerprint records the stages")
    parser.add_argument("--max-tokens", type=int,
                        help="raise the reply cap (reasoning included); high effort can need more than the default."
                             " Not in the answer fingerprint: the model never sees the cap, so it only decides"
                             " whether a long reply finishes, and an unfinished one is never cached")
    parser.add_argument("--all-120b", action="store_true",
                        help="every stage on gpt-oss-120b, each at its own effort (6.2)")
    parser.add_argument("--answer-temperature", type=float,
                        help="the answer stage's temperature for this run (NEO, R6; 6.2); "
                             "the answer fingerprint records it")
    parser.add_argument("--top-k", type=int,
                        help="how many passages the answer model is given for this run (NEO, 5.x top 20); "
                             "recall@5 is still scored on the first 5; the answer fingerprint records it")
    parser.add_argument("--hyde", action="store_true",
                        help="search with a hypothetical passage beside the question, the reranker over every "
                             "candidate (5.3); the answer fingerprint records it")
    args = parser.parse_args(argv)
    if args.hyde:
        config.HYDE, config.EXPANSION_POOL = True, "union"
    if args.top_k is not None:
        config.TOP_K = args.top_k
    if args.answer_temperature is not None:
        config.GROQ_STAGE_TEMPERATURES = {**config.GROQ_STAGE_TEMPERATURES, "answer": args.answer_temperature}
    config.HYBRID_FUSION = args.fusion
    config.ANSWER_HOST = args.answer_host
    config.CHEAP_HOST = args.cheap_host
    if args.max_tokens is not None:
        config.GROQ_MAX_TOKENS = args.max_tokens
    config.GROQ_STAGES = staged(config.GROQ_STAGES, args.stage, args.all_120b)
    logs.setup()
    snapshot = snap.load()
    with answers.open_store(snapshot, args.keyword) as store:
        return run(args, snapshot, store)


def run(args, snapshot: dict, store) -> int:
    # Every answer from its stage's own model. In the app a busy model falls back
    # to the next; here that would make the score depend on rate-limit timing
    # (it did: one baseline answer came from 20b), so a busy model is waited out.
    config.GROQ_FALLBACK_MODELS = []
    # The same model on Bedrock is not a different answerer, so it stays (NEO D10,
    # kept by the owner on 2026-12-05 after weighing the JSON-mode difference):
    # a per-minute Groq limit is waited out, and only the daily cap sends answers
    # there. Each result records which host wrote each answer (`answer_hosts`).
    config.BEDROCK_AFTER_WAIT = config.GROQ_MAX_WAIT

    cases = golden.load(golden.GOLDEN)
    settings = answers.settings_of(store, snapshot)      # saved with the row, and an MLflow run's parameters (8.3)
    answer_set = answers.fingerprint(store, snapshot)
    answer_dir = config.ANSWER_CACHE_DIR / answer_set
    print(f"{len(cases)} cases, snapshot v{snapshot['version']}, {len(store)} chunks in Neon "
          f"({args.keyword} keywords), answers {answer_set}", flush=True)

    warm_up(store)
    started = time.monotonic()
    print("answering", flush=True)
    records = answer_all(cases, store, answer_dir)
    print(f"answered in {time.monotonic() - started:.0f}s", flush=True)
    if args.answers_only:
        return 0

    print("scoring retrieval", flush=True)
    retrieval = {c.id: searched_again(store, lambda: retrieval_scores(
                     c, records[c.id], *searches_of(store, c.id, records[c.id], SEARCHES_DIR / answer_set)), c.id)
                 for c in judge.answerable(cases)}

    grades, judge_name, report = {}, None, None
    if not args.no_judge:
        print(f"judging {len(judge.answerable(cases))} answerable cases", flush=True)
        grades, judge_name, report = judge_all(cases, records)
        print(f"  {len(report.rows)} grades: {report.cache_hits} from cache, {report.judge_calls} judge calls, "
              f"{len(report.errors)} errors", flush=True)
        for row in report.errors:
            print(f"  ERROR {row['case_id']} / {row['metric']}: {row['error'][:300]}", flush=True)

    result = build_result(args.name, args.order, cases, records, retrieval, grades, judge_name,
                          snapshot, answer_set, report.errors if report else [])
    result["settings"] = settings
    path = RESULTS_DIR / f"{args.out}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")

    from evaluation import tracking

    tracking.publish(args.out, traces=True)

    m = result["metrics"]
    show = lambda k, f: "—" if m.get(k) is None or (isinstance(m[k], dict) and np.isnan(m[k]["value"])) \
        else (f.format(m[k]["value"]) + f" [{f.format(m[k]['ci'][0])}–{f.format(m[k]['ci'][1])}]"
              if isinstance(m[k], dict) else f.format(m[k]))
    print(f"\n{args.name} -> {path.name}")
    for key in ("recall_at_5", "recall_at_10", "recall_at_20", "mrr", "ndcg_at_10",
                *(judge.METRICS if grades else ()), "figure_recall", "multi_hop_pass"):
        print(f"  {key:20} {show(key, '{:.3f}')}")
    r = result["refusals"]
    print(f"  refusals: unanswerable declined {r['unanswerable_declined']}/{r['unanswerable']}, "
          f"answerable wrongly declined {r['answerable_declined']}/{r['answerable']}")
    print(f"  {'$/query':20} {show('cost_per_query', '${:.5f}')}")
    print(f"  {'p50 / p95':20} {show('p50_seconds', '{:.1f}s')} / {show('p95_seconds', '{:.1f}s')}")
    print(f"  routes {result['routes']}; answer models {result['answer_models']}; "
          f"hosts {result['answer_hosts']}")
    s, f = result["structured"], result["facets"]
    print(f"  invalid replies {s['invalid_replies']} of {s['calls']} calls; declined {s['declined']}")
    if f["read"]:
        print(f"  facets read {f['read']}: company {f['company']:.0%}, exact {f['exact']:.0%}, "
              f"consistent {f['consistent']:.0%}")
    if result["uncommitted_changes"]:
        print("  NOTE: server/ had uncommitted changes; the row names a commit that is not exactly what ran")
    return 1 if report and report.errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
