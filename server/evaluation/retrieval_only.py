"""Retrieval-only comparisons: a change to search, measured for free.

    python -m evaluation.retrieval_only tables     (4.2: + table chunks)
    python -m evaluation.retrieval_only filters    (4.3: + the facets' filters)
    python -m evaluation.retrieval_only rrf        (4.5: RRF in place of the blend)
    python -m evaluation.retrieval_only rerank     (5.1: the fp32 cross-encoder, top 20 -> 5)
    python -m evaluation.retrieval_only rerank-int8  (5.1: the same, int8)
    ... --answers 2bd778d97b6f                     (which cached answer set to read)

Every answerable golden case is searched again with the exact query its
cached answer searched with (the record's `search_query`), once as search runs
today and once with the change, and both are scored against the golden spans
as the evaluation scores retrieval. No model is called: the filters variant
reads the facets the cached answer recorded. The rrf and rerank variants
search both ways within the filter each cached answer recorded (4.3), as the
pipeline does. The rerank variants also time the reranker: seconds per
question and per (question, passage) pair, on RERANKER_THREADS threads.

Recall@5 comes from a top-5 search (what the answer model would be given), the
rest from a top-10 search, as in `evaluation.evaluate`. As a check, the
unchanged search's top 5 must equal the passages the cached answers were given.

Writes evaluation/results/{table_chunks,facet_filters_retrieval,hybrid_rrf_retrieval,
reranker_retrieval,reranker_int8_retrieval}.json, a
retrieval-only Results row with its paired differences, overall and by type.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psycopg

from backend.filters import filters_for
from db.keyword import LakebaseKeyword
from db.store import Filters, PgVectorStore
from evaluation import answers, golden, judge, metrics
from evaluation import snapshot as snap
from evaluation.evaluate import RESULTS_DIR, _located, by_type, chunk_ranges, commit, span_ranges, with_ci
from ingestion.pipeline import retrieve
from schemas import QueryFacets
from utils import config, logs

NAMES = ["recall_at_5", "recall_at_10", "reciprocal_rank", "ndcg_at_10"]
VARIANTS = {  # name: (Results row, results file, order)
    "tables": ("Text + table chunks (retrieval only)", "table_chunks", 7),
    "filters": ("Metadata filters (retrieval only)", "facet_filters_retrieval", 9),
    "rrf": ("Hybrid: RRF (retrieval only)", "hybrid_rrf_retrieval", 14),
    "rerank": ("Reranker fp32, top 20 -> 5 (retrieval only)", "reranker_retrieval", 26),
    "rerank-int8": ("Reranker int8, top 20 -> 5 (retrieval only)", "reranker_int8_retrieval", 27),
}
RECONNECT_TRIES = 4
RERANKERS = {"rerank": "reranker", "rerank-int8": "reranker-int8"}


def scores(case: golden.GoldenCase, top5: list, top10: list) -> dict[str, float]:
    spans = span_ranges(case)
    five = metrics.score_question(_located(chunk_ranges(top5)), spans, ks=(5,))
    ten = metrics.score_question(_located(chunk_ranges(top10)), spans, ks=(10,))
    return {"recall_at_5": five["recall_at_5"], "recall_at_10": ten["recall_at_10"],
            "reciprocal_rank": ten["reciprocal_rank"], "ndcg_at_10": ten["ndcg_at_10"]}


def search(store, query: str, k: int, filters=None, rerank: bool = False) -> list:
    """Search as it ran for the cached answers (no reranker), or with `config.RERANKER`."""
    return [c for c, _ in retrieve(store, query, k=k, filters=filters, rerank=rerank)]


def rerank_timing(done: dict[str, dict]) -> dict:
    """What the reranker adds to a question: each question's two reranks (top 5, top 10)
    score the same 20 candidates, so a question's cost is half their time."""
    timed = [e for e in done.values() if e.get("pairs")]
    seconds, pairs = sum(e["rerank_seconds"] for e in timed), sum(e["pairs"] for e in timed)
    per_question = [e["rerank_seconds"] / 2 for e in timed]
    return {"model": config.RERANKER, "candidates": config.RERANK_CANDIDATES, "threads": config.RERANKER_THREADS,
            "pairs": pairs, "ms_per_pair": 1000 * seconds / max(pairs, 1),
            "p50_seconds": float(np.percentile(per_question, 50)) if per_question else 0.0,
            "p95_seconds": float(np.percentile(per_question, 95)) if per_question else 0.0}


def progress_file(out: str, answers_name: str) -> Path:
    """Each question's scores as it finishes, so a run cut short (Neon drops a long
    session now and then) picks up where it stopped. Removed once the run completes."""
    return config.DATA_DIR / "retrieval_only" / f"{out}_{answers_name}.jsonl"


def ranges(chunks) -> list[dict]:
    return [{"accession": c.accession, "start_char": c.start_char, "end_char": c.end_char} for c in chunks]


def main(argv: list[str] | None = None) -> int:
    from db import connection

    parser = argparse.ArgumentParser(prog="python -m evaluation.retrieval_only", description=__doc__.split("\n\n")[0])
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--answers", help="the cached answer set to read (default: today's fingerprint)")
    args = parser.parse_args(argv)
    logs.setup()
    snapshot = snap.load()
    cases = judge.answerable(golden.load(golden.GOLDEN))
    with connection.connect() as conn:
        conn.autocommit = True
        scope = Filters.snapshot(snapshot)
        keyword = LakebaseKeyword.for_snapshot(conn, snapshot, kinds=("text",))
        fusion = "blend" if args.variant == "rrf" else None
        text = PgVectorStore(conn, scope=scope, keyword=keyword, kinds=("text",), fusion=fusion)
        if args.variant == "tables":
            both = ("text", "table")
            changed = PgVectorStore(conn, scope=scope, kinds=both,
                                    keyword=LakebaseKeyword.for_snapshot(conn, snapshot, kinds=both))
        elif args.variant == "rrf":
            changed = PgVectorStore(conn, scope=scope, keyword=keyword, kinds=("text",), fusion="rrf")
        else:
            changed = text
        answer_dir = config.ANSWER_CACHE_DIR / (args.answers or answers.fingerprint(text, snapshot))
        reranked = args.variant in RERANKERS
        if reranked:
            from vectorstore import reranker

            config.RERANKER = RERANKERS[args.variant]
            reranker.model(config.RERANKER)            # load before anything is timed
        print(f"{len(cases)} answerable cases, {len(text)} text chunks; answers {answer_dir.name}", flush=True)

        per = {"before": {}, "after": {}}
        saved = progress_file(VARIANTS[args.variant][1], answer_dir.name)
        saved.parent.mkdir(parents=True, exist_ok=True)
        lines = saved.read_text(encoding="utf-8").splitlines() if saved.exists() else []
        done = {e["id"]: e for e in map(json.loads, lines)}
        if done:
            print(f"  {len(done)} question(s) already searched in an earlier, interrupted run: kept", flush=True)
        started = time.monotonic()
        for n, case in enumerate(cases, 1):
            if n % 10 == 0:
                print(f"  searched {n} of {len(cases)} ({time.monotonic() - started:.0f}s)", flush=True)
            if case.id in done:
                per["before"][case.id], per["after"][case.id] = done[case.id]["before"], done[case.id]["after"]
                continue
            path = answer_dir / f"{case.id}.json"
            if not path.exists():
                print(f"no cached answer for {case.id} in {answer_dir.name}")
                return 1
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["route"] != "retrieval" or not record["contexts"]:
                per["before"][case.id] = per["after"][case.id] = dict.fromkeys(NAMES, 0.0)
                continue
            query = record["search_query"]
            f = before = None
            if args.variant == "filters" and record.get("facets"):
                f = filters_for(QueryFacets.model_validate(record["facets"]), changed).filters
            if (args.variant == "rrf" or reranked) and record.get("filter"):
                f = before = Filters(accessions=tuple(record["filter"]))
            for attempt in range(1, RECONNECT_TRIES + 1):
                try:
                    b5, b10 = search(text, query, config.TOP_K, before), search(text, query, 10, before)
                    if reranked:
                        spent, paired_before = reranker.timing.seconds, reranker.timing.pairs
                    a5, a10 = (search(changed, query, config.TOP_K, f, reranked),
                               search(changed, query, 10, f, reranked))
                    break
                except psycopg.OperationalError as error:
                    # Neon drops a long session now and then (5.1): connect again, ask again.
                    if attempt == RECONNECT_TRIES:
                        raise
                    print(f"  connection lost on {case.id} ({str(error).splitlines()[0]}); reconnecting", flush=True)
                    time.sleep(5 * attempt)
                    fresh = connection.connect()
                    fresh.autocommit = True
                    for holder in {id(o): o for o in (text, changed, text.keyword, changed.keyword)
                                   if o is not None}.values():
                        holder.conn = fresh
            seen = [(c["accession"], c["start_char"], c["end_char"]) for c in record["contexts"]]
            if args.variant == "tables":
                extra = sum(c.kind == "table" for c in a5) / max(len(a5), 1)
            elif args.variant == "rrf" or reranked:
                extra = float([c.chunk_id for c in a5] != [c.chunk_id for c in b5])
            else:
                extra = float(f is not None)
            entry = {"id": case.id, "before": scores(case, ranges(b5), ranges(b10)),
                     "after": scores(case, ranges(a5), ranges(a10)),
                     "drift": [(c.accession, c.start_char, c.end_char) for c in b5] != seen, "extra": extra}
            if reranked:
                entry["rerank_seconds"] = reranker.timing.seconds - spent
                entry["pairs"] = reranker.timing.pairs - paired_before
            done[case.id] = entry
            with saved.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry) + "\n")
            per["before"][case.id], per["after"][case.id] = entry["before"], entry["after"]
        drift = [i for i, e in done.items() if e["drift"]]
        extra = [e["extra"] for e in done.values()]
        print(f"searched in {time.monotonic() - started:.0f}s; today's top 5 differs from the cached answers' "
              f"passages on {len(drift)} case(s) {drift[:5]}", flush=True)

    ids = [c.id for c in cases]
    out_metrics, paired = {}, {}
    for name in NAMES:
        key = "mrr" if name == "reciprocal_rank" else name
        before, after = [per["before"][i][name] for i in ids], [per["after"][i][name] for i in ids]
        out_metrics[key] = with_ci(after)
        diff, lo, hi = metrics.paired_difference(before, after)
        paired[key] = {"before": float(np.mean(before)), "after": float(np.mean(after)), "difference": diff,
                       "ci": [lo, hi]}
    label, out, order = VARIANTS[args.variant]
    head, dirty = commit()
    now = datetime.now(timezone.utc)
    result = {
        "configuration": label, "order": order,
        "date": now.date().isoformat(), "timestamp": int(now.timestamp()), "commit": head,
        "uncommitted_changes": dirty, "snapshot": f"v{snapshot['version']}", "answers": answer_dir.name,
        "questions": {"answerable": len(ids)},
        "metrics": out_metrics,
        "by_type": {"before": by_type(cases, per["before"], NAMES), "after": by_type(cases, per["after"], NAMES)},
        "compared_with": ("the weighted blend, same queries and filters" if args.variant == "rrf"
                          else "search alone, same queries and filters" if reranked
                          else "search as it runs today, same queries"),
        "paired": paired,
        # tables: the share of the top 5 that is table chunks; filters: the share of questions filtered;
        # rrf, rerank: the share of questions whose top 5 changed
        "changed_share": float(np.mean(extra)) if extra else 0.0,
        "drift": drift,
        **({"reranker": rerank_timing(done)} if reranked else {}),
        "per_case": per,
    }
    (RESULTS_DIR / f"{out}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    from tools import roadmap

    roadmap.main([])
    saved.unlink(missing_ok=True)
    for key, p in paired.items():
        print(f"  {key:13} {p['before']:.3f} -> {p['after']:.3f}  diff {p['difference']:+.3f} "
              f"[{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]")
    for t, row in result["by_type"]["after"].items():
        base = result["by_type"]["before"][t]
        print(f"  {t:14} recall@5 {base['recall_at_5']:.2f} -> {row['recall_at_5']:.2f}   "
              f"recall@10 {base['recall_at_10']:.2f} -> {row['recall_at_10']:.2f}")
    print(f"  changed share: {result['changed_share']:.0%}")
    if reranked:
        r = result["reranker"]
        print(f"  reranker {r['model']}: {r['ms_per_pair']:.1f} ms a pair; per question p50 {r['p50_seconds']:.2f}s, "
              f"p95 {r['p95_seconds']:.2f}s ({r['pairs']} pairs, {r['threads']} threads)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
