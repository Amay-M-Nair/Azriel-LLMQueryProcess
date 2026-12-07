"""Retrieval-only comparisons: a change to search, measured for free.

    python -m evaluation.retrieval_only tables     (4.2: + table chunks)
    python -m evaluation.retrieval_only filters    (4.3: + the facets' filters)
    python -m evaluation.retrieval_only rrf        (4.5: RRF in place of the blend)
    ... --answers 2bd778d97b6f                     (which cached answer set to read)

Every answerable golden case is searched again with the exact query its
cached answer searched with (the record's `search_query`), once as search runs
today and once with the change, and both are scored against the golden spans
as the evaluation scores retrieval. No model is called: the filters variant
reads the facets the cached answer recorded. The rrf variant searches both
ways within the filter each cached answer recorded (4.3), as the pipeline does.

Recall@5 comes from a top-5 search (what the answer model would be given), the
rest from a top-10 search, as in `evaluation.evaluate`. As a check, the
unchanged search's top 5 must equal the passages the cached answers were given.

Writes evaluation/results/{table_chunks,facet_filters_retrieval,hybrid_rrf_retrieval}.json, a
retrieval-only Results row with its paired differences, overall and by type.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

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
}


def scores(case: golden.GoldenCase, top5: list, top10: list) -> dict[str, float]:
    spans = span_ranges(case)
    five = metrics.score_question(_located(chunk_ranges(top5)), spans, ks=(5,))
    ten = metrics.score_question(_located(chunk_ranges(top10)), spans, ks=(10,))
    return {"recall_at_5": five["recall_at_5"], "recall_at_10": ten["recall_at_10"],
            "reciprocal_rank": ten["reciprocal_rank"], "ndcg_at_10": ten["ndcg_at_10"]}


def search(store, query: str, k: int, filters=None) -> list:
    return [c for c, _ in retrieve(store, query, k=k, filters=filters)]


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
        print(f"{len(cases)} answerable cases, {len(text)} text chunks; answers {answer_dir.name}", flush=True)

        per = {"before": {}, "after": {}}
        drift, extra, started = [], [], time.monotonic()
        for case in cases:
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
            if args.variant == "rrf" and record.get("filter"):
                f = before = Filters(accessions=tuple(record["filter"]))
            b5, b10 = search(text, query, config.TOP_K, before), search(text, query, 10, before)
            a5, a10 = search(changed, query, config.TOP_K, f), search(changed, query, 10, f)
            seen = [(c["accession"], c["start_char"], c["end_char"]) for c in record["contexts"]]
            if [(c.accession, c.start_char, c.end_char) for c in b5] != seen:
                drift.append(case.id)
            if args.variant == "tables":
                extra.append(sum(c.kind == "table" for c in a5) / max(len(a5), 1))
            elif args.variant == "rrf":
                extra.append(float([c.chunk_id for c in a5] != [c.chunk_id for c in b5]))
            else:
                extra.append(float(f is not None))
            per["before"][case.id] = scores(case, ranges(b5), ranges(b10))
            per["after"][case.id] = scores(case, ranges(a5), ranges(a10))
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
                          else "search as it runs today, same queries"),
        "paired": paired,
        # tables: the share of the top 5 that is table chunks; filters: the share of questions filtered;
        # rrf: the share of questions whose top 5 changed
        "changed_share": float(np.mean(extra)) if extra else 0.0,
        "drift": drift,
        "per_case": per,
    }
    (RESULTS_DIR / f"{out}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    from tools import roadmap

    roadmap.main([])
    for key, p in paired.items():
        print(f"  {key:13} {p['before']:.3f} -> {p['after']:.3f}  diff {p['difference']:+.3f} "
              f"[{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]")
    for t, row in result["by_type"]["after"].items():
        base = result["by_type"]["before"][t]
        print(f"  {t:14} recall@5 {base['recall_at_5']:.2f} -> {row['recall_at_5']:.2f}   "
              f"recall@10 {base['recall_at_10']:.2f} -> {row['recall_at_10']:.2f}")
    print(f"  changed share: {result['changed_share']:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
