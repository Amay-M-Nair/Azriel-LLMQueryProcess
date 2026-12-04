"""Does searching table chunks help? A retrieval-only comparison (ROADMAP 4.2).

    python -m evaluation.table_chunks          (from server/)

Every answerable golden case is searched again with the exact query its
current answer searched with (the answer record's `search_query`), twice: over
the text chunks alone (what search reads today) and over text and table chunks
together. Both are scored against the golden spans the way the evaluation
scores retrieval. No model is called, so this costs nothing.

Recall@5 comes from a top-5 search (what the answer model would be given), the
rest from a top-10 search, as in `evaluation.evaluate`. As a check, the
text-only top 5 must equal the passages the cached answers were given.

Writes evaluation/results/table_chunks.json, a retrieval-only Results row with
its paired differences against text alone, overall and by question type.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

from db.keyword import LakebaseKeyword
from db.store import Filters, PgVectorStore
from evaluation import answers, golden, judge, metrics
from evaluation import snapshot as snap
from evaluation.evaluate import (RESULTS_DIR, _located, by_type, chunk_ranges, commit, span_ranges,
                                 with_ci)
from ingestion.pipeline import retrieve
from utils import config, logs

BOTH = ("text", "table")
NAMES = ["recall_at_5", "recall_at_10", "reciprocal_rank", "ndcg_at_10"]


def scores(case: golden.GoldenCase, top5: list, top10: list) -> dict[str, float]:
    spans = span_ranges(case)
    five = metrics.score_question(_located(chunk_ranges(top5)), spans, ks=(5,))
    ten = metrics.score_question(_located(chunk_ranges(top10)), spans, ks=(10,))
    return {"recall_at_5": five["recall_at_5"], "recall_at_10": ten["recall_at_10"],
            "reciprocal_rank": ten["reciprocal_rank"], "ndcg_at_10": ten["ndcg_at_10"]}


def contexts(store: PgVectorStore, query: str, k: int) -> tuple[list[dict], list]:
    found = retrieve(store, query, k=k)
    return ([{"accession": c.accession, "start_char": c.start_char, "end_char": c.end_char} for c, _ in found],
            found)


def main() -> int:
    from db import connection

    logs.setup()
    snapshot = snap.load()
    cases = judge.answerable(golden.load(golden.GOLDEN))
    with connection.connect() as conn:
        conn.autocommit = True
        scope = Filters.snapshot(snapshot)
        text = PgVectorStore(conn, scope=scope, keyword=LakebaseKeyword.for_snapshot(conn, snapshot, kinds=("text",)),
                             kinds=("text",))
        both = PgVectorStore(conn, scope=scope, keyword=LakebaseKeyword.for_snapshot(conn, snapshot, kinds=BOTH),
                             kinds=BOTH)
        tables_in_scope = both.count(Filters(kinds=("table",)))
        if not tables_in_scope:
            print("no table chunks for the snapshot in Neon: run  python -m db.ingest --tables  (from server/)")
            return 1
        answer_dir = config.ANSWER_CACHE_DIR / answers.fingerprint(text, snapshot)
        print(f"{len(cases)} answerable cases; {len(text)} text chunks, {tables_in_scope} table chunks; "
              f"answers {answer_dir.name}", flush=True)

        per = {"text": {}, "both": {}}
        drift, table_share, started = [], [], time.monotonic()
        for case in cases:
            path = answer_dir / f"{case.id}.json"
            if not path.exists():
                print(f"no cached answer for {case.id}: run  python -m evaluation.evaluate  first")
                return 1
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["route"] != "retrieval" or not record["contexts"]:
                per["text"][case.id] = per["both"][case.id] = dict.fromkeys(NAMES, 0.0)
                continue
            query = record["search_query"]
            t5, _ = contexts(text, query, config.TOP_K)
            t10, _ = contexts(text, query, 10)
            b5, found = contexts(both, query, config.TOP_K)
            b10, _ = contexts(both, query, 10)
            seen = [(c["accession"], c["start_char"], c["end_char"]) for c in record["contexts"]]
            if [(c["accession"], c["start_char"], c["end_char"]) for c in t5] != seen:
                drift.append(case.id)
            table_share.append(sum(c.kind == "table" for c, _ in found) / max(len(found), 1))
            per["text"][case.id] = scores(case, t5, t10)
            per["both"][case.id] = scores(case, b5, b10)
        print(f"searched in {time.monotonic() - started:.0f}s; text-only top 5 differs from the cached "
              f"answers' passages on {len(drift)} case(s) {drift[:5]}", flush=True)

    ids = [c.id for c in cases]
    out_metrics, paired = {}, {}
    for name in NAMES:
        key = "mrr" if name == "reciprocal_rank" else name
        out_metrics[key] = with_ci([per["both"][i][name] for i in ids])
        diff, lo, hi = metrics.paired_difference([per["text"][i][name] for i in ids],
                                                 [per["both"][i][name] for i in ids])
        paired[key] = {"text_only": float(np.mean([per["text"][i][name] for i in ids])),
                       "with_tables": float(np.mean([per["both"][i][name] for i in ids])),
                       "difference": diff, "ci": [lo, hi]}
    head, dirty = commit()
    now = datetime.now(timezone.utc)
    result = {
        "configuration": "Text + table chunks (retrieval only)", "order": 7,
        "date": now.date().isoformat(), "timestamp": int(now.timestamp()), "commit": head,
        "uncommitted_changes": dirty, "snapshot": f"v{snapshot['version']}",
        "questions": {"answerable": len(ids)},
        "metrics": out_metrics,
        "by_type": {"text_only": by_type(cases, per["text"], NAMES), "with_tables": by_type(cases, per["both"], NAMES)},
        "compared_with": "text chunks alone, same queries",
        "paired_vs_text_only": paired,
        "table_chunks_in_top5": float(np.mean(table_share)) if table_share else 0.0,
        "text_only_drift": drift,
        "per_case": per,
    }
    path = RESULTS_DIR / "table_chunks.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    from tools import roadmap

    roadmap.main([])
    for key, p in paired.items():
        print(f"  {key:13} text {p['text_only']:.3f}  +tables {p['with_tables']:.3f}  "
              f"diff {p['difference']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]")
    for t, row in result["by_type"]["with_tables"].items():
        base = result["by_type"]["text_only"][t]
        print(f"  {t:14} recall@5 {base['recall_at_5']:.2f} -> {row['recall_at_5']:.2f}   "
              f"recall@10 {base['recall_at_10']:.2f} -> {row['recall_at_10']:.2f}")
    print(f"  table chunks in the top 5: {result['table_chunks_in_top5']:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
