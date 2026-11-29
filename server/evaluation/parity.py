"""ROADMAP 2.6: the Postgres store against the FAISS baseline, on the golden set.

    python -m evaluation.parity        # from server/: prints the recorded comparison

The comparison ran on 2026-11-29 and is recorded in
evaluation/results/parity_report.json, with the Results rows parity.json and
lakebase.json. It cannot be rerun: the FAISS store it compared against was
retired afterwards, as the roadmap asks (NEO, P5). What it did:

Every answerable golden case was searched again with the exact query the
baseline searched with (its answer record's `search_query`), through FAISS,
pgvector + CompactBM25 ("parity", the roadmap's check), and pgvector +
lakebase_text ("lakebase"), at k = 5 and 10. Retrieval only: no Groq calls and
no judge.

Parity cannot be bit-exact (NEO, 2.4): pgvector and FAISS sum the 384 products
in a different order. Parity therefore meant: the same candidate pools,
rankings that differ only between tied chunks, and the same metrics, with the
paired difference reported. Every difference was explained by `explain` and
`pool_edge` below, which tests/test_parity.py checks.
"""

from __future__ import annotations

import json
import sys

from utils import config

NEAR_TIE = 1e-6          # ranking values this close are a tie the summation order may break either way
REPORT = config.PROJECT_ROOT / "evaluation" / "results" / "parity_report.json"


def key(chunk) -> tuple[str, int]:
    return chunk.accession, chunk.chunk_id


def explain(a_list, b_list, a_rank: dict[int, float], b_rank: dict[int, float], to_id, text_of) -> dict:
    """Why two rankings differ: every pair of chunks the engines put in
    opposite orders, each one either a duplicate (the same text in two
    filings: the same vector and the same keyword score, an exact tie the two
    engines break in different orders) or a near tie (ranking values within
    NEAR_TIE in both engines). Anything else is unexplained."""
    a_ids = [to_id[key(c)] for c, _ in a_list]
    b_ids = [to_id[key(c)] for c, _ in b_list]
    pairs = []
    for i, x in enumerate(a_ids):
        for y in a_ids[i + 1:]:
            if x in b_ids and y in b_ids and b_ids.index(y) < b_ids.index(x):
                gap = max(abs(a_rank[x] - a_rank[y]), abs(b_rank[x] - b_rank[y]))
                why = "duplicate" if text_of[x] == text_of[y] else "near_tie" if gap <= NEAR_TIE else "unexplained"
                pairs.append({"chunks": [x, y], "why": why, "gap": gap})
    # A chunk in one list only: the lists hold the same set unless a tie at the cut decided it.
    only = sorted(set(a_ids) ^ set(b_ids))
    return {"swapped": pairs, "only_in_one": only,
            "explained": all(p["why"] != "unexplained" for p in pairs) and not only}


def pool_edge(a_ids: set[int], b_ids: set[int], text_of) -> dict:
    """Candidates only one engine's pool holds: explained when each is the
    duplicate of one only the other holds (a tie at the pool's last place)."""
    only_a, only_b = sorted(a_ids - b_ids), sorted(b_ids - a_ids)
    texts_b = [text_of[i] for i in only_b]
    duplicates = len(only_a) == len(only_b) and sorted(text_of[i] for i in only_a) == sorted(texts_b)
    return {"only_faiss": only_a, "only_postgres": only_b, "duplicates": duplicates}


def main() -> int:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    parity = report["parity"]
    print(f"FAISS reproduced the baseline: {report['faiss_reproduces_baseline']}")
    print(f"parity: {parity['lists_differ']} of {report['cases']} lists differed; swaps {parity['swaps_by_reason']}; "
          f"all explained: {parity['all_explained']}; metrics equal at the table's precision: "
          f"{parity['metrics_equal_at_table_precision']}")
    for name in ("parity", "lakebase"):
        if name in report:
            diffs = report[name]["paired_vs_faiss"]["all"]
            print(f"{name:9} vs FAISS: " + ", ".join(f"{m} {d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
                                                    for m, d in diffs.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
