"""ROADMAP 2.6: the Postgres store against the FAISS baseline, on the golden set.

    python -m evaluation.parity               # from server/; DATABASE_URL and the FAISS index
    python -m evaluation.parity --lakebase    # adds the lakebase_text row (NEO, 2.6)

Every answerable golden case is searched again with the exact query the
baseline searched with (its answer record's `search_query`), through:

  faiss     the FAISS store the baseline ran on;
  parity    pgvector + CompactBM25, scoped to the pinned snapshot. This is the
            roadmap's check: it must equal the baseline;
  lakebase  (with --lakebase) pgvector + a lakebase_bm25 index for the keyword
            half, everything else unchanged.

Retrieval only: no Groq calls and no judge. A case the baseline did not
retrieve for (routed to clarify) scores 0 in every row, as in the baseline.

Parity cannot be bit-exact (NEO, 2.4): pgvector and FAISS sum the 384 products
in a different order, so a cosine can differ by ~1e-7. Parity therefore means:
the same candidate pools, rankings that differ only between near-tied chunks,
and the same metrics, with the paired difference reported. Every case whose
list differs is listed with why.

Writes evaluation/results/parity.json (a Results row), lakebase.json (with
--lakebase) and parity_report.json (the comparison behind them).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter

import numpy as np
import psycopg

from db import connection
from db.keyword import KeywordIndex, LakebaseKeyword
from db.store import Filters, PgVectorStore, blend, pool_size
from evaluation import golden, judge, metrics
from evaluation import snapshot as snap
from evaluation.evaluate import DEEP_K, RESULTS_DIR, _located, chunk_ranges, commit, span_ranges, with_ci
from ingestion import embedder
from utils import config, logs

NEAR_TIE = 1e-6          # ranking values this close are a tie the summation order may break either way
ROW_NAMES = {
    "parity": "Parity: pgvector + BM25 (retrieval only)",
    "lakebase": "pgvector + lakebase_text BM25 (retrieval only)",
}
RETRIEVAL = ("recall_at_5", "recall_at_10", "reciprocal_rank", "ndcg_at_10")


def key(chunk) -> tuple[str, int]:
    return chunk.accession, chunk.chunk_id


def faiss_candidates(store, vector: np.ndarray, pool: int) -> tuple[np.ndarray, np.ndarray]:
    """FAISS's pool as (cosine, Postgres ids): rows were ingested in FAISS's order (NEO, 2.4)."""
    cosine, positions = store.index.search(np.ascontiguousarray(vector, dtype="float32").reshape(1, -1), pool)
    found = positions[0] >= 0
    return cosine[0][found], positions[0][found] + 1


def ranking_of(cosine, ids, raw) -> dict[int, float]:
    """Each candidate's blended ranking value (the cosine where nothing matched by keyword)."""
    cosine, ids, _lexical, ranking = blend(cosine, ids, raw)
    values = cosine if ranking is None else ranking
    return {int(i): float(v) for i, v in zip(ids, values)}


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


def scores_for(case, top5, top10) -> dict[str, float]:
    """The same scoring as evaluate.retrieval_scores, on lists of (Chunk, score)."""
    spans = span_ranges(case)
    as_ranges = lambda hits: _located(chunk_ranges(
        [{"accession": c.accession, "start_char": c.start_char, "end_char": c.end_char} for c, _ in hits]))
    five = metrics.score_question(as_ranges(top5), spans, ks=(5,))
    ten = metrics.score_question(as_ranges(top10), spans, ks=(10,))
    return {"recall_at_5": five["recall_at_5"], "recall_at_10": ten["recall_at_10"],
            "reciprocal_rank": ten["reciprocal_rank"], "ndcg_at_10": ten["ndcg_at_10"]}


ZERO = dict.fromkeys(RETRIEVAL, 0.0)


def row(name: str, order: int, per_case: dict, cases, snapshot, extra: dict) -> dict:
    head, dirty = commit()
    out_metrics = {("mrr" if k == "reciprocal_rank" else k): with_ci([per_case[c.id][k] for c in cases])
                   for k in RETRIEVAL}
    return {"configuration": name, "order": order,
            "date": time.strftime("%Y-%m-%d", time.gmtime()), "timestamp": int(time.time()),
            "commit": head, "uncommitted_changes": dirty, "snapshot": f"v{snapshot['version']}",
            "questions": {"answerable": len(cases)}, "metrics": out_metrics,
            "by_type": by_type(cases, per_case), **extra, "per_case": per_case}


def by_type(cases, per_case) -> dict:
    out = {}
    for t in sorted({c.type.value for c in cases}):
        ids = [c.id for c in cases if c.type.value == t]
        out[t] = {"n": len(ids), **{k: float(np.mean([per_case[i][k] for i in ids])) for k in RETRIEVAL}}
    return out


def compare(base: dict, other: dict, cases) -> dict:
    """Paired bootstrap of other - base, per retrieval metric, plus the table questions alone."""
    def diff(ids):
        out = {}
        for k in RETRIEVAL:
            value, low, high = metrics.paired_difference([base[i][k] for i in ids], [other[i][k] for i in ids])
            out["mrr" if k == "reciprocal_rank" else k] = {"value": value, "ci": [low, high]}
        return out
    ids = [c.id for c in cases]
    tables = [c.id for c in cases if c.type.value == "table_lookup"]
    return {"all": diff(ids), "table_lookup": {"n": len(tables), **diff(tables)}}


RETRIES = 3


def compare_case(case, record, engines, faiss, total, to_id, text_of):
    """One question through FAISS and every Postgres engine, at k = 5 and 10.

    Returns (lists, pools that differ, list differences), touching nothing
    shared, so a question cut off by a lost connection can simply be redone.
    """
    query = record["search_query"]
    vector = embedder.embed([query])[0]
    lists, pools, differences = {}, {name: [] for name in engines}, {name: [] for name in engines}
    for k in (config.TOP_K, DEEP_K):
        pool = pool_size(k, total, hybrid=True)
        f_cos, f_ids = faiss_candidates(faiss, vector, pool)
        f_rank = ranking_of(f_cos, f_ids, faiss.metadata.bm25.scores(query)[f_ids - 1])
        f_list = faiss.search(vector, k, query=query, min_similarity=config.MIN_SIMILARITY)
        lists.setdefault("faiss", []).append(f_list)
        for name, store in engines.items():
            p_cos, p_ids = store.candidates(vector, pool)
            p_list = store.search(vector, k, query=query, min_similarity=config.MIN_SIMILARITY)
            lists.setdefault(name, []).append(p_list)
            if name == "parity" and set(p_ids.tolist()) != set(f_ids.tolist()):
                pools[name].append({"case": case.id, "k": k,
                                    **pool_edge(set(f_ids.tolist()), set(p_ids.tolist()), text_of)})
            if [key(c) for c, _ in p_list] != [key(c) for c, _ in f_list]:
                entry = {"case": case.id, "k": k}
                if name == "parity":
                    p_rank = ranking_of(p_cos, p_ids, store.keyword.scores(query, p_ids))
                    entry.update(explain(f_list, p_list, f_rank, p_rank, to_id, text_of))
                differences[name].append(entry)
    return lists, pools, differences


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lakebase", action="store_true", help="also score the lakebase_text row")
    args = parser.parse_args(argv)
    logs.setup()

    snapshot = snap.load()
    cases = judge.answerable(golden.load(golden.GOLDEN))
    baseline = json.loads((RESULTS_DIR / "baseline.json").read_text(encoding="utf-8"))
    answer_dir = config.ANSWER_CACHE_DIR / baseline["answers"]
    records = {c.id: json.loads((answer_dir / f"{c.id}.json").read_text(encoding="utf-8")) for c in cases}
    from ingestion import filings
    from vectorstore.faiss_store import VectorStore

    faiss = VectorStore.load(filings.index_dir(snapshot))
    print(f"{len(cases)} answerable cases; baseline answers {baseline['answers']}; FAISS {len(faiss)} chunks",
          flush=True)

    scope = Filters.snapshot(snapshot)
    to_id = {key(c): i + 1 for i, c in enumerate(faiss.metadata.chunks)}
    text_of = {i + 1: c.text for i, c in enumerate(faiss.metadata.chunks)}
    names = ["parity"] + (["lakebase"] if args.lakebase else [])
    per_engine = {name: {} for name in ("faiss", *names)}
    report = {name: [] for name in names}
    pools_differ = {name: [] for name in names}
    baseline_mismatch, reconnects = [], []

    def open_engines():
        conn = connection.connect()
        conn.autocommit = True
        began = time.monotonic()
        keyword, cached = KeywordIndex.cached(conn, scope)
        print(f"keyword index: {len(keyword)} chunks {'from the disk cache' if cached else 'from Postgres'}"
              f" in {time.monotonic() - began:.0f}s", flush=True)
        engines = {"parity": PgVectorStore(conn, scope=scope, keyword=keyword)}
        if args.lakebase:
            engines["lakebase"] = PgVectorStore(conn, scope=scope,
                                                keyword=LakebaseKeyword.for_snapshot(conn, snapshot))
        return conn, engines

    conn, engines = open_engines()
    try:
        total = len(engines["parity"])
        assert total == len(faiss), f"Postgres holds {total} snapshot chunks, FAISS {len(faiss)}"
        check = engines["parity"].chunks_by_id([1, total])
        assert key(check[1]) == key(faiss.metadata.chunks[0]) and key(check[total]) == key(faiss.metadata.chunks[-1]),             "Postgres ids do not follow FAISS's order"

        started = time.monotonic()
        for n, case in enumerate(cases, 1):
            record = records[case.id]
            if record["route"] != "retrieval" or not record["contexts"]:
                for name in per_engine:
                    per_engine[name][case.id] = dict(ZERO)
                continue
            for attempt in range(1, RETRIES + 1):
                try:
                    lists, pools, differences = compare_case(case, record, engines, faiss, total, to_id, text_of)
                    break
                except psycopg.OperationalError as error:
                    # Neon closed the connection. Reconnect and redo this question;
                    # the same question failing every time would point at the query itself.
                    reconnects.append({"case": case.id, "attempt": attempt, "error": str(error).splitlines()[0]})
                    print(f"  {case.id}: connection lost ({str(error).splitlines()[0]}); reconnecting", flush=True)
                    if attempt == RETRIES:
                        raise
                    try:
                        conn.close()
                    except psycopg.Error:
                        pass
                    time.sleep(5 * attempt)
                    conn, engines = open_engines()
            for name, entries in pools.items():
                pools_differ[name] += entries
            for name, entries in differences.items():
                report[name] += entries
            if [(c["accession"], c["chunk_id"]) for c in record["contexts"]] != [key(c) for c, _ in lists["faiss"][0]]:
                baseline_mismatch.append(case.id)
            for name, (top5, top10) in lists.items():
                per_engine[name][case.id] = scores_for(case, top5, top10)
            if n % 10 == 0:
                print(f"  [{n:3}/{len(cases)}] {time.monotonic() - started:.0f}s", flush=True)
    finally:
        conn.close()

    # The FAISS rescore must reproduce the baseline's own retrieval numbers, or the comparison is off.
    reproduced = all(abs(per_engine["faiss"][c.id][k] - baseline["per_case"][c.id][k]) < 1e-12
                     for c in cases for k in RETRIEVAL)

    summary = {"cases": len(cases), "faiss_reproduces_baseline": reproduced and not baseline_mismatch,
               "baseline_top5_mismatch": baseline_mismatch, "near_tie": NEAR_TIE, "reconnects": reconnects}
    for name in names:
        differing = report[name]
        summary[name] = {
            "lists_differ": len({d["case"] for d in differing}),
            "lists_differ_by_k": {str(k): sum(1 for d in differing if d["k"] == k) for k in (config.TOP_K, DEEP_K)},
            "paired_vs_faiss": compare(per_engine["faiss"], per_engine[name], cases),
        }
        if name == "parity":
            summary[name]["pools_differ"] = pools_differ[name]
            summary[name]["all_explained"] = (all(d["explained"] for d in differing)
                                              and all(p["duplicates"] for p in pools_differ[name]))
            summary[name]["swaps_by_reason"] = dict(Counter(p["why"] for d in differing for p in d["swapped"]))
            summary[name]["metrics_equal_exactly"] = all(
                abs(per_engine[name][c.id][k] - per_engine["faiss"][c.id][k]) < 1e-12
                for c in cases for k in RETRIEVAL)
            summary[name]["cases_whose_scores_moved"] = sorted(
                c.id for c in cases
                if any(abs(per_engine[name][c.id][k] - per_engine["faiss"][c.id][k]) >= 1e-12 for k in RETRIEVAL))
            means = lambda e: {k: round(float(np.mean([per_engine[e][c.id][k] for c in cases])), 3) for k in RETRIEVAL}
            summary[name]["metrics_equal_at_table_precision"] = means(name) == means("faiss")
        summary[name]["differences"] = differing

    RESULTS_DIR.joinpath("parity_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for order, name in ((1, "parity"), (2, "lakebase")):
        if name in names:
            result = row(ROW_NAMES[name], order, per_engine[name], cases, snapshot,
                         {"compared_with": "baseline", "paired_vs_baseline": summary[name]["paired_vs_faiss"]})
            RESULTS_DIR.joinpath(f"{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    from tools import roadmap
    roadmap.main([])

    print(f"\nFAISS reproduces the baseline: {summary['faiss_reproduces_baseline']}; reconnects: {len(reconnects)}")
    for name in names:
        s = summary[name]
        print(f"\n{ROW_NAMES[name]}")
        print(f"  cases whose list differs from FAISS: {s['lists_differ']} (by k: {s['lists_differ_by_k']})")
        if name == "parity":
            print(f"  candidate pools that differ: {len(s['pools_differ'])}; swapped pairs by reason: "
                  f"{s['swaps_by_reason']}; every difference explained: {s['all_explained']}")
            print(f"  metrics equal exactly: {s['metrics_equal_exactly']}; at the table's precision: "
                  f"{s['metrics_equal_at_table_precision']}; cases whose scores moved: {s['cases_whose_scores_moved']}")
        for metric, d in s["paired_vs_faiss"]["all"].items():
            mean = np.mean([per_engine[name][c.id][metric if metric != "mrr" else "reciprocal_rank"] for c in cases])
            print(f"  {metric:13} {mean:.3f}   vs FAISS {d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
