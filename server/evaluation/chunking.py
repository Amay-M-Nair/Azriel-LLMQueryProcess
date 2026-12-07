"""Which chunking finds the evidence best? (ROADMAP 4.4)

    python -m evaluation.chunking --answers 61a247df783e      (from server/)

Three ways of cutting the pinned filings into passages, searched the same way:

- **recursive**: today's chunks, 160 words with 40 overlapping, cut anywhere.
- **section-aware**: the same splitter, run inside each 4.1 section, so no
  chunk spans two sections.
- **parent-child**: small chunks (48 words, 8 overlapping) are searched, and
  each match hands the model the recursive chunk holding most of it, so the
  model sees as much text as today while the search matches finer passages.

Each variant is embedded with MiniLM, the model 4.4 was measured with
(cached in data/chunking/), and searched in
memory with the store's own hybrid search: the same pool, blend, similarity
floor and keyword rescue, with CompactBM25 for the keyword half and each
case's recorded 4.3 filter. Only the cutting differs between the variants, so
they compare fairly; their absolute numbers can differ a little from Neon's,
whose keyword half is lakebase_text. No model is called.

Every answerable case is searched with the query its cached answer recorded.
Writes evaluation/results/chunking_{recursive,section,parent_child}.json,
three retrieval-only Results rows, with paired differences against recursive.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

from db.keyword import CompactBM25
from db.store import blend, pool_size
from evaluation import golden, judge, metrics
from evaluation import snapshot as snap
from evaluation.evaluate import RESULTS_DIR, _located, by_type, chunk_ranges, commit, span_ranges, with_ci
from ingestion import chunker, embedder, filings, sections
from utils import config, logs

NAMES = ["recall_at_5", "recall_at_10", "reciprocal_rank", "ndcg_at_10"]
CHILD_WORDS, CHILD_OVERLAP = 48, 8
ROWS = {"recursive": ("Chunking: recursive (retrieval only)", 11),
        "section": ("Chunking: section-aware (retrieval only)", 12),
        "parent_child": ("Chunking: parent-child (retrieval only)", 13)}


def build(snapshot: dict) -> dict[str, list]:
    """Each variant's passages: (accession, start_char, end_char, text), and for
    parent-child the index of each child's parent among the recursive ones."""
    from db.ingest import snapshot_chunks

    recursive = snapshot_chunks(snapshot)
    out = {"recursive": recursive, "section": [], "parent_child": [], "parents": []}
    by_filing: dict[str, list[int]] = {}
    for i, c in enumerate(recursive):
        by_filing.setdefault(c.accession, []).append(i)
    for f, path in zip(snapshot["filings"], snap.paths(snapshot)):
        text = filings.load_filing_text(path, f["sha256"])
        name = filings.source_name(f)
        for c in chunker.chunk_sections(text, sections.sections(text, f["form"]), name):
            c.accession = f["accession"]
            out["section"].append(c)
        mine = sorted(by_filing[f["accession"]], key=lambda i: recursive[i].start_char)
        starts = [recursive[i].start_char for i in mine]
        for c in chunker.chunk_pages([(1, text)], name, CHILD_WORDS, CHILD_OVERLAP):
            c.accession = f["accession"]
            # Parents overlap by 40 words, so only the few starting just before the child can hold it.
            near = mine[max(bisect.bisect_right(starts, c.start_char) - 3, 0):bisect.bisect_right(starts, c.end_char)]
            overlaps = [(min(c.end_char, recursive[i].end_char) - max(c.start_char, recursive[i].start_char), -i)
                        for i in near]
            out["parent_child"].append(c)
            out["parents"].append(-max(overlaps)[1])
    return out


def vectors(name: str, chunks: list, model: str = config.MINILM) -> np.ndarray:
    """A variant's passage vectors, cached. MiniLM by default: 4.4 was measured
    with it, and its files keep their pre-4.6 names; another model's carry its name."""
    texts = [c.text for c in chunks]
    key = hashlib.sha256("\n\x00".join(texts).encode("utf-8")).hexdigest()[:16]
    tag = "" if model == config.MINILM else model.split("/")[-1] + "-"
    path = config.DATA_DIR / "chunking" / f"{name}-{tag}{key}.npy"
    if path.exists():
        return np.load(path)
    print(f"embedding {len(texts)} {name} passages with {model}", flush=True)
    started = time.monotonic()
    v = np.concatenate([embedder.embed(texts[i:i + 2048], model=model) for i in range(0, len(texts), 2048)])
    print(f"  in {time.monotonic() - started:.0f}s", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, v)
    return v


class Index:
    """One variant's passages, searched like PgVectorStore.search."""

    def __init__(self, chunks: list, vecs: np.ndarray, floor: float = config.MINILM_MIN_SIMILARITY):
        # The floor is on the vectors' scale; 4.4's are MiniLM's.
        self.chunks, self.vecs, self.floor = chunks, vecs, floor
        self.accession = np.array([c.accession for c in chunks])
        self.bm25 = CompactBM25(c.text for c in chunks)

    def search(self, query: str, qvec: np.ndarray, k: int, accessions: list[str] | None) -> list[int]:
        rows = np.flatnonzero(np.isin(self.accession, accessions)) if accessions else np.arange(len(self.chunks))
        if not len(rows):
            return []
        cosine = self.vecs[rows] @ qvec
        order = np.lexsort((rows, -cosine))[:pool_size(min(k, len(rows)), len(rows), True)]
        ids, cosine = rows[order], cosine[order]
        cosine, ids, lexical, _ = blend(cosine, ids, self.bm25.scores(query)[ids])
        related = cosine >= self.floor
        if lexical is not None:
            related |= lexical >= config.KEYWORD_RESCUE
        return [int(i) for i in ids[related][:k]]


def ranges(chunks: list, ids: list[int]) -> list[dict]:
    return [{"accession": chunks[i].accession, "start_char": chunks[i].start_char, "end_char": chunks[i].end_char}
            for i in ids]


def parents_of(children: list[int], parents: list[int], k: int) -> list[int]:
    out: list[int] = []
    for child in children:
        if parents[child] not in out:
            out.append(parents[child])
        if len(out) == k:
            break
    return out


def score(case, five: list[dict], ten: list[dict]) -> dict[str, float]:
    spans = span_ranges(case)
    a = metrics.score_question(_located(chunk_ranges(five)), spans, ks=(5,))
    b = metrics.score_question(_located(chunk_ranges(ten)), spans, ks=(10,))
    return {"recall_at_5": a["recall_at_5"], "recall_at_10": b["recall_at_10"],
            "reciprocal_rank": b["reciprocal_rank"], "ndcg_at_10": b["ndcg_at_10"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.chunking", description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers", required=True, help="the cached answer set whose queries and filters to use")
    args = parser.parse_args(argv)
    logs.setup()
    snapshot = snap.load()
    cases = judge.answerable(golden.load(golden.GOLDEN))
    answer_dir = config.ANSWER_CACHE_DIR / args.answers
    records = {c.id: json.loads((answer_dir / f"{c.id}.json").read_text(encoding="utf-8")) for c in cases}

    built = build(snapshot)
    indexes = {name: Index(built[name], vectors(name, built[name])) for name in ROWS}
    print("passages: " + ", ".join(f"{n} {len(built[n])}" for n in ROWS), flush=True)

    per = {name: {} for name in ROWS}
    for case in cases:
        r = records[case.id]
        if r["route"] != "retrieval" or not r["contexts"]:
            for name in ROWS:
                per[name][case.id] = dict.fromkeys(NAMES, 0.0)
            continue
        query, scope = r["search_query"], r.get("filter")
        qvec = embedder.embed([query], model=config.MINILM)[0]
        for name in ("recursive", "section"):
            idx = indexes[name]
            per[name][case.id] = score(case, ranges(idx.chunks, idx.search(query, qvec, config.TOP_K, scope)),
                                       ranges(idx.chunks, idx.search(query, qvec, 10, scope)))
        kids = indexes["parent_child"].search(query, qvec, 10 * config.HYBRID_POOL_MULTIPLIER, scope)
        rec = built["recursive"]
        per["parent_child"][case.id] = score(case, ranges(rec, parents_of(kids, built["parents"], config.TOP_K)),
                                             ranges(rec, parents_of(kids, built["parents"], 10)))

    ids = [c.id for c in cases]
    head, dirty = commit()
    now = datetime.now(timezone.utc)
    for name, (label, order) in ROWS.items():
        paired = {}
        for metric in NAMES:
            base, mine = [per["recursive"][i][metric] for i in ids], [per[name][i][metric] for i in ids]
            diff, lo, hi = metrics.paired_difference(base, mine)
            paired["mrr" if metric == "reciprocal_rank" else metric] = {
                "recursive": float(np.mean(base)), "this": float(np.mean(mine)), "difference": diff, "ci": [lo, hi]}
        result = {
            "configuration": label, "order": order, "date": now.date().isoformat(), "timestamp": int(now.timestamp()),
            "commit": head, "uncommitted_changes": dirty, "snapshot": f"v{snapshot['version']}",
            "answers": args.answers, "passages": len(built[name]), "questions": {"answerable": len(ids)},
            "metrics": {("mrr" if m == "reciprocal_rank" else m): with_ci([per[name][i][m] for i in ids]) for m in NAMES},
            "by_type": by_type(cases, per[name], NAMES), "paired_vs_recursive": paired, "per_case": per[name],
        }
        (RESULTS_DIR / f"chunking_{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8",
                                                          newline="\n")
        print(f"{label}: " + ", ".join(f"{k} {p['this']:.3f} ({p['difference']:+.3f} [{p['ci'][0]:+.3f}, "
                                       f"{p['ci'][1]:+.3f}])" for k, p in paired.items()), flush=True)
    from tools import roadmap

    roadmap.main([])
    return 0


if __name__ == "__main__":
    sys.exit(main())
