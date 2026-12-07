"""Which embedding model finds the evidence best? (ROADMAP 4.6)

    python -m evaluation.embeddings --answers 61a247df783e      (from server/)

The same passages, searched the same way, embedded by each model:

- **minilm**: today's `all-MiniLM-L6-v2` (fp32, 256 tokens, mean-pooled).
- **bge**: `BAAI/bge-small-en-v1.5` (512 tokens, CLS-pooled), questions
  embedded as they are.
- **bge_query**: the same passage vectors, with each question prefixed by the
  instruction bge's model card gives for short queries against passages.
- **minilm_int8**: today's model run as the int8 ONNX export from 0.7, for
  both passages and questions. 0.7 kept it as Render's fallback if memory runs
  short, on condition that this comparison shows it costs no recall.

The passages are 4.4's recursive chunks (the snapshot's text chunks), searched
in memory with 4.4's `Index`: the store's pool, blend, similarity floor and
keyword rescue, CompactBM25 for the keyword half, and each case's recorded
4.3 filter and search query. Only the vectors differ, so the minilm row
repeats 4.4's recursive row exactly. No language model is called. Passage
vectors are cached in data/embeddings/ (minilm's in data/chunking/, 4.4's).

The similarity floor (0.12) was set on MiniLM's scale. bge's cosines sit much
higher, so there the floor removes almost nothing; each row reports how often
it cut a top-10 short, and the cosines it saw, so the floor can be reset for
a winner.

Writes evaluation/results/embeddings_<row>.json, four retrieval-only Results
rows, with paired differences against minilm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

from db.ingest import snapshot_chunks
from evaluation import chunking, golden, judge, metrics
from evaluation import snapshot as snap
from evaluation.evaluate import RESULTS_DIR, by_type, commit, with_ci
from utils import config, logs

NAMES = chunking.NAMES
BGE = "BAAI/bge-small-en-v1.5"
# From bge's model card: "Represent this sentence for searching relevant passages: ".
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "
ROWS = {"minilm": ("Embeddings: MiniLM (retrieval only)", 18),
        "bge": ("Embeddings: bge-small-en-v1.5 (retrieval only)", 19),
        "bge_query": ("Embeddings: bge-small + query instruction (retrieval only)", 20),
        "minilm_int8": ("Embeddings: MiniLM int8 (retrieval only)", 21)}
# The owner's pick (4.6's "a winner"): one of ROWS, or None until chosen.
WINNER: str | None = None
MODELS = {"minilm": config.EMBED_MODEL, "bge": BGE, "bge_query": BGE,
          "minilm_int8": f"{config.EMBED_MODEL} (int8 ONNX)"}


def bge_model():
    """bge-small built from its parts: the transformer, CLS pooling, unit length.

    These are the modules bge's own sentence-transformers config names. The
    copy in the local cache holds only the transformer's files, and without
    the pooling config sentence-transformers would mean-pool it, which is not
    the model bge was trained to be.
    """
    from sentence_transformers import SentenceTransformer, models

    body = models.Transformer(BGE, max_seq_length=512, model_kwargs={"local_files_only": True},
                              processor_kwargs={"local_files_only": True})
    pool = models.Pooling(body.get_embedding_dimension(), pooling_mode="cls")
    return SentenceTransformer(modules=[body, pool, models.Normalize()], device="cpu")


class Int8:
    def __init__(self):
        from tools.onnx_runtime import OnnxModel

        self.model = OnnxModel(config.DATA_DIR / "models" / "embedder-int8", threads=8)

    def encode(self, texts: list[str], batch_size: int = 64, **_) -> np.ndarray:
        # Sorted by length so each batch pads little; put back in order after.
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), config.EMBED_DIM), np.float32)
        for i in range(0, len(texts), batch_size):
            rows = order[i:i + batch_size]
            out[rows] = self.model.embed([texts[r] for r in rows])
        return out


def passage_vectors(name: str, model, texts: list[str]) -> np.ndarray:
    key = hashlib.sha256("\n\x00".join(texts).encode("utf-8")).hexdigest()[:16]
    path = config.DATA_DIR / "embeddings" / f"{name}-{key}.npy"
    if path.exists():
        return np.load(path)
    print(f"embedding {len(texts)} passages with {name}", flush=True)
    started, parts = time.monotonic(), []
    for i in range(0, len(texts), 2048):
        parts.append(np.asarray(model.encode(texts[i:i + 2048], batch_size=32), np.float32))
        print(f"  {min(i + 2048, len(texts))}/{len(texts)}  {time.monotonic() - started:.0f}s", flush=True)
    v = np.concatenate(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, v)
    return v


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.embeddings", description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers", required=True, help="the cached answer set whose queries and filters to use")
    args = parser.parse_args(argv)
    logs.setup()
    snapshot = snap.load()
    cases = judge.answerable(golden.load(golden.GOLDEN))
    answer_dir = config.ANSWER_CACHE_DIR / args.answers
    records = {c.id: json.loads((answer_dir / f"{c.id}.json").read_text(encoding="utf-8")) for c in cases}
    searched = [c for c in cases if records[c.id]["route"] == "retrieval" and records[c.id]["contexts"]]
    queries = [records[c.id]["search_query"] for c in searched]

    chunks = snapshot_chunks(snapshot)
    texts = [c.text for c in chunks]
    from ingestion import embedder

    bge, int8 = bge_model(), Int8()
    passages = {"minilm": chunking.vectors("recursive", chunks),      # 4.4's cache, same model and chunks
                "bge": passage_vectors("bge-small", bge, texts),
                "minilm_int8": passage_vectors("minilm-int8", int8, texts)}
    passages["bge_query"] = passages["bge"]
    asked = {"minilm": embedder.embed(queries),
             "bge": np.asarray(bge.encode(queries, batch_size=32), np.float32),
             "bge_query": np.asarray(bge.encode([BGE_INSTRUCTION + q for q in queries], batch_size=32), np.float32),
             "minilm_int8": int8.encode(queries)}
    seconds = {}
    for name in ("minilm", "bge", "minilm_int8"):
        # A rough per-question cost: embedding the 89 questions one at a time.
        model = {"bge": bge, "minilm_int8": int8}.get(name)
        started = time.monotonic()
        for q in queries:
            embedder.embed([q]) if model is None else model.encode([q])
        seconds[name] = (time.monotonic() - started) / len(queries)
    seconds["bge_query"] = seconds["bge"]

    indexes = {name: chunking.Index(chunks, passages[name]) for name in ROWS}
    per = {name: {} for name in ROWS}
    seen = {name: {"top1": [], "tenth": [], "short": 0} for name in ROWS}
    unsearched = {c.id for c in cases} - {c.id for c in searched}
    for case in cases:
        if case.id in unsearched:
            for name in ROWS:
                per[name][case.id] = dict.fromkeys(NAMES, 0.0)
    for j, case in enumerate(searched):
        r = records[case.id]
        query, scope = r["search_query"], r.get("filter")
        for name in ROWS:
            idx, qvec = indexes[name], asked[name][j]
            five, ten = idx.search(query, qvec, config.TOP_K, scope), idx.search(query, qvec, 10, scope)
            per[name][case.id] = chunking.score(case, chunking.ranges(chunks, five), chunking.ranges(chunks, ten))
            if ten:
                cos = idx.vecs[ten] @ qvec
                seen[name]["top1"].append(float(cos.max()))
                seen[name]["tenth"].append(float(cos.min()))
            if len(ten) < 10:
                seen[name]["short"] += 1

    ids = [c.id for c in cases]
    head, dirty = commit()
    now = datetime.now(timezone.utc)
    for name, (label, order) in ROWS.items():
        paired = {}
        for metric in NAMES:
            base, mine = [per["minilm"][i][metric] for i in ids], [per[name][i][metric] for i in ids]
            diff, lo, hi = metrics.paired_difference(base, mine)
            paired["mrr" if metric == "reciprocal_rank" else metric] = {
                "minilm": float(np.mean(base)), "this": float(np.mean(mine)), "difference": diff, "ci": [lo, hi]}
        result = {
            "configuration": label, "order": order, "date": now.date().isoformat(), "timestamp": int(now.timestamp()),
            "commit": head, "uncommitted_changes": dirty, "snapshot": f"v{snapshot['version']}",
            "answers": args.answers, "model": MODELS[name], "query_instruction": name == "bge_query",
            "passages": len(chunks), "questions": {"answerable": len(ids), "searched": len(searched)},
            "query_embed_seconds": seconds[name],
            "floor": {"min_similarity": config.MIN_SIMILARITY, "top10_cut_short": seen[name]["short"],
                      "median_top1_cosine": float(np.median(seen[name]["top1"])),
                      "median_tenth_cosine": float(np.median(seen[name]["tenth"]))},
            "metrics": {("mrr" if m == "reciprocal_rank" else m): with_ci([per[name][i][m] for i in ids]) for m in NAMES},
            "by_type": by_type(cases, per[name], NAMES), "paired_vs_minilm": paired, "per_case": per[name],
        }
        (RESULTS_DIR / f"embeddings_{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8",
                                                            newline="\n")
        print(f"{label}: " + ", ".join(f"{k} {p['this']:.3f} ({p['difference']:+.3f} [{p['ci'][0]:+.3f}, "
                                       f"{p['ci'][1]:+.3f}])" for k, p in paired.items())
              + f"; cut short {seen[name]['short']}, top-1 cosine {result['floor']['median_top1_cosine']:.2f}",
              flush=True)
    from tools import roadmap

    roadmap.main([])
    return 0


if __name__ == "__main__":
    sys.exit(main())
