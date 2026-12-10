"""Several rerankers on the same top 20, in one pass (5.1, after the first tie).

    python -m evaluation.rerankers                      (every model below)
    python -m evaluation.rerankers --models gte-modernbert minilm-int8

For every answerable golden case, the query and filter its cached answer
searched with (temperature 0, answers bc85d5976596) are searched once for the
top 20, without a reranker. Each reranker then re-orders that same list, twice:
on the passage as stored ("plain"), and with a one-line header in front of it
naming the company, form, fiscal period and section ("header"), since a passage
read alone does not say which filing it is from.

Recall@5, recall@10, MRR and nDCG@10 are scored on each re-ordered list and
paired against the search order, as `evaluation.retrieval_only` scores them.
Nothing here calls an answer model or the judge: it costs nothing but time.

Everything is saved as it is computed (data/rerankers/): the candidate lists,
and each model's scores per case, so a run cut short by Neon (5.1) or stopped
on purpose picks up where it stopped. Writes evaluation/results/rerankers_compare.json
(no Results row: one row per model and variant would swamp the table; the
winner gets its row when it is used).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from evaluation import golden, judge, metrics
from evaluation.evaluate import RESULTS_DIR, _located, by_type, chunk_ranges, commit, span_ranges, with_ci
from utils import config, logs

ANSWERS = "bc85d5976596"            # the temperature-0 answer set (NEO, R6)
WORK_DIR = config.DATA_DIR / "rerankers"
OUT = RESULTS_DIR / "rerankers_compare.json"
NAMES = ["recall_at_5", "recall_at_10", "reciprocal_rank", "ndcg_at_10"]
VARIANTS = ("plain", "header")


@dataclass(frozen=True)
class Model:
    name: str
    repo: str              # Hugging Face id, or the ONNX export's directory under data/models
    params: str
    onnx: bool = False     # run with onnxruntime (as on Render) rather than sentence-transformers


MODELS = {m.name: m for m in [
    Model("minilm-int8", "reranker-int8", "22M", onnx=True),            # the first 5.1 run
    Model("mxbai-xsmall", "mixedbread-ai/mxbai-rerank-xsmall-v1", "71M"),
    Model("gte-modernbert", "Alibaba-NLP/gte-reranker-modernbert-base", "149M"),
    Model("bge-v2-m3", "BAAI/bge-reranker-v2-m3", "568M"),
    # The winner as it would run in production (NEO, D12): ONNX, fp32 and int8, on RERANKER_THREADS.
    Model("gte-onnx", "reranker-gte", "149M", onnx=True),
    Model("gte-onnx-int8", "reranker-gte-int8", "149M", onnx=True),
    Model("mxbai-onnx", "reranker-mxbai", "71M", onnx=True),        # the owner's build (Build C)
]}


def header(c: dict) -> str:
    """The same line the pipeline's reranker reads (vectorstore.reranker.header)."""
    from vectorstore import reranker

    return reranker.header(c["ticker"], c["form"], c["fiscal_year"], c["fiscal_period"], c["section"], c["text"])


# --- Candidates: the top 20 of search alone, once ---------------------------------------

def candidates(cases: list[golden.GoldenCase]) -> dict[str, dict]:
    """case id -> {"query", "chunks": [...20, search order]}; searched once and saved."""
    path = WORK_DIR / f"candidates_{ANSWERS}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from db import connection
    from db.keyword import LakebaseKeyword
    from db.store import Filters, PgVectorStore
    from evaluation import snapshot as snap
    from ingestion.pipeline import retrieve

    snapshot = snap.load()
    answer_dir = config.ANSWER_CACHE_DIR / ANSWERS
    out: dict[str, dict] = {}
    conn = None
    for n, case in enumerate(cases, 1):
        record = json.loads((answer_dir / f"{case.id}.json").read_text(encoding="utf-8"))
        if record["route"] != "retrieval" or not record["contexts"]:
            continue
        f = Filters(accessions=tuple(record["filter"])) if record.get("filter") else None
        for attempt in range(1, 5):
            try:
                if conn is None:
                    conn = connection.connect()
                    conn.autocommit = True
                    store = PgVectorStore(conn, scope=Filters.snapshot(snapshot), kinds=("text",),
                                          keyword=LakebaseKeyword.for_snapshot(conn, snapshot, kinds=("text",)))
                hits = retrieve(store, record["search_query"], k=config.RERANK_CANDIDATES, filters=f, rerank=False)
                break
            except Exception as error:          # Neon drops a long session now and then
                if attempt == 4:
                    raise
                print(f"  connection lost on {case.id} ({str(error).splitlines()[0]}); reconnecting", flush=True)
                conn = None
                time.sleep(5 * attempt)
        out[case.id] = {"query": record["search_query"], "chunks": [
            {"accession": c.accession, "start_char": c.start_char, "end_char": c.end_char, "text": c.text,
             "ticker": c.ticker, "form": c.form, "fiscal_year": c.fiscal_year,
             "fiscal_period": c.fiscal_period, "section": c.section} for c, _ in hits]}
        if n % 10 == 0:
            print(f"  searched {n} of {len(cases)}", flush=True)
    if conn is not None:
        conn.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


# --- Scoring ------------------------------------------------------------------------------

def scorer(model: Model):
    """A function (query, passages) -> logits."""
    if model.onnx:
        from tools.onnx_runtime import OnnxModel

        onnx = OnnxModel(config.DATA_DIR / "models" / model.repo, threads=config.RERANKER_THREADS)
        return lambda q, ps: np.asarray(onnx.score([q] * len(ps), ps), dtype=np.float32).reshape(len(ps), -1)[:, 0]
    import torch
    from sentence_transformers import CrossEncoder

    # float32: some repos ship float16 weights, which a CPU runs slowly and less exactly.
    encoder = CrossEncoder(model.repo, max_length=512, device="cpu", model_kwargs={"dtype": torch.float32})
    return lambda q, ps: np.asarray(encoder.predict([(q, p) for p in ps], batch_size=10,
                                                    show_progress_bar=False), dtype=np.float32).reshape(-1)


def scores_for(model: Model, cands: dict[str, dict]) -> dict[str, dict]:
    """case id -> {"plain": [...], "header": [...], "seconds": {...}}, saved case by case."""
    path = WORK_DIR / f"{model.name}_{ANSWERS}.jsonl"
    done = {}
    if path.exists():
        done = {e["id"]: e for e in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    todo = [i for i in cands if i not in done]
    if not todo:
        return done
    print(f"{model.name} ({model.params}): {len(done)} case(s) kept, {len(todo)} to score", flush=True)
    score = scorer(model)
    score("warm up", ["a passage"])
    with path.open("a", encoding="utf-8") as file:
        for n, case_id in enumerate(todo, 1):
            c = cands[case_id]
            entry = {"id": case_id, "seconds": {}}
            for variant in VARIANTS:
                passages = [ch["text"] if variant == "plain" else header(ch) for ch in c["chunks"]]
                started = time.perf_counter()
                entry[variant] = score(c["query"], passages).tolist() if passages else []
                entry["seconds"][variant] = time.perf_counter() - started
            file.write(json.dumps(entry) + "\n")
            file.flush()
            done[case_id] = entry
            if n % 10 == 0:
                print(f"  {model.name}: {n} of {len(todo)}", flush=True)
    return done


def ranked(chunks: list[dict], logits: list[float] | None) -> list[dict]:
    if logits is None:
        return chunks
    return [chunks[i] for i in np.argsort(-np.asarray(logits), kind="stable")]


def retrieval(case: golden.GoldenCase, chunks: list[dict]) -> dict[str, float]:
    spans = span_ranges(case)
    order = _located(chunk_ranges(chunks))
    s = metrics.score_question(order, spans, ks=(5, 10))
    return {k: s[k] for k in NAMES}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.rerankers", description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args(argv)
    logs.setup()
    cases = judge.answerable(golden.load(golden.GOLDEN))
    cands = candidates(cases)
    print(f"{len(cands)} of {len(cases)} answerable cases searched; top {config.RERANK_CANDIDATES} each", flush=True)

    zero = dict.fromkeys(NAMES, 0.0)
    per = {"search": {c.id: retrieval(c, cands[c.id]["chunks"]) if c.id in cands else zero for c in cases}}
    timing = {}
    # Score the models asked for; report every model whose scores are all saved, so a
    # run for one model does not drop the others from the table.
    for name in args.models:
        scores_for(MODELS[name], cands)
    def saved(n: str) -> int:
        path = WORK_DIR / f"{n}_{ANSWERS}.jsonl"
        return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0

    reported = [n for n in MODELS if saved(n) >= len(cands)]
    for name in reported:
        model = MODELS[name]
        got = scores_for(model, cands)
        for variant in VARIANTS:
            key = f"{name}/{variant}"
            per[key] = {c.id: retrieval(c, ranked(cands[c.id]["chunks"], got[c.id][variant]))
                        if c.id in cands else zero for c in cases}
            secs = [e["seconds"][variant] for e in got.values()]
            timing[key] = {"p50_seconds": float(np.percentile(secs, 50)), "p95_seconds": float(np.percentile(secs, 95))}

    ids = [c.id for c in cases]
    table = {}
    for key, scores in per.items():
        row = {}
        for name in NAMES:
            m = "mrr" if name == "reciprocal_rank" else name
            base, after = [per["search"][i][name] for i in ids], [scores[i][name] for i in ids]
            diff, lo, hi = metrics.paired_difference(base, after)
            row[m] = {**with_ci(after), "vs_search": {"difference": diff, "ci": [lo, hi]}}
        table[key] = row
    head, dirty = commit()
    now = datetime.now(timezone.utc)
    result = {
        "what": "rerankers on the same top 20 (5.1)", "date": now.date().isoformat(), "commit": head,
        "uncommitted_changes": dirty, "answers": ANSWERS, "candidates": config.RERANK_CANDIDATES,
        "models": {n: {"repo": MODELS[n].repo, "params": MODELS[n].params,
                       "runtime": "onnxruntime" if MODELS[n].onnx else "sentence-transformers, CPU"}
                   for n in reported},
        "table": table, "timing": timing,
        "by_type": {key: by_type(cases, scores, NAMES) for key, scores in per.items()},
        "per_case": per,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n{'':24} recall@5          recall@10  MRR            nDCG@10  p50 s")
    for key, row in table.items():
        d = row["recall_at_5"]["vs_search"]
        mrr = row["mrr"]["vs_search"]
        t = timing.get(key, {}).get("p50_seconds")
        print(f"{key:24} {row['recall_at_5']['value']:.3f} ({d['difference']:+.3f})  "
              f"{row['recall_at_10']['value']:.3f}      {row['mrr']['value']:.3f} ({mrr['difference']:+.3f})  "
              f"{row['ndcg_at_10']['value']:.3f}    {'' if t is None else f'{t:.2f}'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
