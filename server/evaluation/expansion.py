"""Query expansion measured on search alone (ROADMAP 5.2 multi-query, 5.3 HyDE).

    python -m evaluation.expansion multi-query --answers 5225e2190219
    python -m evaluation.expansion hyde
    ... --host bedrock     (write them with gpt-oss-20b on Bedrock: Groq's free day is 100 20b requests)

Every answerable golden case is searched again with the exact query and filter
its cached answer searched with (Build C's answers by default), twice:
- **before:** the build's search, the question alone, top 20 ordered by the reranker;
- **after:** the question plus the expansion's queries, each searched within the
  same filings, fused with RRF (`ingestion.pipeline.fuse`), top 20 ordered by the
  same reranker against the question itself;
  for HyDE, **after** is HyDE alone: the hypothetical passage's search (its
  vector, the question's words for the keyword half) in place of the question's;
- **union:** the question's list and the expansion's, the reranker ordering every
  chunk in any of them and keeping its best 20 (no RRF cut first). Its own row.

The answer model is given all 20 (Build C), so **recall@20 is the measure that
can move an answer**: evidence the 20 did not hold before. Recall@5, MRR and
nDCG@10 are read from the same reranked 20. `union_recall` is the evidence
anywhere in the lists before the cut to 20: what a larger rerank pool could reach.

The expansion is written once per case by the cheap model (the pipeline's own
stage, `backend.multi_query`) and cached under data/expansion/, keyed by the
prompt, schema and stage settings, so a rerun costs no model call. Searches are
saved per case as they finish, so a run Neon cuts short resumes.

Writes evaluation/results/{multi_query,multi_query_union,hyde,hyde_union}_retrieval.json:
retrieval-only Results rows with their paired differences, overall and by type, and the time added.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from db.store import Filters
from evaluation import answers, golden, judge, metrics
from evaluation import snapshot as snap
from evaluation.evaluate import (RESULTS_DIR, _located, by_type, chunk_ranges, commit, searched_again,
                                 span_ranges, with_ci)
from ingestion.pipeline import fuse, search_lists
from utils import config, logs, prompts

NAMES = ["recall_at_5", "recall_at_10", "recall_at_20", "reciprocal_rank", "ndcg_at_10"]
VARIANTS = {  # name: (Results row, results file, order)
    "multi-query": ("Multi-query: 3 queries + RRF, mxbai top 20 (retrieval only)", "multi_query_retrieval", 30),
    "hyde": ("HyDE alone, mxbai top 20 (retrieval only)", "hyde_retrieval", 32),
}
UNION = {"multi-query": ("Multi-query: 3 queries, mxbai over every candidate (retrieval only)",
                         "multi_query_union_retrieval", 31),
         "hyde": ("HyDE + question, mxbai over every candidate (retrieval only)", "hyde_union_retrieval", 33)}
BUILD_C_ANSWERS = "5225e2190219"
#: gpt-oss-20b on Bedrock: the same weights as Groq's, for when Groq's free day
#: (100 requests on 20b since 2026-12) cannot cover a run. Evaluation only; the
#: app's 20b stages have no Bedrock twin (config.BEDROCK_TWINS).
BEDROCK_20B = "openai.gpt-oss-20b"
EXPANSION_DIR = config.DATA_DIR / "expansion"


# --- Writing the expansion, once per case ------------------------------------------------

def settings_key(variant: str, host: str = "groq") -> str:
    """What decides the expansion a case gets: its prompt, schema and stage settings."""
    from backend import hyde
    from schemas import HypotheticalPassage, SearchQueries

    if variant == "hyde":
        stage, prompt, schema, extra = ("hyde", prompts.hyde_prompt("{query}"), HypotheticalPassage,
                                        hyde.FIGURE.pattern)
    else:
        stage, prompt, schema, extra = ("expand", prompts.multi_query_prompt("{query}"), SearchQueries,
                                        config.MULTI_QUERY_COUNT)
    blob = json.dumps({
        "variant": variant,
        "host": host,
        "prompt": prompt,
        "schema": schema.response_schema(),
        "stage": config.GROQ_STAGES[stage],
        "temperature": config.GROQ_STAGE_TEMPERATURES.get(stage, config.GROQ_TEMPERATURE),
        "count": extra,
    }, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def expansion_for(variant: str, case_id: str, query: str, provider, directory: Path) -> dict:
    """The cached expansion for one case, written by the model the first time."""
    from backend import hyde, multi_query

    path = directory / f"{case_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    usage: list[dict] = []
    started = time.monotonic()
    metered = provider.metered(usage.append)
    if variant == "hyde":
        result = hyde.write(query, provider=metered)
        texts = [result.passage] if result.passage else []
    else:
        result = multi_query.expand(query, provider=metered)
        texts = result.queries
    entry = {"query": query, "queries": texts, "reason": result.reason,
             "seconds": time.monotonic() - started, "usage": usage}
    if result.reason == "written by the model":   # a failed call is not cached: the next run asks again
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


# --- Scoring -----------------------------------------------------------------------------

def ranges(hits) -> list[dict]:
    return [{"accession": c.accession, "start_char": c.start_char, "end_char": c.end_char} for c, _ in hits]


def scores(case: golden.GoldenCase, hits) -> dict[str, float]:
    found = metrics.score_question(_located(chunk_ranges(ranges(hits))), span_ranges(case), ks=(5, 10, 20))
    return {name: found[name] for name in NAMES}


def union_recall(case: golden.GoldenCase, lists) -> float:
    """The share of the case's evidence anywhere in the lists, before any cut."""
    seen, union = set(), []
    for hits in lists:
        for chunk, cosine in hits:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                union.append((chunk, cosine))
    if not union:
        return 0.0
    n = len(union)
    return metrics.score_question(_located(chunk_ranges(ranges(union))), span_ranges(case), ks=(n,))[f"recall_at_{n}"]


def progress_file(out: str, answers_name: str, key: str) -> Path:
    return config.DATA_DIR / "retrieval_only" / f"{out}_{answers_name}_{key}.jsonl"


def compare_one(case, record: dict, extra: list[str], store, variant: str = "multi-query") -> dict:
    """Before and after for one case: the searches, the reranks, their scores and times."""
    from vectorstore import reranker

    query, k = record["search_query"], config.RERANK_CANDIDATES
    narrowed = Filters(accessions=tuple(record["filter"])) if record.get("filter") else None
    started = time.monotonic()
    own = search_lists(store, [query], k, filters=narrowed)
    own_seconds = time.monotonic() - started
    started = time.monotonic()
    # HyDE's passage is searched by meaning; its keyword half reads the question.
    words = [query] * len(extra) if variant == "hyde" else None
    more = search_lists(store, extra, k, filters=narrowed, keywords=words) if extra else []
    extra_seconds = time.monotonic() - started
    lists = own + more

    spent = reranker.timing.seconds
    before = reranker.rerank(query, own[0], config.TOP_K)
    before_rerank = reranker.timing.seconds - spent
    spent = reranker.timing.seconds
    if not more:
        after = before
    elif variant == "hyde":                                   # HyDE alone, in place of the question
        after = reranker.rerank(query, more[0], config.TOP_K)
    else:
        after = reranker.rerank(query, fuse(lists, k), config.TOP_K)
    after_rerank = reranker.timing.seconds - spent
    spent = reranker.timing.seconds
    every = fuse(lists, sum(len(h) for h in lists))           # every chunk once, in RRF order
    union = reranker.rerank(query, every, config.TOP_K) if more else before
    union_rerank = reranker.timing.seconds - spent

    seen = [(c["accession"], c["start_char"], c["end_char"]) for c in record["contexts"]]
    return {
        "id": case.id, "before": scores(case, before), "after": scores(case, after), "union": scores(case, union),
        "union_recall": union_recall(case, lists), "union_size": len({c.chunk_id for h in lists for c, _ in h}),
        "new_in_20": len({c.chunk_id for c, _ in after} - {c.chunk_id for c, _ in before}),
        "drift": [(c.accession, c.start_char, c.end_char) for c, _ in before] != seen,
        "queries": len(extra),
        "seconds": {"search_question": own_seconds, "search_extra": extra_seconds,
                    "rerank_before": before_rerank, "rerank_after": after_rerank, "rerank_union": union_rerank},
    }


def timing(done: dict, generated: dict) -> dict:
    """What the expansion adds to a question: the model call, the extra searches, and any rerank difference."""
    def p(values, q):
        return float(np.percentile(values, q)) if values else 0.0

    calls = [g["seconds"] for g in generated.values() if g.get("seconds")]
    extra = [e["seconds"]["search_extra"] for e in done.values() if e.get("queries")]
    own = [e["seconds"]["search_question"] for e in done.values() if "seconds" in e]
    tokens = [sum(u.get("prompt_tokens", 0) + u.get("completion_tokens", 0) for u in g.get("usage", []))
              for g in generated.values()]
    return {"model_call": {"p50": p(calls, 50), "p95": p(calls, 95), "n": len(calls)},
            "extra_searches": {"p50": p(extra, 50), "p95": p(extra, 95)},
            "question_search": {"p50": p(own, 50), "p95": p(own, 95)},
            "tokens_per_question": float(np.mean(tokens)) if tokens else 0.0,
            "note": "searches from this desktop to Neon (us-east-2), ~0.4 s a round trip"}


def main(argv: list[str] | None = None) -> int:
    from backend.llm import get_provider
    from vectorstore import reranker

    parser = argparse.ArgumentParser(prog="python -m evaluation.expansion", description=__doc__.split("\n\n")[0])
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--answers", default=BUILD_C_ANSWERS, help="the cached answer set to read (default: Build C's)")
    parser.add_argument("--host", choices=("groq", "bedrock"), default="groq",
                        help="where gpt-oss-20b writes the expansion")
    args = parser.parse_args(argv)
    logs.setup()
    if args.host == "bedrock":
        config.BEDROCK_TWINS = {**config.BEDROCK_TWINS, config.GROQ_CHEAP_MODEL: BEDROCK_20B}
        config.ANSWER_HOST = "bedrock"
    snapshot = snap.load()
    cases = judge.answerable(golden.load(golden.GOLDEN))
    answer_dir = config.ANSWER_CACHE_DIR / args.answers
    key = settings_key(args.variant, args.host)
    expansion_dir = EXPANSION_DIR / f"{args.variant}_{key}"
    label, out, order = VARIANTS[args.variant]
    provider = get_provider("groq")
    reranker.model(config.RERANKER)                     # load before anything is timed

    saved = progress_file(out, answer_dir.name, key)
    saved.parent.mkdir(parents=True, exist_ok=True)
    lines = saved.read_text(encoding="utf-8").splitlines() if saved.exists() else []
    done = {e["id"]: e for e in map(json.loads, lines)}
    generated: dict[str, dict] = {}
    print(f"{len(cases)} answerable cases; answers {answer_dir.name}; expansion {expansion_dir.name}"
          + (f"; {len(done)} already searched" if done else ""), flush=True)

    started = time.monotonic()
    with answers.open_store(snapshot) as store:
        for n, case in enumerate(cases, 1):
            if n % 10 == 0:
                print(f"  {n} of {len(cases)} ({time.monotonic() - started:.0f}s)", flush=True)
            path = answer_dir / f"{case.id}.json"
            if not path.exists():
                print(f"no cached answer for {case.id} in {answer_dir.name}")
                return 1
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["route"] != "retrieval" or not record["contexts"]:
                if case.id not in done:
                    done[case.id] = {"id": case.id, "before": dict.fromkeys(NAMES, 0.0),
                                     "after": dict.fromkeys(NAMES, 0.0), "union": dict.fromkeys(NAMES, 0.0),
                                     "union_recall": 0.0, "queries": 0,
                                     "drift": False, "new_in_20": 0}
                continue
            generated[case.id] = expansion_for(args.variant, case.id, record["search_query"], provider, expansion_dir)
            if case.id in done:
                continue
            extra = generated[case.id]["queries"]
            entry = searched_again(store, lambda: compare_one(case, record, extra, store, args.variant), case.id)
            done[case.id] = entry
            with saved.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry) + "\n")
    print(f"searched in {time.monotonic() - started:.0f}s", flush=True)

    ids = [c.id for c in cases]
    union = [done[i]["union_recall"] for i in ids]
    drift = [i for i in ids if done[i]["drift"]]
    failed = [i for i, g in generated.items() if g["reason"] != "written by the model"]
    head, dirty = commit()
    now = datetime.now(timezone.utc)
    rerank_union = [done[i]["seconds"]["rerank_union"] for i in ids if done[i].get("queries")]
    rerank_20 = [done[i]["seconds"]["rerank_after"] for i in ids if done[i].get("queries")]
    for side, (label, out, order) in (("after", VARIANTS[args.variant]), ("union", UNION[args.variant])):
        per = {"before": {i: done[i]["before"] for i in ids}, "after": {i: done[i][side] for i in ids}}
        out_metrics, paired = {}, {}
        for name in NAMES:
            key_ = "mrr" if name == "reciprocal_rank" else name
            before, after = [per["before"][i][name] for i in ids], [per["after"][i][name] for i in ids]
            out_metrics[key_] = with_ci(after)
            diff, lo, hi = metrics.paired_difference(before, after)
            paired[key_] = {"before": float(np.mean(before)), "after": float(np.mean(after)), "difference": diff,
                            "ci": [lo, hi]}
        result = {
            "configuration": label, "order": order,
            "date": now.date().isoformat(), "timestamp": int(now.timestamp()), "commit": head,
            "uncommitted_changes": dirty, "snapshot": f"v{snapshot['version']}", "answers": answer_dir.name,
            "expansion": expansion_dir.name, "expansion_host": args.host, "questions": {"answerable": len(ids)},
            "metrics": out_metrics,
            "by_type": {"before": by_type(cases, per["before"], NAMES), "after": by_type(cases, per["after"], NAMES)},
            "compared_with": "Build C's search: the question alone, mxbai top 20, same queries and filters",
            "reranked": ("every chunk in any of the lists (the union), best 20 kept" if side == "union"
                         else "the hypothetical passage's own top 20" if args.variant == "hyde"
                         else "the RRF top 20 of the fused lists"),
            "paired": paired,
            "union_recall": float(np.mean(union)),
            "new_in_20": float(np.mean([done[i].get("new_in_20", 0) for i in ids])),
            "expansion_failed": failed,
            "drift": drift,
            "timing": {**timing(done, generated),
                       "rerank": {"p50": float(np.percentile(rerank_union if side == "union" else rerank_20, 50))
                                  if rerank_20 else 0.0,
                                  "pairs_p50": float(np.percentile([done[i]["union_size"] for i in ids
                                                                    if done[i].get("queries")], 50))
                                  if side == "union" and rerank_20 else float(config.RERANK_CANDIDATES)}},
            "per_case": per,
            "queries": {i: generated[i]["queries"] for i in generated},
        }
        (RESULTS_DIR / f"{out}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8", newline="\n")
        print(f"{label}:")
        for name, p in paired.items():
            print(f"  {name:13} {p['before']:.3f} -> {p['after']:.3f}  diff {p['difference']:+.3f} "
                  f"[{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]")
        for t, row in result["by_type"]["after"].items():
            base = result["by_type"]["before"][t]
            print(f"  {t:14} recall@20 {base['recall_at_20']:.2f} -> {row['recall_at_20']:.2f}   "
                  f"recall@5 {base['recall_at_5']:.2f} -> {row['recall_at_5']:.2f}")
        t = result["timing"]
        print(f"  rerank p50 {t['rerank']['p50']:.2f}s over {t['rerank']['pairs_p50']:.0f} passages")
    from tools import roadmap

    roadmap.main([])
    saved.unlink(missing_ok=True)
    t = timing(done, generated)
    print(f"  evidence anywhere in the lists (union): {np.mean(union):.3f}")
    print(f"  time added: model call p50 {t['model_call']['p50']:.2f}s, extra searches p50 "
          f"{t['extra_searches']['p50']:.2f}s; {t['tokens_per_question']:.0f} tokens a question")
    print(f"  drift from the cached answers' 20: {len(drift)} {drift[:5]}; expansion failed: {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
