"""The split route (ROADMAP 6.1) measured on search alone, before any full run (NEO, R15).

    python -m evaluation.split_search                       (reads 5.4's answers, 32681457079a)
    python -m evaluation.split_search --answers <set>

Every answerable golden case the split route would take (`backend.decompose.wanted`,
on the intent and facets its cached answer read) is planned by gpt-oss-120b on
Bedrock and searched step by step, each step in its own filing
(`decompose.search_steps`, the question's own filter where a step names none).
Its 20 interleaved passages are scored against the 20 the cached answer was
given (HyDE beside the question, mxbai over every candidate). Cases the route
does not take keep their 20, so the row covers all 89 answerable cases.

Every measure is read from the 20 passages in the order the answer model sees
them: recall@5, recall@10, MRR, nDCG@10, recall@20. The plans are cached under
data/decompose/, keyed by the prompt, schema and stage settings, so a rerun
costs no model call.

Writes evaluation/results/split_search_retrieval.json: a retrieval-only row,
paired against the cached answers' passages, overall, by type, and on the split cases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

from backend import decompose
from backend.filters import FacetFilter
from backend.intent_classifier import Intent
from db.store import Filters
from evaluation import answers, golden, judge, metrics
from evaluation import snapshot as snap
from evaluation.evaluate import RESULTS_DIR, _located, by_type, chunk_ranges, commit, searched_again, span_ranges, \
    with_ci
from schemas import Decomposition, QueryFacets
from utils import config, logs, prompts

NAMES = ["recall_at_5", "recall_at_10", "recall_at_20", "reciprocal_rank", "ndcg_at_10"]
REFUSAL_PATH_ANSWERS = "32681457079a"
LABEL, OUT, ORDER = "Split route (retrieval only)", "split_search_retrieval", 36
PLAN_DIR = config.DATA_DIR / "decompose"


def settings_key() -> str:
    """What decides a plan: the planner's prompt, schema, stage settings and host."""
    blob = json.dumps({"prompt": prompts.decompose_prompt("{query}", "{facets}"),
                       "schema": Decomposition.response_schema(), "stage": config.GROQ_STAGES["decompose"],
                       "temperature": config.GROQ_STAGE_TEMPERATURES.get("decompose", config.GROQ_TEMPERATURE),
                       "max_steps": config.DECOMPOSE_MAX_STEPS, "host": "bedrock"}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def plan_for(case_id: str, record: dict, why: str, provider, directory) -> dict:
    """The cached plan for one case, written by the model the first time."""
    path = directory / f"{case_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    facets = QueryFacets.model_validate(record["facets"]) if record.get("facets") else None
    usage: list[dict] = []
    started = time.monotonic()
    split = decompose.plan(record["search_query"], facets, why, provider.metered(usage.append))
    entry = {"query": record["search_query"], "why": why, "reason": split.reason,
             "plan": split.plan.model_dump() if split.plan else None,
             "seconds": time.monotonic() - started, "usage": usage}
    if split.plan is not None:                 # a failed plan is not cached: the next run asks again
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def scored(case: golden.GoldenCase, contexts: list[dict]) -> dict[str, float]:
    found = metrics.score_question(_located(chunk_ranges(contexts)), span_ranges(case), ks=(5, 10, 20))
    return {name: found[name] for name in NAMES}


def search_one(store, record: dict, plan: dict) -> tuple[list[dict], list[dict]]:
    """The split searches for one case: the interleaved 20, and each step's filter."""
    split = decompose.Split(plan["why"], plan=Decomposition.model_validate(plan["plan"]), reason=decompose.PLANNED)
    fallback = FacetFilter(Filters(accessions=tuple(record["filter"])) if record.get("filter") else None, "cached")
    merged = decompose.search_steps(split, store, fallback, config.TOP_K)
    contexts = [{"accession": c.accession, "start_char": c.start_char, "end_char": c.end_char} for c, _ in merged]
    return contexts, [{"question": s.sub.question, "filter": s.accessions, "found": len(s.hits)}
                      for s in split.steps]


def main(argv: list[str] | None = None) -> int:
    from backend.llm import get_provider
    from vectorstore import reranker

    parser = argparse.ArgumentParser(prog="python -m evaluation.split_search", description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers", default=REFUSAL_PATH_ANSWERS, help="the cached answer set to read")
    args = parser.parse_args(argv)
    logs.setup()
    config.ANSWER_HOST = "bedrock"               # gpt-oss-120b on Bedrock, as the full runs answer
    snapshot = snap.load()
    cases = judge.answerable(golden.load(golden.GOLDEN))
    answer_dir = config.ANSWER_CACHE_DIR / args.answers
    plan_dir = PLAN_DIR / settings_key()
    provider = get_provider("groq")
    reranker.model(config.RERANKER)

    before, after, split_ids, steps_of, plans = {}, {}, [], {}, {}
    started = time.monotonic()
    with answers.open_store(snapshot) as store:
        for n, case in enumerate(cases, 1):
            if n % 10 == 0:
                print(f"  {n} of {len(cases)} ({time.monotonic() - started:.0f}s)", flush=True)
            record = json.loads((answer_dir / f"{case.id}.json").read_text(encoding="utf-8"))
            before[case.id] = scored(case, record["contexts"])
            after[case.id] = before[case.id]
            if record["route"] != "retrieval" or not record["contexts"]:
                continue
            intent = Intent(record["intent"], True, record["intent_method"] or "", record["intent_reason"] or "")
            facets = QueryFacets.model_validate(record["facets"]) if record.get("facets") else None
            why = decompose.wanted(intent, facets)
            if why is None:
                continue
            plans[case.id] = plan_for(case.id, record, why, provider, plan_dir)
            if plans[case.id]["plan"] is None:
                print(f"  {case.id}: no plan ({plans[case.id]['reason']}); kept as one search", flush=True)
                continue
            contexts, steps = searched_again(store, lambda: search_one(store, record, plans[case.id]), case.id)
            after[case.id], steps_of[case.id] = scored(case, contexts), steps
            split_ids.append(case.id)
    print(f"searched in {time.monotonic() - started:.0f}s; {len(split_ids)} cases split", flush=True)

    ids = [c.id for c in cases]
    paired, on_split, out_metrics = {}, {}, {}
    for name in NAMES:
        key = "mrr" if name == "reciprocal_rank" else name
        b, a = [before[i][name] for i in ids], [after[i][name] for i in ids]
        out_metrics[key] = with_ci(a)
        diff, lo, hi = metrics.paired_difference(b, a)
        paired[key] = {"before": float(np.mean(b)), "after": float(np.mean(a)), "difference": diff, "ci": [lo, hi]}
        b, a = [before[i][name] for i in split_ids], [after[i][name] for i in split_ids]
        if split_ids:
            diff, lo, hi = metrics.paired_difference(b, a)
            on_split[key] = {"before": float(np.mean(b)), "after": float(np.mean(a)), "difference": diff,
                             "ci": [lo, hi]}
    calls = [p["seconds"] for p in plans.values() if p.get("seconds")]
    head, dirty = commit()
    now = datetime.now(timezone.utc)
    result = {
        "configuration": LABEL, "order": ORDER,
        "date": now.date().isoformat(), "timestamp": int(now.timestamp()), "commit": head,
        "uncommitted_changes": dirty, "snapshot": f"v{snapshot['version']}", "answers": answer_dir.name,
        "plans": plan_dir.name, "questions": {"answerable": len(ids), "split": len(split_ids)},
        "metrics": out_metrics,
        "compared_with": "the cached answers' 20 passages (HyDE + question, mxbai over every candidate)",
        "paired": paired, "paired_on_split_cases": on_split,
        "by_type": {"before": by_type(cases, before, NAMES), "after": by_type(cases, after, NAMES)},
        "planner": {"p50_seconds": float(np.percentile(calls, 50)) if calls else None,
                    "p95_seconds": float(np.percentile(calls, 95)) if calls else None,
                    "failed": [i for i, p in plans.items() if p["plan"] is None]},
        "per_case": {"before": before, "after": after},
        "split": {i: {"why": plans[i]["why"], "plan": plans[i]["plan"], "steps": steps_of.get(i)} for i in plans},
    }
    (RESULTS_DIR / f"{OUT}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8", newline="\n")
    print(f"{LABEL}: {len(split_ids)} of {len(ids)} answerable cases split")
    for title, block in (("all answerable", paired), ("split cases", on_split)):
        print(f"  {title}:")
        for name, p in block.items():
            print(f"    {name:13} {p['before']:.3f} -> {p['after']:.3f}  diff {p['difference']:+.3f} "
                  f"[{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]")
    for t, row in result["by_type"]["after"].items():
        base = result["by_type"]["before"][t]
        print(f"  {t:14} recall@20 {base['recall_at_20']:.2f} -> {row['recall_at_20']:.2f}   "
              f"recall@5 {base['recall_at_5']:.2f} -> {row['recall_at_5']:.2f}")
    if calls:
        print(f"  planner p50 {np.percentile(calls, 50):.1f}s, p95 {np.percentile(calls, 95):.1f}s")
    from tools import roadmap

    roadmap.main([])
    return 0


if __name__ == "__main__":
    sys.exit(main())
