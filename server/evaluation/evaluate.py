"""Run the pipeline over the golden set and write one Results row (ROADMAP 1.8).

    python -m evaluation.evaluate --name "What changed" --out what_changed --order 60 --answer-host bedrock
    ... --added                       # with the questions on the nine added companies too (golden_added.jsonl)

  1. answer    every case, through the pipeline as it runs (answers.py caches each).
  2. retrieve  score the passages the answer model was given, in order, against the golden spans (metrics.py). XBRL
               facts are left out: a fact has no place in a filing's text.
     score     refusals and figures, from the answers alone.
  3. judge     RAGAS on the answerable cases (judge.py).
  4. write     evaluation/results/{out}.json, the Results block of ROADMAP.md, and the run in MLflow (tracking.py).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from evaluation import answers, claims, figures, golden, judge, metrics
from evaluation import snapshot as snap
from ingestion.pipeline import retrieve
from utils import config, logs

RESULTS_DIR = config.PROJECT_ROOT / "evaluation" / "results"


# --- Retrieval --------------------------------------------------------------------------

def span_ranges(case: golden.GoldenCase) -> list[metrics.Range]:
    return [metrics.Range(s.accession, s.start_char, s.end_char) for s in case.spans]


def passages_of(record: dict) -> list[dict]:
    """The filing passages the answer model was given, in order, without the XBRL facts among them."""
    return [c for c in record["contexts"] if c.get("kind") != "fact"]


def located(contexts: list[dict]) -> list[metrics.Range]:
    """Each passage as a stretch of its filing. One that was never located keeps its rank, as a miss."""
    return [metrics.Range(c["accession"], c["start_char"], c["end_char"])
            if c.get("accession") and 0 <= c["start_char"] < c["end_char"] else metrics.Range("", 0, 1)
            for c in contexts]


def retrieval_scores(case: golden.GoldenCase, record: dict) -> dict[str, float]:
    """Recall at 5, 10 and 20, with MRR and nDCG over the first 10."""
    given, spans = located(passages_of(record)), span_ranges(case)
    recalls = metrics.score_question(given, spans, ks=(5, 10, 20))
    ten = metrics.score_question(given[:10], spans, ks=())
    return {**{f"recall_at_{k}": recalls[f"recall_at_{k}"] for k in (5, 10, 20)},
            "reciprocal_rank": ten["reciprocal_rank"], "ndcg_at_10": ten["ndcg_at_10"]}


# --- Refusals and figures (NEO, R2 and R5) ---------------------------------------------

def refusals(cases: list[golden.GoldenCase], records: dict[str, dict]) -> dict:
    """Unanswerable cases declined, and answerable cases wrongly declined: the first alone would read 100% for a
    pipeline that declines everything. `declines_worded` open with "The filing does not say"."""
    from backend import refusal

    unanswerable = [c for c in cases if not c.spans]
    answerable = [c for c in cases if c.spans]
    declined = {c.id for c in cases if records[c.id].get("declined")}
    return {
        "unanswerable": len(unanswerable),
        "unanswerable_declined": sum(c.id in declined for c in unanswerable),
        "answerable": len(answerable),
        "answerable_declined": sum(c.id in declined for c in answerable),
        "wrongly_declined": sorted(c.id for c in answerable if c.id in declined),
        "wrongly_answered": sorted(c.id for c in unanswerable if c.id not in declined),
        "declines": len(declined),
        "declines_worded": sum((records[i].get("response") or "").startswith(refusal.OPENING) for i in declined),
    }


# --- Aggregation ------------------------------------------------------------------------

def with_ci(values: list[float | None]) -> dict:
    """{"value", "ci", "n"} over the values that exist (None and NaN are left out, and n says so)."""
    data = np.array([np.nan if v is None else v for v in values], dtype=float)
    value, low, high = metrics.bootstrap_ci(data)
    return {"value": value, "ci": [low, high], "n": int(np.sum(~np.isnan(data)))}


def by_type(cases: list[golden.GoldenCase], per_case: dict[str, dict], names: list[str]) -> dict:
    """Each metric's mean per question type, for finding where the pipeline fails."""
    out = {}
    for t in sorted({c.type.value for c in cases}):
        ids = [c.id for c in cases if c.type.value == t]
        row = {"n": len(ids)}
        for name in names:
            vals = [per_case[i].get(name) for i in ids]
            vals = [v for v in vals if v is not None and not np.isnan(v)]
            row[name] = float(np.mean(vals)) if vals else None
        out[t] = row
    return out


def commit() -> tuple[str, bool]:
    """The commit the run measured, and whether the working tree had changes on top."""
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.REPO_ROOT, text=True).strip()
        # Tracked files only: an untracked file is not code the run imported.
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "server"],
                                             cwd=config.REPO_ROOT, text=True).strip())
        return head, dirty
    except (OSError, subprocess.CalledProcessError):
        return "", True


def build_result(name: str, order: int, cases: list[golden.GoldenCase], records: dict[str, dict],
                 retrieval: dict[str, dict], grades: dict[str, dict], judge_name: str | None,
                 snapshot: dict, answer_set: str, judge_errors: list[dict] = ()) -> dict:
    """The results file: what the Results table reads, and the detail behind it. A case counts as judged only if every
    metric was graded without an error."""
    answerable = judge.answerable(cases)
    errored = {e["case_id"] for e in judge_errors}
    figure_scores = {c.id: figures.scores(c, records[c.id]) for c in answerable}
    per_case = {c.id: {**retrieval.get(c.id, {}), **grades.get(c.id, {}), **figure_scores.get(c.id, {}),
                       "declined": bool(records[c.id].get("declined"))} for c in cases}
    retrieval_names = ["recall_at_5", "recall_at_10", "recall_at_20", "reciprocal_rank", "ndcg_at_10"]
    out_metrics = {}
    for key in retrieval_names:
        out_metrics["mrr" if key == "reciprocal_rank" else key] = with_ci(
            [retrieval[c.id].get(key) for c in answerable])
    if grades:
        for m in judge.METRICS:
            out_metrics[m] = with_ci([grades.get(c.id, {}).get(m) for c in answerable])
    refused = refusals(cases, records)
    if refused["unanswerable"]:
        out_metrics["refusal_accuracy"] = with_ci(
            [float(not c.spans and bool(records[c.id].get("declined"))) for c in cases if not c.spans])
    out_metrics["wrong_refusal_rate"] = with_ci([float(bool(records[c.id].get("declined"))) for c in answerable])
    out_metrics["figure_recall"] = with_ci([figure_scores[c.id]["figure_recall"] for c in answerable])
    out_metrics["multi_hop_pass"] = with_ci([figure_scores[c.id].get("multi_hop_pass") for c in answerable
                                             if c.type.value == figures.MULTI_HOP_TYPE])
    for c in cases:
        per_case[c.id].update(claims.scores(records[c.id]))
    out_metrics["claims_per_answer"] = with_ci([per_case[c.id]["claims"] for c in answerable])
    out_metrics["compound_claim_rate"] = with_ci([per_case[c.id]["compound_claim_rate"] for c in answerable])
    for c in cases:
        event = records[c.id].get("verdict") or {}
        marks = [m["status"] for m in event.get("claims", [])]
        per_case[c.id]["unsupported_claim_rate"] = marks.count("unsupported") / len(marks) if marks else None
    if any(per_case[c.id]["unsupported_claim_rate"] is not None for c in answerable):
        out_metrics["unsupported_claim_rate"] = with_ci([per_case[c.id]["unsupported_claim_rate"] for c in answerable])
    verdicts = Counter((records[c.id].get("verdict") or {}).get("verdict") for c in cases)
    cost = answers.summarize([records[c.id] for c in cases])
    out_metrics["cost_per_query"] = cost["cost_per_query"]
    out_metrics["p50_seconds"] = cost["p50_seconds"]
    out_metrics["p95_seconds"] = cost["p95_seconds"]
    head, dirty = commit()
    answer_models = Counter(u["model"] for r in records.values() for u in r["usage"] if u.get("stage") == "answer")
    return {
        "configuration": name,
        "order": order,
        "date": datetime.now(timezone.utc).date().isoformat(),
        "timestamp": int(time.time()),
        "commit": head,
        "uncommitted_changes": dirty,
        "snapshot": f"v{snapshot['version']}",
        "answers": answer_set,
        "judge": judge_name,
        "questions": {"all": len(cases), "answerable": len(answerable),
                      "judged": sum(1 for c in answerable if c.id in grades and c.id not in errored)},
        "judge_errors": [{"case_id": e["case_id"], "metric": e["metric"], "error": e["error"]}
                         for e in judge_errors],
        "metrics": out_metrics,
        "cost": cost,
        "structured": cost["structured"],
        "facets": answers.facets_summary(cases, records),
        "routes": dict(Counter(r["route"] for r in records.values())),
        "verdicts": {k: v for k, v in verdicts.items() if k},
        "after_seconds": answers.after_summary([records[c.id] for c in cases]),
        "refusals": refused,
        "answer_models": dict(answer_models),
        "answer_hosts": answer_hosts(records),
        "by_type": by_type(answerable, per_case, retrieval_names + ["figure_recall", "compound_claim_rate", "declined"]
                           + (list(judge.METRICS) if grades else [])),
        "per_case": per_case,
    }


def answer_hosts(records: dict[str, dict]) -> dict[str, int]:
    """How many answers each host wrote, from each answer's last answer call."""
    hosts = Counter()
    for r in records.values():
        calls = [u for u in r["usage"] if u.get("stage") == "answer"]
        if calls:
            hosts[calls[-1]["host"]] += 1
    return dict(hosts)


# --- The run ----------------------------------------------------------------------------

def warm_up(store) -> None:
    """Load the embedder before anything is timed."""
    retrieve(store, "warm-up query", k=1)


RATE_LIMIT_WAIT = 60      # seconds; Groq's limits are per minute
RATE_LIMIT_TRIES = 10


def degraded(record: dict) -> str | None:
    """Why an answer did not run the pipeline as configured, or None: a rate limit in the classifier or the rewriter
    falls back to rules, and leaves an answer that looks normal."""
    if "call failed" in (record.get("intent_reason") or ""):
        return f"the classifier call failed ({record['intent_reason']})"
    if record.get("rewrite_reason") == "rewrite call failed":
        return "the rewrite call failed"
    return None


def answer_one(case, store, answer_dir, sleep=time.sleep) -> dict:
    """One case's answer, as the pipeline runs it. Groq's per-minute limit is waited out, and a degraded answer is
    thrown away and made again."""
    from backend.providers.base import ProviderError

    for attempt in range(RATE_LIMIT_TRIES):
        try:
            record = answers.answer(case, store, answer_dir)
        except ProviderError as exc:
            if "rate limit" not in str(exc).lower() or attempt == RATE_LIMIT_TRIES - 1:
                raise
            print(f"  rate limited; waiting {RATE_LIMIT_WAIT}s", flush=True)
            sleep(RATE_LIMIT_WAIT)
            continue
        why = degraded(record)
        if why is None:
            return record
        (answer_dir / f"{case.id}.json").unlink(missing_ok=True)
        if attempt == RATE_LIMIT_TRIES - 1:
            raise RuntimeError(f"{case.id}: {why}, {RATE_LIMIT_TRIES} times")
        print(f"  {why}; waiting {RATE_LIMIT_WAIT}s and answering again", flush=True)
        sleep(RATE_LIMIT_WAIT)
    raise AssertionError("unreachable")


def answer_all(cases, store, answer_dir) -> dict[str, dict]:
    records = {}
    for i, case in enumerate(cases, 1):
        cached = (answer_dir / f"{case.id}.json").exists()
        records[case.id] = answer_one(case, store, answer_dir)
        r = records[case.id]
        cost = "?" if r["cost"] is None else f"${r['cost']:.5f}"
        took = "cached" if cached else f"{r['seconds']:5.1f}s {cost}"
        print(f"  [{i:3}/{len(cases)}] {case.id:44} {r['route']:9} {took}", flush=True)
    return records


def judge_all(cases, records) -> tuple[dict[str, dict], str, judge.GradeReport]:
    samples = [judge.sample_for(c, records[c.id]) for c in judge.answerable(cases)]
    metric_set, calls = judge.make_judge()
    name = judge.judge_name()
    cache = judge.ScoreCache(config.JUDGE_CACHE_DIR / "scores.jsonl")
    done = [0]

    def progress(message):
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"  graded {done[0]} so far ({message})", flush=True)

    report = asyncio.run(judge.grade(samples, metric_set, cache, name, calls, on_progress=progress))
    return report.scores(), name, report


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="the Results row's label")
    parser.add_argument("--out", required=True, help="results file name, without .json")
    parser.add_argument("--order", type=int, required=True, help="the row's position in the Results table")
    parser.add_argument("--added", action="store_true", help="also ask golden_added.jsonl, on the nine added companies")
    parser.add_argument("--answers-only", action="store_true", help="generate answers and stop")
    parser.add_argument("--no-judge", action="store_true", help="write the row without RAGAS")
    parser.add_argument("--answer-host", choices=("bedrock",),
                        help="every gpt-oss-120b call on Bedrock, not Groq first")
    args = parser.parse_args(argv)
    config.ANSWER_HOST = args.answer_host
    logs.setup()
    snapshot = snap.load()
    with answers.open_store(snapshot) as store:
        return run(args, snapshot, store)


def run(args, snapshot: dict, store) -> int:
    # Every answer from its stage's own model, never a smaller one. A per-minute limit on Groq is waited out, and only
    # its daily cap sends an answer to the same model on Bedrock; each result records which host wrote each answer.
    config.GROQ_FALLBACK_MODELS = []
    config.BEDROCK_AFTER_WAIT = config.GROQ_MAX_WAIT

    cases = golden.load(golden.GOLDEN) + (golden.load(golden.ADDED) if args.added else [])
    settings = answers.settings_of(store, snapshot)      # saved with the row, and an MLflow run's parameters (8.3)
    answer_set = answers.fingerprint(store, snapshot)
    answer_dir = config.ANSWER_CACHE_DIR / answer_set
    print(f"{len(cases)} cases, snapshot v{snapshot['version']}, {len(store)} chunks in Neon, answers {answer_set}",
          flush=True)

    warm_up(store)
    started = time.monotonic()
    print("answering", flush=True)
    records = answer_all(cases, store, answer_dir)
    print(f"answered in {time.monotonic() - started:.0f}s", flush=True)
    if args.answers_only:
        return 0

    retrieval = {c.id: retrieval_scores(c, records[c.id]) for c in judge.answerable(cases)}

    grades, judge_name, report = {}, None, None
    if not args.no_judge:
        print(f"judging {len(judge.answerable(cases))} answerable cases", flush=True)
        grades, judge_name, report = judge_all(cases, records)
        print(f"  {len(report.rows)} grades: {report.cache_hits} from cache, {report.judge_calls} judge calls, "
              f"{len(report.errors)} errors", flush=True)
        for row in report.errors:
            print(f"  ERROR {row['case_id']} / {row['metric']}: {row['error'][:300]}", flush=True)

    result = build_result(args.name, args.order, cases, records, retrieval, grades, judge_name,
                          snapshot, answer_set, report.errors if report else [])
    result["settings"] = settings
    path = RESULTS_DIR / f"{args.out}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")

    from evaluation import tracking

    tracking.publish(args.out, traces=True)

    m = result["metrics"]
    show = lambda k, f: "—" if m.get(k) is None or (isinstance(m[k], dict) and np.isnan(m[k]["value"])) \
        else (f.format(m[k]["value"]) + f" [{f.format(m[k]['ci'][0])}–{f.format(m[k]['ci'][1])}]"
              if isinstance(m[k], dict) else f.format(m[k]))
    print(f"\n{args.name} -> {path.name}")
    for key in ("recall_at_5", "recall_at_10", "recall_at_20", "mrr", "ndcg_at_10",
                *(judge.METRICS if grades else ()), "figure_recall", "multi_hop_pass"):
        print(f"  {key:20} {show(key, '{:.3f}')}")
    r = result["refusals"]
    print(f"  refusals: unanswerable declined {r['unanswerable_declined']}/{r['unanswerable']}, "
          f"answerable wrongly declined {r['answerable_declined']}/{r['answerable']}")
    print(f"  {'$/query':20} {show('cost_per_query', '${:.5f}')}")
    print(f"  {'p50 / p95':20} {show('p50_seconds', '{:.1f}s')} / {show('p95_seconds', '{:.1f}s')}")
    print(f"  routes {result['routes']}; answer models {result['answer_models']}; "
          f"hosts {result['answer_hosts']}")
    s, f = result["structured"], result["facets"]
    print(f"  invalid replies {s['invalid_replies']} of {s['calls']} calls; declined {s['declined']}")
    if f["read"]:
        print(f"  facets read {f['read']}: company {f['company']:.0%}, exact {f['exact']:.0%}, "
              f"consistent {f['consistent']:.0%}")
    if result["uncommitted_changes"]:
        print("  NOTE: server/ had uncommitted changes; the row names a commit that is not exactly what ran")
    return 1 if report and report.errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
