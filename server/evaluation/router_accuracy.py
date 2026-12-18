"""Router accuracy (ROADMAP 6.3): the confusion matrix, and what each wrong route costs.

    python -m evaluation.router_accuracy            # from server/; answers on Bedrock, as the full runs

1. The 30 route-labelled questions (NEO, R7; `route_labels.jsonl`) are routed twice by
   the classifier and the split rule, as the pipeline routes them: the confusion matrix.
2. Each is then answered once through the whole pipeline (cached under
   `data/answer_cache/route_labels-{fingerprint}`), for what each route costs in money,
   time and model calls, and what came back.
3. Each wrong route (label -> routed) is priced: the money and time it adds or saves,
   from each route's measured cost (retrieval and decompose from the full run, the
   rest from step 2), and what it does to the answer, measured where a full run can
   show it (the split route against 5.4's retrieval on the same golden questions).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

from backend import router
from backend.llm import get_provider
from evaluation import answers, routing
from evaluation import snapshot as snap
from ingestion.filings import source_name
from utils import config, logs
from utils.preprocessing import preprocess

RESULTS = config.PROJECT_ROOT / "evaluation" / "results"
OUT = RESULTS / "router_accuracy.json"
FULL_RUN = "split_route"        # 6.1's row: the routed build's answers, retrieval and decompose
BEFORE_SPLIT = "refusal_path"   # 5.4's row: every golden question on the retrieval route
ROUTES = routing.ROUTES

#: What a wrong route does to the answer, for each kind of mistake. Measured figures are added by `consequences`.
EFFECT = {
    (router.RETRIEVAL, router.DECOMPOSE): "searched per filing and planned: more calls, same filings; "
                                          "a one-filing question gains nothing",
    (router.RETRIEVAL, router.DIRECT): "answered without the filings: no citations, figures from the model's memory",
    (router.RETRIEVAL, router.CALCULATE): "a filing question sent to the calculator, which refuses and passes it to "
                                          "the model unaided",
    (router.RETRIEVAL, router.CLARIFY): "no answer: the user is asked to rephrase a question the filings answer",
    (router.DECOMPOSE, router.RETRIEVAL): "one search shared between periods and no calculator: Q4 and changes "
                                          "worked out by the model or declined",
    (router.DECOMPOSE, router.DIRECT): "a cross-period figure from the model's memory, uncited",
    (router.DECOMPOSE, router.CALCULATE): "the calculator has no figures to work with; passed to the model unaided",
    (router.DECOMPOSE, router.CLARIFY): "no answer to a question the filings answer",
    (router.DIRECT, router.RETRIEVAL): "a general question searched in the filings: an answer from them if they "
                                       "explain it, else a decline",
    (router.DIRECT, router.DECOMPOSE): "a general question planned and searched per filing",
    (router.DIRECT, router.CALCULATE): "the calculator refuses and passes it back to the model",
    (router.DIRECT, router.CLARIFY): "no answer: the user is asked to rephrase",
    (router.CALCULATE, router.RETRIEVAL): "arithmetic searched in the filings and done by the answer model",
    (router.CALCULATE, router.DECOMPOSE): "arithmetic planned and searched per filing",
    (router.CALCULATE, router.DIRECT): "arithmetic done by the model, not the calculator: a figure that can be wrong",
    (router.CALCULATE, router.CLARIFY): "no answer to a sum",
    (router.CLARIFY, router.RETRIEVAL): "a greeting or noise searched and answered from the filings, or declined",
    (router.CLARIFY, router.DECOMPOSE): "noise planned and searched per filing",
    (router.CLARIFY, router.DIRECT): "the model replies to noise: a short answer, no harm beyond the call",
    (router.CLARIFY, router.CALCULATE): "the calculator refuses and passes it to the model",
}


@dataclass
class Labelled:
    """A labelled question in the shape `answers.answer` reads."""

    id: str
    question: str
    history: list = field(default_factory=list)


def matrix(gold: list[str], routed: list[str]) -> dict[str, dict[str, int]]:
    return routing.confusion(gold, routed)


def accuracy(table: dict[str, dict[str, int]]) -> dict:
    total = sum(sum(row.values()) for row in table.values())
    right = sum(table[r][r] for r in table)
    per_route = {r: {"labelled": sum(table[r].values()), "right": table[r][r]} for r in table if sum(table[r].values())}
    return {"right": right, "of": total, "per_route": per_route}


def route_costs(full_run: list[dict], labelled: list[dict]) -> dict[str, dict]:
    """Each route's mean cost, median seconds and calls: retrieval and decompose from the
    full run (101 golden questions), the others from the labelled answers."""
    by_route: dict[str, list[dict]] = {}
    for record in full_run:
        if record["route"] in (router.RETRIEVAL, router.DECOMPOSE):
            by_route.setdefault(record["route"], []).append(record)
    for record in labelled:
        if record["route"] not in (router.RETRIEVAL, router.DECOMPOSE):
            by_route.setdefault(record["route"], []).append(record)
    out = {}
    for name in ROUTES:
        records = by_route.get(name, [])
        if not records:
            continue
        out[name] = {"n": len(records),
                     "cost": statistics.mean(r.get("cost") or 0.0 for r in records),
                     "seconds": statistics.median(r.get("seconds") or 0.0 for r in records),
                     "calls": statistics.mean(r.get("api_calls") or 0 for r in records),
                     "from": "full run" if name in (router.RETRIEVAL, router.DECOMPOSE) else "labelled answers"}
    return out


def consequences(now: dict, before: dict, split_ids: list[str]) -> dict[str, dict]:
    """The answer quality a wrong route costs, where two full runs show it: the golden
    questions the build splits, answered split (`now`) and on retrieval alone (`before`)."""
    def mean(rows, metric, ids):
        values = [rows[i][metric] for i in ids if rows.get(i, {}).get(metric) is not None]
        return (statistics.mean(values), len(values)) if values else (None, 0)

    cross = [i for i in split_ids if now.get(i, {}).get("multi_hop_pass") is not None]
    measured = {"questions": len(split_ids)}
    for metric in ("answer_correctness", "figure_recall", "faithfulness"):
        (split_value, n), (retrieval_value, _) = mean(now, metric, split_ids), mean(before, metric, split_ids)
        if split_value is not None and retrieval_value is not None:
            measured[metric] = {"split": round(split_value, 3), "retrieval": round(retrieval_value, 3),
                                "n": n, "lost_on_retrieval": round(split_value - retrieval_value, 3)}
    measured["multi_hop_pass"] = {"split": sum(now[i]["multi_hop_pass"] for i in cross),
                                  "retrieval": sum(before[i]["multi_hop_pass"] for i in cross), "of": len(cross)}
    declined = lambda rows: sum(1 for i in split_ids if rows.get(i, {}).get("declined"))  # noqa: E731
    measured["declined"] = {"split": declined(now), "retrieval": declined(before)}
    return {f"{router.DECOMPOSE}->{router.RETRIEVAL}": measured}


def wrong_route_costs(costs: dict, table: dict, measured: dict, examples: dict) -> list[dict]:
    """Every wrong route: how often it happened, what it adds in money and time, and what it does."""
    rows = []
    for (label, routed), effect in EFFECT.items():
        here, there = costs.get(label), costs.get(routed)
        key = f"{label}->{routed}"
        rows.append({
            "label": label, "routed": routed, "seen": table[label][routed],
            "extra_cost": round(there["cost"] - here["cost"], 6) if here and there else None,
            "extra_seconds": round(there["seconds"] - here["seconds"], 1) if here and there else None,
            "extra_calls": round(there["calls"] - here["calls"], 2) if here and there else None,
            "effect": effect,
            "measured": measured.get(key),
            "examples": examples.get(key, []),
        })
    return sorted(rows, key=lambda r: (-r["seen"], r["label"], r["routed"]))


def load_run(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def records_of(run: dict) -> list[dict]:
    folder = config.ANSWER_CACHE_DIR / run["answers"]
    return [json.loads((folder / f"{cid}.json").read_text(encoding="utf-8")) for cid in run["per_case"]
            if (folder / f"{cid}.json").exists()]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--passes", type=int, default=2, help="how many times the router is asked")
    args = parser.parse_args(argv)
    logs.setup()
    config.GROQ_FALLBACK_MODELS = []
    config.ANSWER_HOST = "bedrock"
    snapshot = snap.load()
    sources = [source_name(f) for f in snapshot["filings"]]
    rows = routing.load_labels()
    provider = get_provider()

    # 1. Routed twice, as the pipeline routes.
    passes = []
    for _ in range(args.passes):
        routed = {}
        for row in rows:
            query = preprocess(row["question"])
            routed[row["id"]] = ({"route": router.CLARIFY, "reason": "empty question"} if query.is_empty
                                 else routing.route_of(routing._Asked(query.cleaned), sources, provider, split=True))
        passes.append(routed)
    gold = [row["route"] for row in rows]
    table = matrix(gold, [passes[0][row["id"]]["route"] for row in rows])

    # 2. Answered once, through the whole pipeline.
    with answers.open_store(snapshot) as store:
        folder = config.ANSWER_CACHE_DIR / f"route_labels-{answers.fingerprint(store, snapshot)}"
        answered = [answers.answer(Labelled(row["id"], row["question"]), store, folder) for row in rows]
    by_id = {a["case_id"]: a for a in answered}

    # 3. Priced.
    full, before = load_run(FULL_RUN), load_run(BEFORE_SPLIT)
    full_records = records_of(full)
    split_ids = [r["case_id"] for r in full_records if r["route"] == router.DECOMPOSE]
    costs = route_costs(full_records, answered)
    measured = consequences(full["per_case"], before["per_case"], split_ids)
    examples: dict[str, list] = {}
    for row in rows:
        got = passes[0][row["id"]]["route"]
        if got != row["route"]:
            answer = by_id[row["id"]]
            examples.setdefault(f"{row['route']}->{got}", []).append({
                "id": row["id"], "question": row["question"], "reason": passes[0][row["id"]]["reason"],
                "answered_on": answer["route"], "declined": answer["declined"],
                "cost": answer["cost"], "seconds": answer["seconds"],
                "response": (answer["response"] or "")[:240]})
    report = {
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "questions": len(rows), "passes": args.passes, "labels": dict(Counter(gold)),
        "confusion": table,
        "accuracy": accuracy(table),
        "routes_differ_between_passes": sorted(r["id"] for r in rows
                                               if len({p[r["id"]]["route"] for p in passes}) > 1),
        "answered_route_differs": sorted(r["id"] for r in rows if by_id[r["id"]]["route"] != passes[0][r["id"]]["route"]),
        "route_costs": costs,
        "wrong_route_costs": wrong_route_costs(costs, table, measured, examples),
        "full_run": {"name": FULL_RUN, "answers": full["answers"]},
        "before_split": {"name": BEFORE_SPLIT, "answers": before["answers"]},
        "labelled_answers": folder.name,
        "per_case": {r["id"]: {"label": r["route"], "routed": [p[r["id"]]["route"] for p in passes],
                               "answered_on": by_id[r["id"]]["route"], "cost": by_id[r["id"]]["cost"],
                               "seconds": by_id[r["id"]]["seconds"], "declined": by_id[r["id"]]["declined"]}
                     for r in rows},
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"right route: {report['accuracy']['right']} of {len(rows)}")
    print("label (rows) x routed (columns):")
    print("  " + " " * 10 + " ".join(f"{n:>9}" for n in ROUTES))
    for g in ROUTES:
        print(f"  {g:10}" + " ".join(f"{table[g][p]:>9}" for p in ROUTES))
    print("route costs:", {k: (round(v["cost"], 5), v["seconds"]) for k, v in costs.items()})
    for w in report["wrong_route_costs"]:
        if w["seen"]:
            print(f"  {w['label']} -> {w['routed']} x{w['seen']}: {w['extra_cost']} $, {w['extra_seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
