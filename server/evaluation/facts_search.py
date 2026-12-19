"""Does fact search find the figures the answers need? (NEO P6; search alone, R15)

    python -m evaluation.facts_search                  (the 7.1 build's answers, atomic_claims)
    python -m evaluation.facts_search --k 6 12 24

No model is called. For each answerable case with figures in its reference answer, the
facts `backend.facts.search` returns for the same question and the same filings (the answer's
own filter, or each step of a split question) are compared with the passages the answer
model was given:

- **Printed figures:** the reference's figures that the case's own evidence quotes print (a
  growth rate or a difference worked out from them is not printed, so no search can find it).
- **Passages:** how many of those the answer model's passages print; **facts:** how many the
  top-k facts hold; **either:** the two together. What facts add is the gap between them.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from backend import facts
from db import connection
from evaluation import claims as claim_stats
from evaluation import figures, golden
from evaluation.evaluate import RESULTS_DIR, commit, with_ci
from utils import config, numbers

SCALES = (1.0, 1e3, 1e6, 1e9)


def printed(case: golden.GoldenCase) -> list[numbers.Figure]:
    """The reference's figures that the case's evidence quotes print."""
    source = " ".join(s.quote for s in case.spans)
    seen = numbers.figures_in(source)
    return [f for f in figures.figures_in(case.answer) if any(numbers.same(f, s) for s in seen)]


def in_facts(figure: numbers.Figure, hits: list[facts.FactHit]) -> bool:
    """The figure is a fact's value, to the figure's own rounding, in any unit (dollars, thousands, millions, billions)."""
    value, places = abs(figure[0]), figure[1]
    for h in hits:
        for scale in SCALES:
            if abs(value * scale - abs(h.value)) <= 0.5 * 10 ** -places * scale + 1e-9:
                return True
    return False


def in_passages(figure: numbers.Figure, texts: list[str]) -> bool:
    return any(numbers.same(figure, f) for t in texts for f in numbers.figures_in(t))


def facts_for(conn, record: dict, k: int, step_k: int) -> list[facts.FactHit]:
    """The facts the pipeline would add for this answer's question."""
    periods = [p["fiscal_period"] for p in (record.get("facets") or {}).get("periods", [])]
    if record["route"] == "decompose" and record.get("split"):
        out, seen = [], set()
        for step in record["split"]["steps"]:
            if not step.get("filter"):
                continue
            for h in facts.search(conn, step["filter"], step["question"],
                                  facts.wants_durations(step["question"], [step.get("fiscal_period")]), step_k):
                if h.id not in seen:
                    seen.add(h.id)
                    out.append(h)
        return out
    if record["route"] != "retrieval" or not record.get("filter"):
        return []
    return facts.search(conn, record["filter"], record["search_query"],
                        facts.wants_durations(record["search_query"], periods), k)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.facts_search", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", default="atomic_claims")
    parser.add_argument("--k", type=int, nargs="+", default=[config.FACT_K])
    parser.add_argument("--step-k", type=int, default=config.FACT_STEP_K)
    parser.add_argument("--save", action="store_true", help="write results/facts_search.json")
    args = parser.parse_args(argv)
    run, records = claim_stats.load_records(args.run)
    records = {r["case_id"]: r for r in records}
    cases = [c for c in golden.load(golden.GOLDEN) if c.spans and c.id in records and printed(c)]
    conn = connection.connect()
    out: dict[int, dict] = {}
    for k in args.k:
        rows = []
        started = time.monotonic()
        for case in cases:
            record = records[case.id]
            texts = [c["text"] for c in record["contexts"] if not c["chunk_id"].startswith("fact:")]
            hits = facts_for(conn, record, k, args.step_k)
            need = printed(case)
            p = [in_passages(f, texts) for f in need]
            f = [in_facts(x, hits) for x in need]
            rows.append({"id": case.id, "type": case.type.value, "route": record["route"], "figures": len(need),
                         "passages": float(np.mean(p)), "facts": float(np.mean(f)),
                         "either": float(np.mean([a or b for a, b in zip(p, f)])), "n_facts": len(hits)})
        out[k] = {"cases": len(rows), "seconds": round(time.monotonic() - started, 1),
                  **{m: with_ci([r[m] for r in rows]) for m in ("passages", "facts", "either")},
                  "gain": with_ci([r["either"] - r["passages"] for r in rows]),
                  "by_type": {t: {m: float(np.mean([r[m] for r in rows if r["type"] == t]))
                                  for m in ("passages", "facts", "either")} | {"n": sum(r["type"] == t for r in rows)}
                              for t in sorted({r["type"] for r in rows})},
                  "per_case": rows}
        o = out[k]
        print(f"k={k}: {o['cases']} cases with printed figures; passages {o['passages']['value']:.3f}, "
              f"facts {o['facts']['value']:.3f}, either {o['either']['value']:.3f} "
              f"(gain {o['gain']['value']:+.3f} [{o['gain']['ci'][0]:+.3f}, {o['gain']['ci'][1]:+.3f}]); "
              f"{o['seconds']}s, {np.mean([r['n_facts'] for r in rows]):.1f} facts a case", flush=True)
        for t, v in o["by_type"].items():
            print(f"    {t:13} n={v['n']:2}  passages {v['passages']:.2f}  facts {v['facts']:.2f}  either {v['either']:.2f}")
    if args.save:
        path = RESULTS_DIR / "facts_search.json"
        path.write_text(json.dumps({"run": args.run, "answers": run["answers"], "commit": commit()[0],
                                    "step_k": args.step_k, "results": {str(k): v for k, v in out.items()}}, indent=2),
                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


