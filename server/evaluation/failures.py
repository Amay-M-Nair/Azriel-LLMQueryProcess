"""The failure taxonomy (ROADMAP 5.5): every failed question, tagged with its cause.

    python -m evaluation.failures                    (the 5.4 run, refusal_path)
    python -m evaluation.failures --run hyde_full

Reads a full run's results file and its cached answer records; no model is
called. Writes evaluation/results/failure_taxonomy.json.

**A failure** is
- an answerable case that was declined, or answered with answer_correctness
  under CORRECTNESS_CUT, or that states none of the reference's figures, or (a
  cross-period case) not its headline figure (R5's multi-hop pass);
- an unanswerable case that was answered.

**Its cause**, the first of these that holds (ROADMAP 5.5's four, retrieval split
three ways as NEO's 5.x review proposed):
1. `parsing`: some golden span is covered by no chunk the index holds, so no
   search could find it.
2. `retrieval:filter`: the search was kept to filings (4.3) that exclude a
   filing the evidence is in.
3. `retrieval:rewrite`: a follow-up whose facets contradict the golden periods:
   the rewrite resolved it to another period (R4 case 4).
4. `retrieval:ranking`: some evidence is in the filings searched but not among
   the 20 passages the answer model was given.
5. `wrong_refusal`: every piece of evidence was given, and the answer declined.
6. `generation`: every piece of evidence was given, and the answer is wrong;
   or an unanswerable case answered.

**The hand check** is evaluation/failure_review.json: a verdict per tagged case
(real, incomplete, not_a_failure) and whether a wrong figure was stated as the
answer (critical). Cases tagged but not reviewed are listed as unchecked.

Flags say which later phase owns the fix: `q4` (a fourth quarter, the year less
nine months: 6.1), `derived` (a figure worked out from others: 6.1's calculator),
`summary` (6.1's sub-questions, R4 case 6).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np

from evaluation import golden, metrics
from evaluation.evaluate import RESULTS_DIR, _located, chunk_ranges, commit, span_ranges
from evaluation.figures import check as figure_check
from utils import config, logs

CORRECTNESS_CUT = 0.5     # RAGAS answer_correctness: under this, the answer counts as wrong
REVIEW = config.PROJECT_ROOT / "evaluation" / "failure_review.json"
VERDICTS = ("real", "incomplete", "not_a_failure")
CAUSES = ["parsing", "retrieval:filter", "retrieval:rewrite", "retrieval:ranking", "wrong_refusal", "generation"]


def gold_periods(case: golden.GoldenCase) -> set[tuple]:
    return {(p.ticker, p.fiscal_year, p.fiscal_period) for p in case.about}


def facets_consistent(case: golden.GoldenCase, record: dict) -> bool | None:
    """Whether the facets read fit the golden periods (`answers.facets_summary`'s
    `consistent`), or None when none were read."""
    from evaluation.answers import _fits, expand

    if not record.get("facets"):
        return None
    asked = expand({(p["ticker"], p["fiscal_year"], p["fiscal_period"]) for p in record["facets"]["periods"]})
    gold = gold_periods(case)
    return (bool(asked) and all(any(_fits(a, g) for g in gold) for a in asked)
            and all(any(_fits(a, g) for a in asked) for g in gold))


def given_recall(case: golden.GoldenCase, record: dict) -> float:
    """The share of the case's spans covered by the passages the answer model was given."""
    if not record.get("contexts"):
        return 0.0
    n = len(record["contexts"])
    return metrics.score_question(_located(chunk_ranges(record["contexts"])), span_ranges(case),
                                  ks=(n,))[f"recall_at_{n}"]


def unparsed(case: golden.GoldenCase, indexed: dict[str, list[metrics.Range]]) -> list[int]:
    """The spans (by position) that no stored chunk covers."""
    out = []
    for n, span in enumerate(span_ranges(case)):
        if not any(metrics.covers(chunk, span) for chunk in indexed.get(span.accession, [])):
            out.append(n)
    return out


def failed(case: golden.GoldenCase, record: dict, scores: dict) -> list[str]:
    """Why the case counts as a failure (empty when it does not)."""
    declined = bool(record.get("declined"))
    if not case.spans:
        return [] if declined else ["answered an unanswerable question"]
    why = []
    if declined:
        why.append("declined")
    correctness = scores.get("answer_correctness")
    if not declined and correctness is not None and not np.isnan(correctness) and correctness < CORRECTNESS_CUT:
        why.append(f"correctness {correctness:.2f}")
    figures = figure_check(case, record)
    if not declined and figures is not None and figures["found"] == 0:
        why.append("no reference figure stated")
    if not declined and case.type.value == "cross_period" and figures is not None and not figures["headline"]:
        why.append("headline figure missing")
    return why


def cause(case: golden.GoldenCase, record: dict, missing_from_index: list[int], recall: float) -> str:
    if not case.spans:
        return "generation"
    if missing_from_index:
        return "parsing"
    accessions = {s.accession for s in case.spans}
    if record.get("filter") and not accessions <= set(record["filter"]):
        return "retrieval:filter"
    if case.type.value == "follow_up" and facets_consistent(case, record) is False:
        return "retrieval:rewrite"
    if recall < 1.0:
        return "retrieval:ranking"
    return "wrong_refusal" if record.get("declined") else "generation"


def flags(case: golden.GoldenCase) -> list[str]:
    out = []
    if any(p.fiscal_period == "Q4" for p in case.about):
        out.append("q4")
    if case.calculation:
        out.append("derived")
    if case.type.value == "summary":
        out.append("summary")
    return out


def indexed_chunks(accessions: set[str]) -> dict[str, list[metrics.Range]]:
    """Every searchable chunk of these filings, as ranges (the kinds the build searches)."""
    from db import connection

    out: dict[str, list[metrics.Range]] = defaultdict(list)
    with connection.connect() as conn:
        rows = conn.execute("SELECT accession, start_char, end_char FROM chunks "
                            "WHERE accession = ANY(%s) AND kind = ANY(%s) AND end_char > start_char",
                            [sorted(accessions), list(config.SEARCH_KINDS)]).fetchall()
    for accession, start, end in rows:
        out[accession].append(metrics.Range(accession, start, end))
    return out


def taxonomy(cases: list[golden.GoldenCase], records: dict[str, dict], per_case: dict[str, dict],
             indexed: dict[str, list[metrics.Range]]) -> list[dict]:
    rows = []
    for case in cases:
        record = records[case.id]
        why = failed(case, record, per_case.get(case.id, {}))
        if not why:
            continue
        recall = given_recall(case, record) if case.spans else None
        missing = unparsed(case, indexed) if case.spans else []
        rows.append({
            "id": case.id, "type": case.type.value, "cause": cause(case, record, missing, recall or 0.0),
            "flags": flags(case), "why": why, "evidence_given": recall, "spans_not_indexed": missing,
            "filter": record.get("filter"), "facets_consistent": facets_consistent(case, record),
            "correctness": per_case.get(case.id, {}).get("answer_correctness"),
            "declined": bool(record.get("declined")),
            "question": case.question, "answer": (record.get("response") or "")[:600], "reference": case.answer,
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.failures", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", default="refusal_path", help="the results file to tag, without .json")
    args = parser.parse_args(argv)
    logs.setup()
    result = json.loads((RESULTS_DIR / f"{args.run}.json").read_text(encoding="utf-8"))
    cases = golden.load(golden.GOLDEN)
    answer_dir = config.ANSWER_CACHE_DIR / result["answers"]
    records = {c.id: json.loads((answer_dir / f"{c.id}.json").read_text(encoding="utf-8")) for c in cases}
    indexed = indexed_chunks({s.accession for c in cases for s in c.spans})
    rows = taxonomy(cases, records, result["per_case"], indexed)
    review = json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else {"answers": None, "cases": {}}
    checked = review["cases"] if review["answers"] == result["answers"] else {}
    for r in rows:
        r.update(checked.get(r["id"], {"verdict": "unchecked"}))
    real = [r for r in rows if r["verdict"] == "real"]

    counts = Counter(r["cause"] for r in rows)
    by_type: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_type[r["type"]][r["cause"]] += 1
    flagged = Counter(f for r in rows for f in r["flags"])
    head, dirty = commit()
    out = {
        "run": args.run, "answers": result["answers"], "commit": head, "uncommitted_changes": dirty,
        "date": datetime.now(timezone.utc).date().isoformat(),
        "rules": {"correctness_cut": CORRECTNESS_CUT, "causes": CAUSES},
        "cases": len(cases), "failures": len(rows),
        "by_cause": {c: counts.get(c, 0) for c in CAUSES},
        "by_type": {t: dict(c) for t, c in sorted(by_type.items())},
        "flags": dict(flagged),
        "checked": {v: sum(r["verdict"] == v for r in rows) for v in (*VERDICTS, "unchecked")},
        "real_by_cause": {c: sum(r["cause"] == c for r in real) for c in CAUSES},
        "real_flags": dict(Counter(f for r in real for f in r["flags"])),
        "critical": [r["id"] for r in rows if r.get("critical")],
        "tagged": rows,
    }
    (RESULTS_DIR / "failure_taxonomy.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                                       encoding="utf-8", newline="\n")
    print(f"{len(rows)} failures of {len(cases)} cases (run {args.run}, answers {result['answers']})")
    for c in CAUSES:
        print(f"  {c:18} {counts.get(c, 0)}")
    print(f"  flags: {dict(flagged)}")
    print(f"  hand check: {out['checked']}; real by cause: {out['real_by_cause']}; critical: {out['critical']}")
    for r in rows:
        print(f"  {r['cause']:18} {r['verdict']:13} {r['id']:40} {','.join(r['flags']):12} {'; '.join(r['why'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
