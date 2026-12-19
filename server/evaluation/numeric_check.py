"""The numeric verifier on cached answers (ROADMAP 7.3).

    python -m evaluation.numeric_check                  (the 7.1 build's answers, atomic_claims)
    python -m evaluation.numeric_check --run split_route

Every claim's figures are checked by `backend.numeric_check` against the excerpts
the claim cites, with the stored tables (`db.tables`, 4.2) behind each cited
excerpt for scale, unit and column. No model is called and nothing is
regenerated. The tables are read from Neon.

There are no labels for "this figure is wrong" yet (7.5 makes some by hand), so
the verifier is measured as the 7.2 checker was:
- **Planted errors.** In every claim the verifier supports, one thing is changed
  and the claim is checked again: its figure (x1.15), its unit ($ to shares, % to
  $), its period (three months for nine, or the reverse), or its citation (to an
  excerpt that does not print the figure). The share caught is detection. The
  unit and period plants need the cited cell to carry a unit or a column the
  verifier can read, so they count only those claims; the rest are `unreadable`.
- **Agreement** with the 7.2 checker on the same claims, and by hand on every
  claim the verifier flags (`flagged`).
- **Known failures**: the critical cases of NEO's R4 and 5.5.

The Results row's `unsupported_claim_rate` is the share of an answer's claims
that have a figure the verifier cannot support, averaged over answered questions.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone

import psycopg

from backend import numeric_check as nc
from db import connection, tables
from evaluation import claim_check as checker
from evaluation import claims as claim_stats
from evaluation import golden
from evaluation import snapshot as snap
from evaluation.evaluate import RESULTS_DIR, commit, with_ci
from schemas import Answer
from utils import config, logs

NAME = "Numeric verifier (7.3)"
ORDER = 45
KNOWN = checker.KNOWN


# --- Reading an answer record ------------------------------------------------------------------

def excerpts_of(conn, record: dict, forms: dict[str, str], cited: set[int],
                tickers: dict[str, str] | None = None) -> list[nc.Excerpt]:
    """The answer's excerpts; the cited ones with their stored tables, the rest as text only."""
    out = []
    for n, c in enumerate(record["contexts"], start=1):
        start, end = int(c["start_char"]), int(c["end_char"])
        stored = tables.overlapping(conn, c["accession"], start, end) if n in cited else []
        out.append(nc.Excerpt(n, c["text"], forms.get(c["accession"], ""), start, end, stored,
                              (tickers or {}).get(c["accession"], "")))
    return out


def worked_lines(record: dict) -> list[str]:
    return checker.worked_lines(record)


# --- Planted errors ----------------------------------------------------------------------------------

def change_unit(text: str) -> str | None:
    """`text` with its one figure of another kind: dollars become shares, a percentage becomes dollars."""
    figures = nc.parse_figures(text)
    if len(figures) != 1 or figures[0].unit not in ("usd", "percent"):
        return None
    f = figures[0]
    start = f.at - 1 if f.unit == "usd" else f.at
    stop = f.at + len(f.written) - (1 if f.unit == "usd" else 0)
    if f.unit == "usd":
        return text[:start] + f.written[1:] + " shares" + text[stop:]
    return text[:start] + "$" + f.written.rstrip("%").strip() + text[stop:]


def change_duration(text: str) -> str | None:
    """`text` with three months for nine, or nine for three, or None if it names neither."""
    for old, new in (("three months", "nine months"), ("nine months", "three months")):
        if old in text:
            return text.replace(old, new, 1)
    return None


def with_claim(answer: Answer, n: int, **update) -> Answer:
    claims = list(answer.claims)
    claims[n - 1] = claims[n - 1].model_copy(update=update)
    return answer.model_copy(update={"claims": claims})


def plant_citation(answer: Answer, n: int, excerpts: list[nc.Excerpt], fig: nc.ClaimFigure) -> Answer | None:
    """The claim citing an excerpt that does not print its figure, if there is one among the 20."""
    for e in excerpts:
        if e.n not in answer.claims[n - 1].citations and not any(nc.agrees(fig, p) for p in e.places):
            return with_claim(answer, n, citations=[e.n])
    return None


def plants(answer: Answer, results: list[nc.ClaimNumbers], excerpts: list[nc.Excerpt], worked: list[str]) -> dict:
    """For every claim the verifier supports with exactly one figure: the claim changed four ways, and checked again."""
    out: dict[str, list[dict]] = {k: [] for k in ("figure", "unit", "duration", "citation")}
    for r in results:
        if r.verdict != "supported" or len(r.figures) != 1 or r.figures[0].status != nc.FOUND:
            continue
        fc = r.figures[0]
        text = answer.claims[r.claim - 1].text
        for kind, twin_text in (("figure", checker.change_figure(text)), ("unit", change_unit(text)),
                                ("duration", change_duration(text))):
            if not twin_text or twin_text == text:
                continue
            if kind == "unit" and fc.evidence.unit is None:
                out[kind].append({"claim": text, "readable": False})
                continue
            if kind == "duration" and fc.evidence.duration is None:
                out[kind].append({"claim": text, "readable": False})
                continue
            twin = nc.check_answer(with_claim(answer, r.claim, text=twin_text), excerpts, worked)[r.claim - 1]
            out[kind].append({"claim": text, "twin": twin_text, "readable": True, "caught": twin.verdict == "unsupported",
                              "statuses": [f.status for f in twin.figures]})
        moved = plant_citation(answer, r.claim, excerpts, fc.figure)
        if moved:
            twin = nc.check_answer(moved, excerpts, worked)[r.claim - 1]
            out["citation"].append({"claim": text, "readable": True, "caught": twin.verdict == "unsupported",
                                    "statuses": [f.status for f in twin.figures]})
    return out


# --- The run -----------------------------------------------------------------------------------------------

def connect_with_retry():
    for attempt in range(8):
        try:
            return connection.connect()
        except psycopg.OperationalError:
            time.sleep(5 * (attempt + 1))
    return connection.connect()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.numeric_check", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", default="atomic_claims", help="the results file whose cached answers are checked")
    parser.add_argument("--limit", type=int, help="check only the first N answers (a trial)")
    parser.add_argument("--out", default="numeric_check", help="results file name, without .json")
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--order", type=int, default=ORDER)
    args = parser.parse_args(argv)
    logs.setup()
    config.CHEAP_HOST = "bedrock"                 # the 7.2 checker's settings key names its host
    snapshot = snap.load()
    forms = {f["accession"]: f["form"] for f in snapshot["filings"]}
    tickers = {f["accession"]: f["ticker"] for f in snapshot["filings"]}
    run, records = claim_stats.load_records(args.run)
    records = {r["case_id"]: r for r in records}
    cases = [c for c in golden.load(golden.GOLDEN) if c.id in records]
    answered = []
    for c in cases:
        a = checker.answer_of(records[c.id])
        if a is not None and a.claims:
            answered.append((c, records[c.id], a))
    answered = answered[:args.limit]
    print(f"{len(answered)} answered questions of run {args.run} (answers {run['answers']})", flush=True)

    conn = connect_with_retry()
    done, started = [], time.monotonic()
    for i, (case, record, answer) in enumerate(answered, start=1):
        cited = {n for c in answer.claims for n in c.citations}
        for attempt in range(4):
            try:
                excerpts = excerpts_of(conn, record, forms, cited, tickers)
                break
            except psycopg.OperationalError:
                conn = connect_with_retry()
        else:
            raise RuntimeError(f"could not read the tables for {case.id}")
        worked = worked_lines(record)
        results = nc.check_answer(answer, excerpts, worked)
        done.append({"case": case, "record": record, "answer": answer, "results": results, "excerpts": excerpts,
                     "plants": plants(answer, results, excerpts, worked)})
        if i % 10 == 0:
            print(f"  {i} of {len(answered)} ({time.monotonic() - started:.0f}s)", flush=True)
    result = summarize(args, run, done, snapshot)
    path = RESULTS_DIR / f"{args.out}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    from tools import roadmap
    roadmap.main([])
    show(result, args.out)
    return 0


# --- The report -----------------------------------------------------------------------------------------------

def checker_verdicts(run: dict, case_id: str) -> list[str] | None:
    """The 7.2 checker's verdicts on a case, from its cache, or None if it was not checked."""
    path = checker.CHECK_DIR / f"{run['answers']}-{checker.settings_key()}" / f"{case_id}.original.json"
    if not path.exists():
        return None
    return checker.verdicts_of(json.loads(path.read_text(encoding="utf-8")))


def summarize(args, run: dict, done: list[dict], snapshot: dict) -> dict:
    statuses = Counter(f.status for d in done for r in d["results"] for f in r.figures)
    verdicts = Counter(r.verdict for d in done for r in d["results"])
    per_answer = []
    for d in done:
        with_figures = [r for r in d["results"] if r.verdict != "no_figures"]
        if with_figures:
            per_answer.append(sum(r.verdict == "unsupported" for r in with_figures) / len(with_figures))
    placed = Counter()
    for d in done:
        for r in d["results"]:
            for f in r.figures:
                if f.evidence is not None and f.status == nc.FOUND:
                    placed["table" if f.evidence.column or f.evidence.cell else "text"] += 1
                    placed["column known" if f.evidence.duration else "column unknown"] += 1
    flagged = []
    for d in done:
        for r in d["results"]:
            if r.verdict == "unsupported":
                flagged.append({"case_id": d["case"].id, "claim": r.claim, "text": r.text,
                                "cites": d["answer"].claims[r.claim - 1].citations,
                                "problems": [{"figure": f.figure.written, "status": f.status, "note": f.note,
                                              "where": (f.evidence.label[:80] + (" | " + f.evidence.column[:60] if f.evidence.column else ""))
                                              if f.evidence else None} for f in r.problems]})
    agree = Counter()
    for d in done:
        theirs = checker_verdicts(run, d["case"].id)
        if theirs is None:
            continue
        for r, v in zip(d["results"], theirs):
            if r.verdict != "no_figures":
                agree[(r.verdict, "supported" if v == "supported" else "flagged")] += 1
    detection = {}
    for kind in ("figure", "unit", "duration", "citation"):
        rows = [p for d in done for p in d["plants"][kind]]
        readable = [p for p in rows if p["readable"]]
        detection[kind] = {"planted": len(rows), "readable": len(readable), "caught": sum(p["caught"] for p in readable),
                           "detection": with_ci([float(p["caught"]) for p in readable]) if readable else None,
                           "missed": [{"claim": p["claim"], "twin": p.get("twin"), "statuses": p["statuses"]}
                                      for p in readable if not p["caught"]][:12]}
    claims_total = sum(len(d["results"]) for d in done)
    return {
        "configuration": args.name, "order": args.order, "date": datetime.now(timezone.utc).date().isoformat(),
        "timestamp": int(time.time()), "commit": commit()[0], "uncommitted_changes": commit()[1],
        "snapshot": f"v{snapshot['version']}", "answers": run["answers"], "answers_run": args.run,
        "answers_checked": len(done), "claims": claims_total, "claim_verdicts": dict(verdicts),
        "figure_statuses": dict(statuses), "where_found": dict(placed),
        "answers_with_a_flag": sum(any(r.verdict == "unsupported" for r in d["results"]) for d in done),
        "metrics": {"unsupported_claim_rate": with_ci(per_answer)},
        "agreement_with_checker": {f"{a}/{b}": n for (a, b), n in sorted(agree.items())},
        "planted": detection, "flagged": flagged,
        "known": {d["case"].id: [{"claim": r.text[:90], "verdict": r.verdict, "statuses": [f.status for f in r.figures]}
                                 for r in d["results"]] for d in done if d["case"].id in KNOWN},
    }


def show(r: dict, out: str) -> None:
    v, s = r["claim_verdicts"], r["figure_statuses"]
    print(f"\n{r['configuration']} -> {out}.json  (answers {r['answers']})")
    print(f"  {r['answers_checked']} answers, {r['claims']} claims: supported {v.get('supported', 0)}, "
          f"unsupported {v.get('unsupported', 0)}, no figure {v.get('no_figures', 0)}; "
          f"{r['answers_with_a_flag']} answers have a flag")
    print("  figures: " + ", ".join(f"{k} {n}" for k, n in sorted(s.items(), key=lambda kv: -kv[1])))
    m = r["metrics"]["unsupported_claim_rate"]
    print(f"  unsupported_claim_rate {m['value']:.1%} [{m['ci'][0]:.1%}-{m['ci'][1]:.1%}]")
    print(f"  found in: {r['where_found']}")
    print(f"  against the 7.2 checker (verifier/checker): {r['agreement_with_checker']}")
    for kind, p in r["planted"].items():
        d = p["detection"]
        print(f"  planted {kind}: {p['caught']} of {p['readable']} caught"
              + (f" ({d['value']:.0%} [{d['ci'][0]:.0%}-{d['ci'][1]:.0%}])" if d else "")
              + f"; {p['planted'] - p['readable']} unreadable")


if __name__ == "__main__":
    raise SystemExit(main())
