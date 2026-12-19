"""The verdict on cached answers, before and after (ROADMAP 7.4).

    python -m evaluation.verdict                      (the current build's answers, xbrl_facts)
    python -m evaluation.verdict --run atomic_claims

Each answered question's cached answer goes through `backend.verdict.run`, the code the app runs after an
answer is sent: the 7.2 claim checker (gpt-oss-20b, Bedrock) and the 7.3 numeric verifier with the stored
tables, combined. No answer is regenerated and no RAGAS call is made, since the verdict changes no answer
(it marks claims, and never edits one).

**Before and after.** Before the verdict every claim reaches the reader unmarked, wrong or not. After it, a
claim the checks find unsupported is marked. There are no labels for which claims are wrong (7.5 makes
some by hand), so this is measured two ways:
- **Planted errors.** In the first claim the verdict calls supported, one thing is made wrong (a figure, a
  unit, a period, a citation, the company, the direction of a change) and the answer is checked again.
  Before: all of them reach the reader unmarked. After: the share the verdict misses. `caught` counts a claim
  marked unsupported; `marked` also counts one marked "check".
- **The claims it marks in the answers as written**, each read by hand against its passages (`flagged`).

The Results row's `unsupported_claim_rate` is the share of an answer's claims marked unsupported, averaged
over answered questions.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone

import numpy as np

from backend import numeric_check as nc
from backend import verdict
from backend.llm import get_provider
from evaluation import claim_check as checker
from evaluation import claims as claim_stats
from evaluation import golden
from evaluation import numeric_check as numeric
from evaluation import snapshot as snap
from evaluation.evaluate import RESULTS_DIR, commit, with_ci
from ingestion.chunker import Chunk
from schemas import Answer
from utils import config, logs

NAME = "Verdict (7.4)"
ORDER = 48
THREADS = 4
KINDS = ("figure", "unit", "duration", "citation", "company", "direction")
#: One company's name for another's, for a claim that names one.
COMPANIES = {"Apple": "Microsoft", "Microsoft": "Apple", "JPMorgan": "Walmart", "Johnson & Johnson": "Chevron",
             "Walmart": "JPMorgan", "Chevron": "Johnson & Johnson"}
DIRECTIONS = {"increased": "decreased", "decreased": "increased", "grew": "fell", "rose": "fell", "fell": "grew",
              "declined": "grew", "higher": "lower", "lower": "higher"}


def retrieved_of(record: dict, forms: dict[str, str], tickers: dict[str, str]) -> list[tuple[Chunk, float]]:
    """The answer's passages (and facts) as the pipeline held them."""
    out = []
    for n, c in enumerate(record["contexts"], start=1):
        out.append((Chunk(text=c["text"], source="", page=1, chunk_id=c["chunk_id"], start_char=int(c["start_char"]),
                          end_char=int(c["end_char"]), accession=c["accession"], form=forms.get(c["accession"], ""), ticker=tickers.get(c["accession"], ""),
                          kind=c.get("kind", "text")), c["score"]))
    return out


# --- Planted errors -----------------------------------------------------------------------------------

def change_company(text: str) -> str | None:
    for name, other in COMPANIES.items():
        if name in text:
            return text.replace(name, other, 1)
    return None


def change_direction(text: str) -> str | None:
    for word, other in DIRECTIONS.items():
        if re.search(rf"\b{word}\b", text):
            return re.sub(rf"\b{word}\b", other, text, count=1)
    return None


TWINS = {"figure": checker.change_figure, "unit": numeric.change_unit, "duration": numeric.change_duration,
         "company": change_company, "direction": change_direction}


def twin_of(kind: str, answer: Answer, n: int, retrieved: list, excerpts: list[nc.Excerpt]) -> Answer | None:
    """`answer` with claim `n` made wrong in the way `kind` says, or None if that does not apply to it."""
    claim = answer.claims[n - 1]
    if kind == "citation":
        figures = nc.parse_figures(claim.text)
        return numeric.plant_citation(answer, n, excerpts, figures[0]) if len(figures) == 1 else None
    twin = TWINS[kind](claim.text)
    return numeric.with_claim(answer, n, text=twin) if twin and twin != claim.text else None


# --- The run ------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.verdict", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", default="xbrl_facts", help="the results file whose cached answers are checked")
    parser.add_argument("--limit", type=int, help="the first N answers only (a trial)")
    parser.add_argument("--no-plants", action="store_true")
    parser.add_argument("--time", type=int, default=12, help="answers to time one after the other, as the app runs them")
    parser.add_argument("--out", default="verdict")
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--order", type=int, default=ORDER)
    args = parser.parse_args(argv)
    logs.setup()
    config.CHEAP_HOST = "bedrock"
    config.GROQ_FALLBACK_MODELS = []
    snapshot = snap.load()
    forms = {f["accession"]: f["form"] for f in snapshot["filings"]}
    tickers = {f["accession"]: f["ticker"] for f in snapshot["filings"]}
    run, records = claim_stats.load_records(args.run)
    records = {r["case_id"]: r for r in records}
    answered = []
    for c in golden.load(golden.GOLDEN):
        a = checker.answer_of(records[c.id]) if c.id in records else None
        if a is not None and a.claims:
            answered.append((c, records[c.id], a))
    answered = answered[:args.limit]
    provider = get_provider("groq")
    conn = numeric.connect_with_retry()
    connect = lambda: nullcontext(conn)  # noqa: E731
    print(f"{len(answered)} answered questions of run {args.run} (answers {run['answers']})", flush=True)

    def one(item):
        case, record, answer = item
        retrieved, worked = retrieved_of(record, forms, tickers), checker.worked_lines(record)
        excerpts = verdict.excerpts_for(connect, answer, retrieved)
        original, checks = verdict.run(answer, retrieved, worked, provider, connect)
        out = {"case": case, "answer": answer, "verdict": original, "checked": checks, "plants": {}}
        if args.no_plants:
            return out
        first = next((i for i, c in enumerate(original.claims, start=1) if c.status == verdict.SUPPORTED), None)
        for kind in KINDS:
            for n in range(first or 1, len(original.claims) + 1):
                if original.claims[n - 1].status != verdict.SUPPORTED:
                    continue
                twin = twin_of(kind, answer, n, retrieved, excerpts)
                if twin is None:
                    continue
                again, _ = verdict.run(twin, retrieved, worked, provider, connect)
                out["plants"][kind] = {"claim": answer.claims[n - 1].text, "twin": twin.claims[n - 1].text,
                                       "status": again.claims[n - 1].status, "by": again.claims[n - 1].by}
                break
        return out

    started, done = time.monotonic(), []
    with ThreadPoolExecutor(THREADS) as pool:
        for i, item in enumerate(pool.map(one, answered), start=1):
            done.append(item)
            if i % 10 == 0:
                print(f"  {i} of {len(answered)} ({time.monotonic() - started:.0f}s)", flush=True)
    print(f"checked in {time.monotonic() - started:.0f}s", flush=True)

    timing = []
    for case, record, answer in answered[:args.time]:           # one at a time, as the app runs them
        retrieved, worked = retrieved_of(record, forms, tickers), checker.worked_lines(record)
        began = time.monotonic()
        verdict.run(answer, retrieved, worked, provider, connect)
        timing.append(time.monotonic() - began)

    result = summarize(args, run, done, snapshot, timing)
    path = RESULTS_DIR / f"{args.out}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    from tools import roadmap
    roadmap.main([])
    show(result, args.out)
    return 0


# --- The report ---------------------------------------------------------------------------------------------

def summarize(args, run: dict, done: list[dict], snapshot: dict, timing: list[float]) -> dict:
    verdicts = {v: sum(d["verdict"].verdict == v for d in done) for v in
                (verdict.ANSWER_SUPPORTED, verdict.ANSWER_PARTLY, verdict.ANSWER_UNCHECKED, verdict.ANSWER_DECLINED)}
    statuses = {s: sum(c.status == s for d in done for c in d["verdict"].claims)
                for s in (verdict.SUPPORTED, verdict.CHECK, verdict.UNSUPPORTED, verdict.UNCHECKED)}
    claims = sum(statuses.values())
    rates = [sum(c.status == verdict.UNSUPPORTED for c in d["verdict"].claims) / len(d["verdict"].claims) for d in done]
    by = {b: sum(c.status == verdict.UNSUPPORTED and c.by == b for d in done for c in d["verdict"].claims)
          for b in ("verifier", "both", "checker")}
    flagged = []
    for d in done:
        for c in d["verdict"].claims:
            if c.status in (verdict.UNSUPPORTED, verdict.CHECK):
                flagged.append({"case_id": d["case"].id, "claim": c.claim, "status": c.status, "by": c.by,
                                "text": d["answer"].claims[c.claim - 1].text, "cites": d["answer"].claims[c.claim - 1].citations,
                                "reasons": c.reasons, "checker_said": c.detail})
    planted = {}
    for kind in KINDS:
        rows = [d["plants"][kind] for d in done if kind in d["plants"]]
        if not rows:
            continue
        caught = [r["status"] == verdict.UNSUPPORTED for r in rows]
        marked = [r["status"] in (verdict.UNSUPPORTED, verdict.CHECK) for r in rows]
        planted[kind] = {"planted": len(rows), "caught": int(sum(caught)), "marked": int(sum(marked)),
                         "caught_by": {b: sum(r["status"] == verdict.UNSUPPORTED and r["by"] == b for r in rows)
                                       for b in ("verifier", "checker", "both")},
                         "detection": with_ci([float(x) for x in caught]),
                         "unmarked_before": len(rows), "unmarked_after": len(rows) - int(sum(caught)),
                         "missed": [{"claim": r["claim"], "twin": r["twin"], "status": r["status"]}
                                    for r in rows if r["status"] != verdict.UNSUPPORTED][:10]}
    totals = [sum(p[k] for p in planted.values()) for k in ("planted", "caught", "marked")]
    return {
        "configuration": args.name, "order": args.order, "date": datetime.now(timezone.utc).date().isoformat(),
        "timestamp": int(time.time()), "commit": commit()[0], "uncommitted_changes": commit()[1],
        "snapshot": f"v{snapshot['version']}", "answers": run["answers"], "answers_run": args.run,
        "answers_checked": len(done), "claims": claims, "answer_verdicts": verdicts, "claim_statuses": statuses,
        "unsupported_by": by, "answers_with_an_unsupported_claim": sum(any(c.status == verdict.UNSUPPORTED
                                                                          for c in d["verdict"].claims) for d in done),
        "metrics": {"unsupported_claim_rate": with_ci(rates)},
        "planted": planted,
        "planted_total": {"planted": totals[0], "unmarked_before": totals[0], "caught": totals[1], "marked": totals[2],
                          "unmarked_after": totals[0] - totals[1]},
        "stage_seconds": {"p50": float(np.percentile(timing, 50)) if timing else None,
                          "p95": float(np.percentile(timing, 95)) if timing else None, "n": len(timing)},
        "flagged": flagged,
    }


def show(r: dict, out: str) -> None:
    v, s = r["answer_verdicts"], r["claim_statuses"]
    print(f"\n{r['configuration']} -> {out}.json  (answers {r['answers']})")
    print(f"  {r['answers_checked']} answers: " + ", ".join(f"{k} {n}" for k, n in v.items()) + f"; {r['claims']} claims: "
          + ", ".join(f"{k} {n}" for k, n in s.items()))
    m = r["metrics"]["unsupported_claim_rate"]
    print(f"  unsupported_claim_rate {m['value']:.1%} [{m['ci'][0]:.1%}-{m['ci'][1]:.1%}]; marked unsupported by "
          f"{r['unsupported_by']}")
    for kind, p in r["planted"].items():
        d = p["detection"]
        print(f"  planted {kind:9} {p['caught']:3} of {p['planted']:3} marked unsupported ({d['value']:.0%} "
              f"[{d['ci'][0]:.0%}-{d['ci'][1]:.0%}]), {p['marked']} marked at all; by {p['caught_by']}")
    t = r["planted_total"]
    print(f"  reaching the reader unmarked, of {t['planted']} planted: before {t['unmarked_before']}, after {t['unmarked_after']}")
    st = r["stage_seconds"]
    if st["p50"] is not None:
        print(f"  the verdict stage, one at a time: p50 {st['p50']:.1f}s, p95 {st['p95']:.1f}s (n={st['n']})")


if __name__ == "__main__":
    raise SystemExit(main())

