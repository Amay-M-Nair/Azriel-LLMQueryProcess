"""How many errors does the verdict (ROADMAP 7.4) catch? Measured on a run's saved answers.

    python -m evaluation.verification --run wide_pool_sorter

No answer is written again and no judge is called. In a claim the verdict calls supported, one thing is made wrong (a
figure, unit, period, direction, citation or company) and the answer is checked again. What the verdict marks in the
answers as written is listed in the result (`flagged`), to read by hand. The checker's replies are cached.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone

import numpy as np

from backend import claim_check, numeric_check as nc, verdict
from backend.llm import get_provider
from db import connection
from evaluation import claims, golden
from evaluation import snapshot as snap
from evaluation.evaluate import RESULTS_DIR, commit, with_ci
from ingestion.chunker import Chunk
from schemas import Answer, ClaimCheck
from utils import config, logs, numbers

CHECK_CACHE = config.DATA_DIR / "claim_checks"
THREADS = 4
TIMED = 12         # answers timed one after the other


# --- Reading a run's answers -------------------------------------------------------------------------

def load_run(name: str) -> tuple[dict, dict[str, dict]]:
    """A results file and its cached answer records, by case id."""
    result = json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    folder = config.ANSWER_CACHE_DIR / result["answers"]
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    return result, {r["case_id"]: r for r in records}


def answered(records: dict[str, dict]) -> list[tuple[golden.GoldenCase, dict, Answer]]:
    out = []
    for case in golden.load(golden.GOLDEN):
        answer = claims.answer_of(records[case.id]) if case.id in records else None
        if answer is not None:
            out.append((case, records[case.id], answer))
    return out


def filings_of(snapshot: dict, conn) -> dict[str, dict]:
    """Every stored filing's ticker, form and fiscal period, by accession (the snapshot's and the live ones)."""
    out = {f["accession"]: f for f in snapshot["filings"]}
    for accession, ticker, form, year, period in conn.execute(
            "SELECT accession, ticker, form, fiscal_year, fiscal_period FROM filings").fetchall():
        out.setdefault(accession, {"accession": accession, "ticker": ticker, "form": form, "fiscal_year": year,
                                   "fiscal_period": period})
    return out


def retrieved_of(record: dict, filings: dict[str, dict]) -> list[tuple[Chunk, float]]:
    """The passages (and facts) the answer was given, as the pipeline held them."""
    out = []
    for c in record["contexts"]:
        f = filings.get(c["accession"], {})
        out.append((Chunk(text=c["text"], source="", page=1, chunk_id=c["chunk_id"], start_char=int(c["start_char"]),
                          end_char=int(c["end_char"]), ticker=f.get("ticker", ""), accession=c["accession"],
                          form=f.get("form", ""), fiscal_year=f.get("fiscal_year") or 0,
                          fiscal_period=f.get("fiscal_period") or "",
                          kind=c.get("kind") or ("fact" if c["chunk_id"].startswith("fact:") else "text")),
                    float(c.get("score") or 0)))
    return out


def worked_of(record: dict) -> list[str]:
    """The calculator's lines (6.1) the answer was given, if it took the split route."""
    return [w["line"] for w in (record.get("split") or {}).get("worked", []) if w.get("line")]


# --- The checker's replies, cached ---------------------------------------------------------------------

def cached_checks(original=claim_check.check):
    """`claim_check.check`, reading and writing a cache keyed by the exact request and the stage's settings."""
    def check(answer, excerpts, provider, worked=()):
        if answer.declined or not answer.claims:
            return original(answer, excerpts, provider, worked)
        system, user = claim_check.request(answer, excerpts, worked)
        blob = json.dumps([system, user, config.GROQ_STAGES["check"], config.GROQ_STAGE_TEMPERATURES.get("check"),
                           config.CHEAP_HOST])
        path = CHECK_CACHE / f"{hashlib.sha256(blob.encode('utf-8')).hexdigest()[:24]}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            return claim_check.Checked([ClaimCheck.model_validate(c) for c in saved], "checked by the model (cached)")
        done = original(answer, excerpts, provider, worked)
        if done.checks is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps([c.model_dump() for c in done.checks]), encoding="utf-8")
        return done
    return check


# --- Planted errors ----------------------------------------------------------------------------------------

COMPANIES = {"Apple": "Microsoft", "Microsoft": "Apple", "JPMorgan": "Walmart", "Johnson & Johnson": "Chevron",
             "J&J": "Chevron", "Walmart": "JPMorgan", "Chevron": "Johnson & Johnson"}
DIRECTIONS = {"increased": "decreased", "decreased": "increased", "grew": "fell", "rose": "fell", "fell": "rose",
              "declined": "grew", "higher": "lower", "lower": "higher", "up": "down", "down": "up"}
KINDS = ("figure", "unit", "period", "direction", "citation", "company")


def one_figure(text: str) -> nc.ClaimFigure | None:
    found = [f for f in nc.read_figures(text) if nc.checkable(f)]
    return found[0] if len(found) == 1 else None


def change_figure(text: str) -> str | None:
    """The claim with its one figure 15% larger, written the same way ("$478,834" to "$550,659")."""
    fig = one_figure(text)
    if fig is None:
        return None
    number = next(w for v, p, w, at in numbers.numbers_in(text) if at == fig.at)
    new = round(fig.value * 1.15, fig.places)
    if new == fig.value:
        new = fig.value + 3 * 10 ** -fig.places
    shown = f"{new:,.{fig.places}f}" if ("," in number or new >= 10_000) else f"{new:.{fig.places}f}"
    return text[:fig.at] + shown + text[fig.at + len(number):]


def change_unit(text: str) -> str | None:
    """Dollars as shares ("$478,834 million" to "478,834 million shares"), or a percentage as dollars."""
    fig = one_figure(text)
    if fig is None or fig.unit not in ("usd", "percent"):
        return None
    start = fig.at - 1 if fig.unit == "usd" else fig.at
    end = start + len(fig.written)
    if fig.unit == "usd":
        return text[:start] + fig.written.lstrip("$") + " shares" + text[end:]
    return text[:start] + "$" + re.sub(r"\s*(%|percent)$", "", fig.written) + text[end:]


def change_period(text: str) -> str | None:
    for old, new in (("three months", "nine months"), ("nine months", "three months")):
        if old in text:
            return text.replace(old, new, 1)
    return None


def change_direction(text: str) -> str | None:
    for word, other in DIRECTIONS.items():
        if re.search(rf"\b{word}\b", text):
            return re.sub(rf"\b{word}\b", other, text, count=1)
    return None


def change_company(text: str) -> str | None:
    for name, other in COMPANIES.items():
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text):
            return re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", other, text, count=1)
    return None


TEXT_PLANTS = {"figure": change_figure, "unit": change_unit, "period": change_period,
               "direction": change_direction, "company": change_company}


def with_claim(answer: Answer, n: int, **update) -> Answer:
    claims = list(answer.claims)
    claims[n - 1] = claims[n - 1].model_copy(update=update)
    return answer.model_copy(update={"claims": claims})


def planted(kind: str, answer: Answer, n: int, excerpts: list[nc.Excerpt]) -> Answer | None:
    """`answer` with claim `n` made wrong in the way `kind` names, or None when that cannot be done to it."""
    claim = answer.claims[n - 1]
    if kind == "citation":
        fig = one_figure(claim.text)
        if fig is None:
            return None
        for e in excerpts:
            if e.n not in claim.citations and not any(nc.agrees(fig, p) for p in e.printed):
                return with_claim(answer, n, citations=[e.n])
        return None
    twin = TEXT_PLANTS[kind](claim.text)
    return with_claim(answer, n, text=twin) if twin and twin != claim.text else None


def detection(rows: list[dict]) -> dict:
    """How many planted errors were caught (marked unsupported) and marked at all, and which were missed."""
    caught, marked = [r["caught"] for r in rows], [r["marked"] for r in rows]
    return {"planted": len(rows), "caught": int(sum(caught)), "marked": int(sum(marked)),
            "detection": with_ci([float(x) for x in caught]) if rows else None,
            "missed": [{"case_id": r["case_id"], "twin": r["twin"], "got": r["got"]} for r in rows if not r["caught"]][:12]}


def planted_summary(rows: list[dict]) -> dict:
    by_kind = {kind: detection([r for r in rows if r["kind"] == kind]) for kind in KINDS
               if any(r["kind"] == kind for r in rows)}
    total = detection(rows)
    return {"by_kind": by_kind, "total": {"planted": total["planted"], "unmarked_before": total["planted"],
                                          "not_marked_unsupported_after": total["planted"] - total["caught"],
                                          "unmarked_after": total["planted"] - total["marked"]}}


# --- The check ----------------------------------------------------------------------------------------------

class Answers:
    """One run's answered questions, with what the checks need: passages, stored tables, the calculator's lines."""

    def __init__(self, run: str, limit: int | None):
        self.result, records = load_run(run)
        self.items = answered(records)[:limit]
        self.conn = connection.connect()
        self.connect = lambda: nullcontext(self.conn)
        self.filings = filings_of(snap.load(), self.conn)

    def prepared(self, item) -> tuple[golden.GoldenCase, Answer, list, list[str], list[nc.Excerpt]]:
        case, record, answer = item
        retrieved = retrieved_of(record, self.filings)
        return case, answer, retrieved, worked_of(record), verdict.excerpts_for(self.connect, answer, retrieved)


def verdict_run(args) -> dict:
    """The verdict exactly as the app reaches it, planted errors in claims it calls supported, and the stage's time,
    one answer at a time."""
    data, provider = Answers(args.run, args.limit), get_provider()
    claim_check.check = cached_checks(claim_check.check)

    def one(item):
        case, answer, retrieved, worked, excerpts = data.prepared(item)
        got, _ = verdict.run(answer, retrieved, worked, provider, data.connect)
        plants = []
        for kind in KINDS:
            for c in got.claims:
                twin = planted(kind, answer, c.claim, excerpts) if c.status == verdict.SUPPORTED else None
                if twin is None:
                    continue
                again, _ = verdict.run(twin, retrieved, worked, provider, data.connect)
                mark = again.claims[c.claim - 1]
                plants.append({"case_id": case.id, "kind": kind, "twin": twin.claims[c.claim - 1].text,
                               "got": f"{mark.status} ({mark.by})", "caught": mark.status == verdict.UNSUPPORTED,
                               "marked": mark.status in (verdict.UNSUPPORTED, verdict.CHECK)})
                break
        return case, answer, got, plants

    done = parallel(one, data.items)
    timing = []
    for item in data.items[:TIMED]:
        _, answer, retrieved, worked, _ = data.prepared(item)
        began = time.monotonic()
        verdict.run(answer, retrieved, worked, provider, data.connect)
        timing.append(time.monotonic() - began)
    verdicts = {v: sum(g.verdict == v for _, _, g, _ in done) for v in
                (verdict.ANSWER_SUPPORTED, verdict.ANSWER_PARTLY, verdict.ANSWER_UNCHECKED, verdict.ANSWER_DECLINED)}
    marks = {m: sum(c.status == m for _, _, g, _ in done for c in g.claims) for m in verdict.MARKS}
    rates = [g.counts[verdict.UNSUPPORTED] / len(g.claims) for _, _, g, _ in done if g.claims]
    flagged = [{"case_id": case.id, "claim": c.claim, "status": c.status, "by": c.by,
                "text": a.claims[c.claim - 1].text, "cites": a.claims[c.claim - 1].citations, "reasons": c.reasons,
                "checker_said": c.detail}
               for case, a, g, _ in done for c in g.claims if c.status in (verdict.UNSUPPORTED, verdict.CHECK)]
    return {"answers_checked": len(done), "claims": sum(marks.values()), "answer_verdicts": verdicts,
            "claim_marks": marks,
            "unsupported_by": {b: sum(c.status == verdict.UNSUPPORTED and c.by == b for _, _, g, _ in done
                                      for c in g.claims) for b in ("verifier", "both", "checker")},
            "metrics": {"unsupported_claim_rate": with_ci(rates)},
            "planted": planted_summary([p for *_, ps in done for p in ps]),
            "stage_seconds": {"p50": float(np.percentile(timing, 50)) if timing else None,
                              "p95": float(np.percentile(timing, 95)) if timing else None, "n": len(timing)},
            "flagged": flagged}


def parallel(work, items: list) -> list:
    started, out = time.monotonic(), []
    with ThreadPoolExecutor(THREADS) as pool:
        for i, item in enumerate(pool.map(work, items), start=1):
            out.append(item)
            if i % 20 == 0:
                print(f"  {i} of {len(items)} ({time.monotonic() - started:.0f}s)", flush=True)
    return out


# --- The command ---------------------------------------------------------------------------------------------

def show(r: dict) -> None:
    m = r["metrics"]["unsupported_claim_rate"]
    print(f"\n{r['answers_checked']} answers, {r['claims']} claims; "
          f"unsupported {m['value']:.1%} [{m['ci'][0]:.1%}-{m['ci'][1]:.1%}]")
    for key in ("answer_verdicts", "claim_marks", "unsupported_by"):
        print(f"  {key}: {r[key]}")
    for name, p in r["planted"]["by_kind"].items():
        d = p["detection"]
        print(f"  planted {name:9} {p['caught']:3} of {p['planted']:3} caught ({d['value']:.0%} "
              f"[{d['ci'][0]:.0%}-{d['ci'][1]:.0%}]), {p['marked']} marked at all")
    t, s = r["planted"]["total"], r["stage_seconds"]
    print(f"  planted errors reaching the reader unmarked: {t['unmarked_after']} of {t['planted']}")
    print(f"  the verdict stage, one answer at a time: p50 {s['p50']:.1f}s, p95 {s['p95']:.1f}s (n={s['n']})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.verification", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="a results file, without .json, whose saved answers are read")
    parser.add_argument("--limit", type=int, help="the first N answered questions only (a trial)")
    parser.add_argument("--out", default="verdict_check", help="the results file to write, without .json")
    parser.add_argument("--name", default="Verdict (7.4)", help="the run's name")
    parser.add_argument("--order", type=int, default=52, help="its position in the Results table")
    args = parser.parse_args(argv)
    logs.setup()
    config.CHEAP_HOST = "bedrock"              # the checker's model, on the host the evaluation asks
    config.GROQ_FALLBACK_MODELS = []
    head, dirty = commit()
    result = {"configuration": args.name, "order": args.order,
              "date": datetime.now(timezone.utc).date().isoformat(), "timestamp": int(time.time()), "commit": head,
              "uncommitted_changes": dirty, "snapshot": f"v{snap.load()['version']}", "answers_run": args.run,
              "answers": load_run(args.run)[0]["answers"], **verdict_run(args)}
    path = RESULTS_DIR / f"{args.out}.json"
    path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    from evaluation import tracking

    tracking.publish()
    show(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
