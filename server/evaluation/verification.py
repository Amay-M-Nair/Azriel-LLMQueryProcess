"""Phase 7 measured on cached answers: atomic claims, fact search, the checker, the verifier, the verdict.

    python -m evaluation.verification atomicity --run NAME [--save]     7.1: are claims one fact each?
    python -m evaluation.verification facts --run NAME [--k 6 12 24]    P6: does fact search find the figures?
    python -m evaluation.verification checker --run NAME                7.2: the claim checker alone
    python -m evaluation.verification numbers --run NAME                7.3: the numeric verifier alone
    python -m evaluation.verification verdict --run NAME                7.4: the two together, as the app runs them

`--run` names a results file (`evaluation/results/NAME.json`) whose cached answers are read. No answer is
regenerated and no RAGAS call is made: the checks mark claims and change no answer. The checker's replies
are cached (`data/claim_checks/`), so the checker and verdict subcommands share them.

**There are no labels for which claims are wrong yet** (7.5 makes some by hand), so each check is measured
two ways:
- **Planted errors.** In claims a check passes, one thing is made wrong, and the answer is checked again:
  a figure (x1.15), a unit ($ for shares, % for $), a period (three months for nine), a direction (rose for
  fell), a citation (to an excerpt that does not print the figure), the company. Before a check every one
  reaches the reader unmarked; after it, the share it misses.
- **What it marks in the answers as written**, listed in the result (`flagged`) to be read by hand.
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
import psycopg

from backend import claim_check, facts as facts_, numeric_check as nc, verdict
from backend.llm import get_provider
from db import connection
from evaluation import claims, figures, golden
from evaluation import snapshot as snap
from evaluation.evaluate import RESULTS_DIR, commit, with_ci
from ingestion.chunker import Chunk
from schemas import Answer, ClaimCheck
from utils import config, logs, numbers

CHECK_CACHE = config.DATA_DIR / "claim_checks"
THREADS = 4
ROWS = {"checker": ("Claim checker (7.2, rewritten)", 50, "checker"),
        "numbers": ("Numeric verifier (7.3, rewritten)", 51, "verifier"),
        "verdict": ("Verdict (7.4, rewritten)", 52, "verdict_check")}


# --- Reading a run's answers -------------------------------------------------------------------------

def load_run(name: str) -> tuple[dict, dict[str, dict]]:
    """A results file and its cached answer records, by case id."""
    result = json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    folder = config.ANSWER_CACHE_DIR / result["answers"]
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    return result, {r["case_id"]: r for r in records}


answer_of = claims.answer_of


def answered(records: dict[str, dict]) -> list[tuple[golden.GoldenCase, dict, Answer]]:
    out = []
    for case in golden.load(golden.GOLDEN):
        answer = answer_of(records[case.id]) if case.id in records else None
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


def connect_with_retry() -> psycopg.Connection:
    for attempt in range(8):
        try:
            return connection.connect()
        except psycopg.OperationalError:
            time.sleep(5 * (attempt + 1))
    return connection.connect()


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
    caught = [r["caught"] for r in rows]
    marked = [r.get("marked", r["caught"]) for r in rows]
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


# --- 7.1: atomic claims -----------------------------------------------------------------------------------------

compound, claim_scores = claims.compound, claims.scores


def atomicity(args) -> dict:
    result, records = load_run(args.run)
    texts = [c.text for _, _, a in answered(records) for c in a.claims]
    reasons = [compound(t) for t in texts]
    scored = [claim_scores(r) for r in records.values()]
    scored = [s for s in scored if s["claims"] is not None]
    out = {"run": args.run, "configuration": result["configuration"], "answers": result["answers"],
           "answered": len(scored), "claims": len(texts),
           "claims_per_answer": float(np.mean([s["claims"] for s in scored])) if scored else None,
           "compound_claims": sum(bool(w) for w in reasons),
           "compound_by_figures": sum("figures" in w for w in reasons),
           "compound_by_sentences": sum("sentences" in w for w in reasons),
           "compound_claim_rate": sum(bool(w) for w in reasons) / len(texts) if texts else None,
           "date": datetime.now(timezone.utc).date().isoformat()}
    print(f"{out['configuration']} ({out['answers']}): {out['claims']} claims in {out['answered']} answers, "
          f"{out['claims_per_answer']:.2f} each; compound {out['compound_claims']} ({out['compound_claim_rate']:.1%})")
    if args.save:
        path = RESULTS_DIR / "claim_atomicity.json"
        history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        history[args.run] = out
        path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return out


# --- P6: does fact search find the figures the answers need? -----------------------------------------------------

def printed_reference(case: golden.GoldenCase) -> list[numbers.Figure]:
    """The reference answer's figures that the case's own evidence quotes print (not those worked out from them)."""
    quoted = numbers.figures_in(" ".join(s.quote for s in case.spans))
    return [f for f in figures.figures_in(case.answer) if any(numbers.same(f, q) for q in quoted)]


def in_facts(figure: numbers.Figure, hits: list[facts_.FactHit]) -> bool:
    value, places = abs(figure[0]), figure[1]
    return any(abs(value * s - abs(h.value)) <= 0.5 * 10 ** -places * s + 1e-9 for h in hits for s in (1, 1e3, 1e6, 1e9))


def facts_for(conn, record: dict, k: int, step_k: int) -> list[facts_.FactHit]:
    """The facts the pipeline would add for this answer's question: its own search, or each split step's."""
    if record["route"] == "decompose" and record.get("split"):
        out, seen = [], set()
        for step in record["split"]["steps"]:
            if step.get("filter"):
                period = [step.get("fiscal_period")] if step.get("fiscal_period") else []
                for h in facts_.search(conn, step["filter"], step["question"],
                                       facts_.wants_durations(step["question"], period), step_k):
                    if h.id not in seen:
                        seen.add(h.id)
                        out.append(h)
        return out
    if record["route"] != "retrieval" or not record.get("filter"):
        return []
    periods = [p["fiscal_period"] for p in (record.get("facets") or {}).get("periods", [])]
    return facts_.search(conn, record["filter"], record["search_query"],
                         facts_.wants_durations(record["search_query"], periods), k)


def fact_search(args) -> dict:
    result, records = load_run(args.run)
    cases = [c for c in golden.load(golden.GOLDEN) if c.spans and c.id in records and printed_reference(c)]
    conn = connect_with_retry()
    out = {}
    for k in args.k:
        rows = []
        for case in cases:
            record = records[case.id]
            passages = [c["text"] for c in record["contexts"] if not c["chunk_id"].startswith("fact:")]
            hits = facts_for(conn, record, k, max(1, k // 2))
            need = printed_reference(case)
            p = [any(numbers.same(f, g) for t in passages for g in numbers.figures_in(t)) for f in need]
            q = [in_facts(f, hits) for f in need]
            rows.append({"id": case.id, "type": case.type.value, "passages": float(np.mean(p)),
                         "facts": float(np.mean(q)), "either": float(np.mean([a or b for a, b in zip(p, q)]))})
        out[str(k)] = {"cases": len(rows), **{m: with_ci([r[m] for r in rows]) for m in ("passages", "facts", "either")},
                       "gain": with_ci([r["either"] - r["passages"] for r in rows]),
                       "by_type": {t: {m: float(np.mean([r[m] for r in rows if r["type"] == t]))
                                       for m in ("passages", "facts", "either")}
                                   for t in sorted({r["type"] for r in rows})}}
        o = out[str(k)]
        print(f"k={k}: {o['cases']} cases; passages {o['passages']['value']:.3f}, facts {o['facts']['value']:.3f}, "
              f"either {o['either']['value']:.3f} (gain {o['gain']['value']:+.3f} [{o['gain']['ci'][0]:+.3f}, "
              f"{o['gain']['ci'][1]:+.3f}])")
    (RESULTS_DIR / "facts_search.json").write_text(json.dumps({"run": args.run, "answers": result["answers"],
                                                                "commit": commit()[0], "results": out}, indent=2),
                                                    encoding="utf-8")
    return out


# --- 7.2, 7.3, 7.4: the checks --------------------------------------------------------------------------------

class Answers:
    """One run's answered questions, with what the checks need: passages, stored tables, the calculator's lines."""

    def __init__(self, run: str, limit: int | None):
        self.result, records = load_run(run)
        self.items = answered(records)[:limit]
        self.conn = connect_with_retry()
        self.connect = lambda: nullcontext(self.conn)
        self.filings = filings_of(snap.load(), self.conn)

    def prepared(self, item) -> tuple[golden.GoldenCase, Answer, list, list[str], list[nc.Excerpt]]:
        case, record, answer = item
        retrieved = retrieved_of(record, self.filings)
        return case, answer, retrieved, worked_of(record), verdict.excerpts_for(self.connect, answer, retrieved)


def checker_run(args) -> dict:
    """7.2 alone: the model's reading of each claim, and of planted errors in claims it passed."""
    data, provider = Answers(args.run, args.limit), get_provider("groq")
    check = cached_checks()

    def one(item):
        case, answer, retrieved, worked, excerpts = data.prepared(item)
        texts = [claim_check.excerpt_of(c) for c, _ in retrieved]
        got = check(answer, texts, provider, worked)
        plants = []
        if got.checks is not None and not args.no_plants:
            for kind in ("figure", "period", "direction", "company", "unit"):
                for n, v in enumerate(got.verdicts, start=1):
                    twin = planted(kind, answer, n, excerpts) if v == "supported" else None
                    if twin is None:
                        continue
                    again = check(twin, texts, provider, worked)
                    seen = again.verdicts[n - 1] if again.checks else "unchecked"
                    plants.append({"case_id": case.id, "kind": kind, "twin": twin.claims[n - 1].text, "got": seen,
                                   "caught": seen in ("unsupported", "partly")})
                    break
        return case, answer, got, plants

    done = parallel(one, data.items)
    checked = [(c, a, g) for c, a, g, _ in done if g.checks is not None]
    rates = [len(g.flagged) / len(a.claims) for _, a, g in checked]
    flagged = [{"case_id": c.id, "claim": k.claim, "text": a.claims[k.claim - 1].text, "verdict": k.verdict,
                "reason": k.reason} for c, a, g in checked for k in g.checks if k.verdict != "supported"]
    counts = {v: sum(g.counts[v] for _, _, g in checked) for v in ("supported", "partly", "unsupported")}
    return {"answers_checked": len(checked), "unchecked": [c.id for c, _, g, _ in done if g.checks is None],
            "claims": sum(counts.values()), "verdicts": counts, "metrics": {"unsupported_claim_rate": with_ci(rates)},
            "planted": planted_summary([p for *_, ps in done for p in ps]), "flagged": flagged}


def numbers_run(args) -> dict:
    """7.3 alone: every figure of every claim, and planted errors in every claim it finds fully supported."""
    data = Answers(args.run, args.limit)

    def one(item):
        case, answer, retrieved, worked, excerpts = data.prepared(item)
        results = nc.check_answer(answer, excerpts, worked)
        plants = []
        for r in results:
            if args.no_plants or r.verdict != "supported" or len(r.figures) != 1 or r.figures[0].status != nc.FOUND:
                continue
            evidence = r.figures[0].evidence
            for kind in KINDS:
                twin = planted(kind, answer, r.claim, excerpts)
                if twin is None:
                    continue
                readable = {"unit": evidence.unit is not None, "period": evidence.period is not None,
                            "direction": evidence.direction is not None}.get(kind, True)
                again = nc.check_answer(twin, excerpts, worked)[r.claim - 1]
                plants.append({"case_id": case.id, "kind": kind, "twin": twin.claims[r.claim - 1].text,
                               "readable": readable, "got": [f.status for f in again.figures],
                               "caught": again.verdict == "unsupported"})
        return case, answer, results, plants

    done = parallel(one, data.items)
    statuses: dict[str, int] = {}
    for _, _, results, _ in done:
        for r in results:
            for f in r.figures:
                statuses[f.status] = statuses.get(f.status, 0) + 1
    with_figures = [[r for r in results if r.verdict != "no_figures"] for _, _, results, _ in done]
    rates = [sum(r.verdict == "unsupported" for r in rs) / len(rs) for rs in with_figures if rs]
    found = [f for _, _, results, _ in done for r in results for f in r.figures if f.status == nc.FOUND]
    flagged = [{"case_id": c.id, "claim": r.claim, "text": r.text, "cites": a.claims[r.claim - 1].citations,
                "problems": [{"figure": f.figure.written, "status": f.status, "note": f.note} for f in r.problems]}
               for c, a, results, _ in done for r in results if r.verdict == "unsupported"]
    plants = [p for *_, ps in done for p in ps]
    return {"answers_checked": len(done), "claims": sum(len(rs) for _, _, rs, _ in done),
            "claims_with_figures": sum(len(rs) for rs in with_figures),
            "claims_flagged": len(flagged), "figure_statuses": statuses,
            "found_with_period_known": sum(f.evidence.period is not None for f in found), "found": len(found),
            "metrics": {"unsupported_claim_rate": with_ci(rates)},
            "planted": planted_summary([p for p in plants if p["readable"]]),
            "planted_unreadable": {k: sum(1 for p in plants if p["kind"] == k and not p["readable"]) for k in KINDS},
            "flagged": flagged}


def verdict_run(args) -> dict:
    """7.4: the verdict exactly as the app reaches it (`backend.verdict.run`), and planted errors in claims it
    calls supported; plus the stage's time, one answer at a time, as the app runs it."""
    data, provider = Answers(args.run, args.limit), get_provider("groq")
    claim_check.check = cached_checks(claim_check.check)

    def one(item):
        case, answer, retrieved, worked, excerpts = data.prepared(item)
        got, _ = verdict.run(answer, retrieved, worked, provider, data.connect)
        plants = []
        if not args.no_plants:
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
    for item in data.items[:args.time]:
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

def show(kind: str, r: dict) -> None:
    m = r["metrics"]["unsupported_claim_rate"]
    print(f"\n{r['configuration']} -> {ROWS[kind][2]}.json (answers {r['answers']}): {r['answers_checked']} answers, "
          f"{r['claims']} claims; unsupported_claim_rate {m['value']:.1%} [{m['ci'][0]:.1%}-{m['ci'][1]:.1%}]")
    for key in ("verdicts", "figure_statuses", "answer_verdicts", "claim_marks", "unsupported_by"):
        if key in r:
            print(f"  {key}: {r[key]}")
    for name, p in r["planted"]["by_kind"].items():
        d = p["detection"]
        print(f"  planted {name:9} {p['caught']:3} of {p['planted']:3} caught ({d['value']:.0%} "
              f"[{d['ci'][0]:.0%}-{d['ci'][1]:.0%}]), {p['marked']} marked at all")
    t = r["planted"]["total"]
    print(f"  planted errors reaching the reader unmarked: before {t['unmarked_before']}, after {t['unmarked_after']}"
          f" ({t['not_marked_unsupported_after']} not marked unsupported)")
    if r.get("stage_seconds", {}).get("p50") is not None:
        s = r["stage_seconds"]
        print(f"  the verdict stage, one answer at a time: p50 {s['p50']:.1f}s, p95 {s['p95']:.1f}s (n={s['n']})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.verification", description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("atomicity", "facts", "checker", "numbers", "verdict"))
    parser.add_argument("--run", required=True, help="a results file, without .json, whose cached answers are read")
    parser.add_argument("--limit", type=int, help="the first N answered questions only (a trial)")
    parser.add_argument("--no-plants", action="store_true")
    parser.add_argument("--save", action="store_true", help="atomicity: add the run to results/claim_atomicity.json")
    parser.add_argument("--k", type=int, nargs="+", default=[config.FACT_K], help="facts: how many facts to keep")
    parser.add_argument("--time", type=int, default=12, help="verdict: answers to time one after the other")
    parser.add_argument("--out", help="the results file to write (default: by subcommand)")
    args = parser.parse_args(argv)
    logs.setup()
    config.CHEAP_HOST = "bedrock"              # the checker on gpt-oss-20b's Bedrock twin, as the evaluation runs it
    config.GROQ_FALLBACK_MODELS = []
    if args.what == "atomicity":
        atomicity(args)
        return 0
    if args.what == "facts":
        fact_search(args)
        return 0
    name, order, out = ROWS[args.what]
    body = {"checker": checker_run, "numbers": numbers_run, "verdict": verdict_run}[args.what](args)
    result = {"configuration": name, "order": order, "date": datetime.now(timezone.utc).date().isoformat(),
              "timestamp": int(time.time()), "commit": commit()[0], "uncommitted_changes": commit()[1],
              "snapshot": f"v{snap.load()['version']}", "answers_run": args.run, **body}
    result["answers"] = json.loads((RESULTS_DIR / f"{args.run}.json").read_text(encoding="utf-8"))["answers"]
    path = RESULTS_DIR / f"{args.out or out}.json"
    path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    from evaluation import tracking

    tracking.publish()
    show(args.what, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

