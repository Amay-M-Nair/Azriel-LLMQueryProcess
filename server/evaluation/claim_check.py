"""Claim checking on cached answers (ROADMAP 7.2).

    python -m evaluation.claim_check                  (the 7.1 build's answers, atomic_claims)
    python -m evaluation.claim_check --run split_route --no-nli

Every answered question's claims are checked against the excerpts they cite by
`backend.claim_check` (gpt-oss-20b, one call per answer; on Bedrock unless
`--host groq`). The fp32 NLI cross-encoder (`data/models/nli`) then reads each
claim against each excerpt it cites, as the offline second opinion 0.7 kept it
for. No answer is regenerated and no RAGAS call is made.

There are no labels for "this claim is wrong" yet (7.5 makes some by hand), so
the checker is measured three ways:
- **Planted errors.** From a claim the checker found supported, a twin with one
  figure changed (x1.15), and one with its fiscal year moved back a year, is
  put in its answer's place and the answer is checked again. The share of
  twins flagged is detection, and the share of original claims flagged is the
  false-alarm rate (original claims are mostly right, so a flag on one is
  usually a false alarm, and each is read by hand: `flagged` in the result).
- **Agreement.** The checker against NLI, as Cohen's kappa with an interval.
  They are different models reading the same text; where they disagree, the
  `flagged` list says which was right.
- **Known failures.** The critical cases of NEO's R4 and 5.5, if answered here.

The Results row's `unsupported_claim_rate` is the share of an answer's claims
the checker marks partly or unsupported, averaged over answered questions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend import claim_check, pricing
from backend.llm import get_provider
from evaluation import claims as claim_stats
from evaluation import figures, golden, metrics
from evaluation import snapshot as snap
from evaluation.evaluate import RESULTS_DIR, commit, with_ci
from schemas import SUPPORTS, Answer, ClaimChecks
from utils import config, logs, prompts

CHECK_DIR = config.DATA_DIR / "claim_checks"
MODELS_DIR = config.DATA_DIR / "models"
ORDER = 43
NAME = "Claim check (7.2)"
ENTAILED = 0.5                  # NLI: entailment probability at which a claim counts as supported
FIGURE_FACTOR = 1.15
THREADS = 4
#: Cases NEO's R4 and 5.5 call critical, each a wrong figure stated as the answer.
KNOWN = ("jpm-ceo-pay-fy2025", "jnj-darzalex-fy2025", "jnj-stelara-decline-fy2025", "jnj-employees-fy2025",
         "aapl-buybacks-followup-q3-2026", "msft-q4-revenue-fy2026", "cvx-q4-net-income-fy2025",
         "wmt-revenue-growth-fy2026")


# --- What is checked ------------------------------------------------------------------------

def excerpts_of(record: dict, labels: dict[str, str]) -> list[claim_check.Excerpt]:
    """The passages the answer was given, numbered from 1 as its citations are."""
    return [(labels.get(c["accession"], c["accession"]), c["text"]) for c in record["contexts"]]


def filing_labels(snapshot: dict) -> dict[str, str]:
    """accession -> "AAPL 10-K, fiscal 2026 full year": the answer record keeps no section."""
    return {f["accession"]: claim_check.label(f["ticker"], f["form"], f["fiscal_year"], f["fiscal_period"])
            for f in snapshot["filings"]}


def answer_of(record: dict) -> Answer | None:
    return None if record.get("declined") or not record.get("answer") else Answer.model_validate(record["answer"])


def settings_key() -> str:
    """What decides a check: the prompt, the reply's schema and the stage's model and effort."""
    model, effort = config.GROQ_STAGES["check"]
    blob = json.dumps([prompts.CLAIM_CHECK_SYSTEM, ClaimChecks.response_schema(), model, effort,
                       config.GROQ_STAGE_TEMPERATURES.get("check"), config.CHEAP_HOST], sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


# --- Planted errors ----------------------------------------------------------------------------

def figure_spans(text: str) -> list[tuple[float, int, str, int]]:
    """(value, decimal places, as written, position) for each figure in `text`, as `figures.figures_in` reads them."""
    out = []
    for value, places, written, at in golden._numbers(text):
        if not places and (golden._YEAR.fullmatch(written) or golden._DAY.search(text[:at])):
            continue
        if figures._FORM.match(text, at + len(written)):
            continue
        out.append((value, places, written, at))
    return out


def change_figure(text: str) -> str | None:
    """`text` with its one figure changed to a different one, or None if it does not have exactly one."""
    spans = figure_spans(text)
    if len({round(v, 6) for v, *_ in spans}) != 1:
        return None
    value, places, written, at = spans[0]
    new = value * FIGURE_FACTOR
    if round(new, places) == round(value, places):
        new = value + 3 * 10 ** -places
    shown = f"{new:,.{places}f}" if ("," in written or new >= 1000) else f"{new:.{places}f}"
    return text[:at] + shown + text[at + len(written):]


def move_year(text: str) -> str | None:
    """`text` with the first year in it moved back one year, or None if it names none."""
    found = re.search(r"\b(20\d\d)\b", text)
    if not found:
        return None
    return text[:found.start()] + str(int(found.group(1)) - 1) + text[found.end():]


PLANTS = {"figure": change_figure, "period": move_year}


def planted(answer: Answer, verdicts: list[str], kind: str) -> tuple[Answer, int] | None:
    """`answer` with the first claim the checker found supported (and that `kind` can change) replaced
    by its changed twin, and that claim's number (from 1); None when no claim qualifies."""
    for n, claim in enumerate(answer.claims, start=1):
        if verdicts[n - 1] != "supported":
            continue
        twin = PLANTS[kind](claim.text)
        if twin and twin != claim.text:
            claims = list(answer.claims)
            claims[n - 1] = claim.model_copy(update={"text": twin})
            return answer.model_copy(update={"claims": claims}), n
    return None


# --- Running the checker ---------------------------------------------------------------------------

def worked_lines(record: dict) -> list[str]:
    """What the calculator worked out for this answer (6.1), as the answer record kept it."""
    return [w["line"] for w in (record.get("split") or {}).get("worked", []) if w.get("line")]


def run_check(answer: Answer, excerpts: list[claim_check.Excerpt], provider, worked: list[str], path: Path) -> dict:
    """The check of `answer`, from `path` when it was made before. {"checks", "reason", "seconds"}."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    mine: list[dict] = []
    started = time.monotonic()
    checked = claim_check.check(answer, excerpts, provider.metered(mine.append), worked)
    entry = {"checks": None if checked.checks is None else [c.model_dump() for c in checked.checks],
             "reason": checked.reason, "seconds": round(time.monotonic() - started, 2), "usage": mine}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entry), encoding="utf-8")
    return entry


def verdicts_of(entry: dict) -> list[str] | None:
    return None if entry["checks"] is None else [c["verdict"] for c in entry["checks"]]


# --- NLI, the second opinion -------------------------------------------------------------------------

def nli_scores(model, pairs: list[tuple[str, str]]) -> np.ndarray:
    """P(contradiction), P(entailment), P(neutral) for each (premise, hypothesis)."""
    out = []
    for start in range(0, len(pairs), 8):
        batch = pairs[start:start + 8]
        logits = model.score([p for p, _ in batch], [h for _, h in batch])
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        out.append(e / e.sum(axis=1, keepdims=True))
    return np.concatenate(out) if out else np.zeros((0, 3))


def nli_entailment(model, answer: Answer, excerpts: list[claim_check.Excerpt]) -> list[float]:
    """For each claim, the best P(entailment) over the excerpts it cites."""
    pairs, owner = [], []
    for i, claim in enumerate(answer.claims):
        for n in claim.citations:
            if 1 <= n <= len(excerpts):
                pairs.append((excerpts[n - 1][1], claim.text))
                owner.append(i)
    probs = nli_scores(model, pairs)
    best = [0.0] * len(answer.claims)
    for i, p in zip(owner, probs):
        best[i] = max(best[i], float(p[1]))
    return best


# --- The run ------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.claim_check", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", default="atomic_claims", help="the results file whose cached answers are checked")
    parser.add_argument("--host", choices=("groq", "bedrock"), default="bedrock", help="where gpt-oss-20b runs")
    parser.add_argument("--effort", choices=("low", "medium", "high"), help="the check's reasoning effort (default: the stage's)")
    parser.add_argument("--name", default=NAME, help="the Results row's label")
    parser.add_argument("--order", type=int, default=ORDER, help="the row's position in the Results table")
    parser.add_argument("--no-nli", action="store_true", help="skip the NLI second opinion")
    parser.add_argument("--no-plants", action="store_true", help="skip the planted errors")
    parser.add_argument("--limit", type=int, help="check only the first N answers (a trial)")
    parser.add_argument("--out", default="claim_check", help="results file name, without .json")
    args = parser.parse_args(argv)
    logs.setup()
    if args.host == "bedrock":
        config.CHEAP_HOST = "bedrock"
    config.GROQ_FALLBACK_MODELS = []
    if args.effort:
        config.GROQ_STAGES = {**config.GROQ_STAGES, "check": (config.GROQ_STAGES["check"][0], args.effort)}
    snapshot = snap.load()
    labels = filing_labels(snapshot)
    run, records = claim_stats.load_records(args.run)
    records = {r["case_id"]: r for r in records}
    cases = [c for c in golden.load(golden.GOLDEN) if c.id in records]
    answered = [(c, records[c.id], answer_of(records[c.id])) for c in cases]
    answered = [(c, r, a) for c, r, a in answered if a is not None and a.claims][:args.limit]
    folder = CHECK_DIR / f"{run['answers']}-{settings_key()}"
    provider = get_provider("groq")
    print(f"{len(answered)} answered questions of run {args.run} (answers {run['answers']}); checks in {folder.name}",
          flush=True)

    def one(item):
        case, record, answer = item
        excerpts, worked = excerpts_of(record, labels), worked_lines(record)
        original = run_check(answer, excerpts, provider, worked, folder / f"{case.id}.original.json")
        out = {"case": case, "answer": answer, "excerpts": excerpts, "original": original, "plants": {}}
        verdicts = verdicts_of(original)
        if verdicts is not None and not args.no_plants:
            for kind in PLANTS:
                twin = planted(answer, verdicts, kind)
                if twin:
                    twin_answer, n = twin
                    entry = run_check(twin_answer, excerpts, provider, worked, folder / f"{case.id}.{kind}.json")
                    out["plants"][kind] = {"claim": n, "text": twin_answer.claims[n - 1].text, "answer": twin_answer,
                                           "entry": entry}
        return out

    started = time.monotonic()
    with ThreadPoolExecutor(THREADS) as pool:
        done = []
        for i, item in enumerate(pool.map(one, answered), start=1):
            done.append(item)
            if i % 10 == 0:
                print(f"  {i} of {len(answered)} ({time.monotonic() - started:.0f}s)", flush=True)
    print(f"checked in {time.monotonic() - started:.0f}s", flush=True)

    # --- The NLI second opinion
    nli = None
    if not args.no_nli:
        from tools.onnx_runtime import OnnxModel
        nli = OnnxModel(MODELS_DIR / "nli")
        started = time.monotonic()
        for item in done:
            item["nli"] = nli_entailment(nli, item["answer"], item["excerpts"])
            for plant in item["plants"].values():
                plant["nli"] = nli_entailment(nli, plant["answer"], item["excerpts"])
        print(f"NLI in {time.monotonic() - started:.0f}s", flush=True)

    result = summarize(args, run, done, snapshot)
    path = RESULTS_DIR / f"{args.out}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    from tools import roadmap
    roadmap.main([])
    show(result, args.out)
    return 0


# --- The report ---------------------------------------------------------------------------------------------

def summarize(args, run: dict, done: list[dict], snapshot: dict) -> dict:
    checked = [d for d in done if verdicts_of(d["original"]) is not None]
    unchecked = [d["case"].id for d in done if verdicts_of(d["original"]) is None]
    per_answer = {d["case"].id: [v for v in verdicts_of(d["original"])] for d in checked}
    claims_total = sum(len(v) for v in per_answer.values())
    counts = {v: sum(x.count(v) for x in per_answer.values()) for v in SUPPORTS}
    rates = [sum(v != "supported" for v in x) / len(x) for x in per_answer.values()]

    flagged = []
    for d in checked:
        for check, claim in zip(d["original"]["checks"], d["answer"].claims):
            if check["verdict"] != "supported":
                flagged.append({"case_id": d["case"].id, "claim": check["claim"], "text": claim.text,
                                "cites": claim.citations, "verdict": check["verdict"], "reason": check["reason"],
                                **({"nli": round(d["nli"][check["claim"] - 1], 3)} if "nli" in d else {})})

    out = {
        "configuration": args.name, "order": args.order, "date": datetime.now(timezone.utc).date().isoformat(),
        "timestamp": int(time.time()), "commit": commit()[0], "uncommitted_changes": commit()[1],
        "snapshot": f"v{snapshot['version']}", "answers": run["answers"], "answers_run": args.run,
        "checker": {"stage": "check", "model": config.GROQ_STAGES["check"][0], "effort": config.GROQ_STAGES["check"][1],
                    "host": config.CHEAP_HOST or "groq", "settings": settings_key(), "prompt": prompts.CLAIM_CHECK_SYSTEM},
        "answers_checked": len(checked), "unchecked": unchecked, "claims": claims_total, "verdicts": counts,
        "answers_with_a_flag": sum(any(v != "supported" for v in x) for x in per_answer.values()),
        "metrics": {"unsupported_claim_rate": with_ci(rates)},
        "cost": cost_of(done), "flagged": flagged,
        "known": {d["case"].id: list(zip(verdicts_of(d["original"]) or [], [c["reason"] for c in d["original"]["checks"]]
                                         if d["original"]["checks"] else []))
                  for d in done if d["case"].id in KNOWN},
    }
    out["planted"] = {kind: planted_report(checked, kind) for kind in PLANTS if any(kind in d["plants"] for d in checked)}
    if any("nli" in d for d in checked):
        out["nli"] = nli_report(checked)
    return out


def cost_of(done: list[dict]) -> dict:
    entries = [d["original"] for d in done] + [p["entry"] for d in done for p in d["plants"].values()]
    originals = [d["original"] for d in done]
    costs = [pricing.call_cost(u) for e in originals for u in e.get("usage", [])]
    known = [c for c in costs if c is not None]
    seconds = [e["seconds"] for e in originals]
    return {"per_answer": float(np.mean(known)) if known else None, "unpriced_calls": len(costs) - len(known),
            "p50_seconds": float(np.percentile(seconds, 50)) if seconds else None,
            "p95_seconds": float(np.percentile(seconds, 95)) if seconds else None,
            "calls_in_total": sum(len(e.get("usage", [])) for e in entries),
            "tokens_per_answer": float(np.mean([sum(u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)
                                                    for u in e.get("usage", [])) for e in originals])) if originals else None}


def planted_report(checked: list[dict], kind: str) -> dict:
    """How many planted twins were flagged, and what the checker made of the rest of their answers."""
    rows = [d for d in checked if kind in d["plants"] and verdicts_of(d["plants"][kind]["entry"]) is not None]
    hit = [verdicts_of(d["plants"][kind]["entry"])[d["plants"][kind]["claim"] - 1] != "supported" for d in rows]
    others = [(verdicts_of(d["plants"][kind]["entry"])[i], verdicts_of(d["original"])[i])
              for d in rows for i in range(len(d["answer"].claims)) if i != d["plants"][kind]["claim"] - 1]
    out = {"planted": len(rows), "flagged": int(sum(hit)), "detection": with_ci([float(h) for h in hit]),
           "unflagged": [{"case_id": d["case"].id, "claim": d["plants"][kind]["text"]}
                         for d, h in zip(rows, hit) if not h],
           "other_claims_changed_verdict": sum(a != b for a, b in others), "other_claims": len(others)}
    if all("nli" in d["plants"][kind] for d in rows) and rows:
        nli_hit = [d["plants"][kind]["nli"][d["plants"][kind]["claim"] - 1] < ENTAILED for d in rows]
        out["nli_detection"] = with_ci([float(h) for h in nli_hit])
    return out


def nli_report(checked: list[dict]) -> dict:
    """The checker against NLI on the original claims, as supported / not, and by how many excerpts a claim cites."""
    pairs = [(v == "supported", p >= ENTAILED, len(c.citations))
             for d in checked for v, p, c in zip(verdicts_of(d["original"]), d["nli"], d["answer"].claims)]
    a, b = [int(x) for x, _, _ in pairs], [int(y) for _, y, _ in pairs]
    table = {"both_supported": sum(x and y for x, y, _ in pairs), "only_checker_supported": sum(x and not y for x, y, _ in pairs),
             "only_nli_supported": sum(y and not x for x, y, _ in pairs), "neither": sum(not x and not y for x, y, _ in pairs)}
    out = {"threshold": ENTAILED, "claims": len(pairs), **table,
           "agreement": float(np.mean([x == y for x, y, _ in pairs])) if pairs else None}
    if len(set(a) | set(b)) > 1:
        kappa, low, high = metrics.kappa_ci(a, b)
        out["kappa"] = {"value": kappa, "ci": [low, high]}
    for label, keep in (("one_citation", lambda n: n == 1), ("two_or_more", lambda n: n >= 2)):
        sub = [(x, y) for x, y, n in pairs if keep(n)]
        out[label] = {"claims": len(sub), "agreement": float(np.mean([x == y for x, y in sub])) if sub else None,
                      "checker_supported": float(np.mean([x for x, _ in sub])) if sub else None,
                      "nli_supported": float(np.mean([y for _, y in sub])) if sub else None}
    return out


def show(r: dict, out: str = "claim_check") -> None:
    v = r["verdicts"]
    print(f"\n{r['configuration']} -> {out}.json  (answers {r['answers']}, {r['checker']['model']} "
          f"{r['checker']['effort']} on {r['checker']['host']})")
    print(f"  {r['answers_checked']} answers, {r['claims']} claims: supported {v['supported']}, "
          f"partly {v['partly']}, unsupported {v['unsupported']}; {r['answers_with_a_flag']} answers have a flag; "
          f"{len(r['unchecked'])} not checked")
    m = r["metrics"]["unsupported_claim_rate"]
    print(f"  unsupported_claim_rate {m['value']:.1%} [{m['ci'][0]:.1%}-{m['ci'][1]:.1%}]")
    c = r["cost"]
    print(f"  per answer: ${c['per_answer'] or 0:.5f}, p50 {c['p50_seconds']:.1f}s, p95 {c['p95_seconds']:.1f}s, "
          f"{c['tokens_per_answer']:.0f} tokens")
    for kind, p in r.get("planted", {}).items():
        d = p["detection"]
        print(f"  planted {kind}: {p['flagged']} of {p['planted']} flagged ({d['value']:.0%} "
              f"[{d['ci'][0]:.0%}-{d['ci'][1]:.0%}])" + (f"; NLI {p['nli_detection']['value']:.0%}" if "nli_detection" in p else "")
              + f"; other claims changed verdict {p['other_claims_changed_verdict']} of {p['other_claims']}")
    if "nli" in r:
        n = r["nli"]
        k = n.get("kappa")
        print(f"  NLI agreement {n['agreement']:.0%}" + (f", kappa {k['value']:.2f} [{k['ci'][0]:.2f}, {k['ci'][1]:.2f}]" if k else "")
              + f"; both supported {n['both_supported']}, only checker {n['only_checker_supported']}, "
              f"only NLI {n['only_nli_supported']}, neither {n['neither']}")


if __name__ == "__main__":
    raise SystemExit(main())
