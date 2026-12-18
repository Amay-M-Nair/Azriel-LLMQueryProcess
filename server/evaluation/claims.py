"""Are an answer's claims atomic? (ROADMAP 7.1)

    python -m evaluation.claims                   (the 6.1 build's answers, split_route)
    python -m evaluation.claims --run atomic_claims

An answer is a list of claims (3.1), each with its own citations. 7.2 and 7.3
check one claim against the excerpts it cites, so a claim must hold one fact:
a claim that states two figures can be half right, and a checker cannot say
which half. The answer prompt asks for atomic claims; this measures whether it
got them. It reads cached answers and calls no model.

A claim is **compound** when it
- states two or more different figures (years, days of the month and form
  names are not figures; the matcher is `evaluation.figures.figures_in`), or
- runs to more than one sentence.

This is a rule on the text, not a reading of its meaning: "Revenue rose and
margins fell" is one figure-free sentence and passes. The figure rule is the
one 7.3 needs, since a figure is what it matches. The reported numbers are the
share of answered questions' claims that are compound, and claims per answer.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

import numpy as np

from evaluation import figures
from utils import config

#: Words whose full stop does not end a sentence ("U.S. revenue", "Chevron Corp. reported").
ABBREVIATIONS = ("U.S", "Inc", "Corp", "Co", "Ltd", "No", "vs", "approx", "St", "Mr", "Mrs", "Dr")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
RESULTS_DIR = config.PROJECT_ROOT / "evaluation" / "results"


def sentences(text: str) -> list[str]:
    """`text` cut into sentences, not at an abbreviation's full stop."""
    out: list[str] = []
    for piece in _SENTENCE_END.split(text.strip()):
        if out and out[-1].rstrip(".").split(" ")[-1].rstrip(".") in ABBREVIATIONS:
            out[-1] += " " + piece
        else:
            out.append(piece)
    return [s for s in out if s]


def distinct_figures(text: str) -> list[figures.Figure]:
    """The different figures `text` states: "$5 million ... 5.0 million" is one."""
    found: list[figures.Figure] = []
    for figure in figures.figures_in(text):
        if not any(figures._same(figure, seen) for seen in found):
            found.append(figure)
    return found


def compound(text: str) -> list[str]:
    """Why `text` is more than one claim; empty when it is atomic."""
    why = []
    if len(distinct_figures(text)) > 1:
        why.append("figures")
    if len(sentences(text)) > 1:
        why.append("sentences")
    return why


def scores(record: dict) -> dict[str, float | None]:
    """`claims` and `compound_claim_rate` for one answer; both None for a declined one."""
    answer = record.get("answer")
    if record.get("declined") or not answer or not answer.get("claims"):
        return {"claims": None, "compound_claim_rate": None}
    texts = [c["text"] for c in answer["claims"]]
    return {"claims": float(len(texts)), "compound_claim_rate": sum(bool(compound(t)) for t in texts) / len(texts)}


def report(records: list[dict]) -> dict:
    """The run's claims: how many, how many compound and why, and the worst answers."""
    per = [scores(r) for r in records]
    answered = [(r, s) for r, s in zip(records, per) if s["claims"] is not None]
    texts = [c["text"] for r, _ in answered for c in r["answer"]["claims"]]
    reasons = [compound(t) for t in texts]
    rates = [s["compound_claim_rate"] for _, s in answered]
    return {
        "answers": len(records),
        "answered": len(answered),
        "claims": len(texts),
        "claims_per_answer": float(np.mean([s["claims"] for _, s in answered])) if answered else None,
        "compound_claims": sum(bool(w) for w in reasons),
        "compound_by_figures": sum("figures" in w for w in reasons),
        "compound_by_sentences": sum("sentences" in w for w in reasons),
        "compound_claim_rate": sum(bool(w) for w in reasons) / len(texts) if texts else None,
        "answers_with_a_compound_claim": sum(bool(rate) for rate in rates),
        "worst": [{"case_id": r["case_id"], "claims": int(s["claims"]), "rate": round(s["compound_claim_rate"], 2)}
                  for r, s in sorted(answered, key=lambda p: -p[1]["compound_claim_rate"])[:5]],
    }


def load_records(run: str) -> tuple[dict, list[dict]]:
    """A run's results file, and its cached answer records."""
    result = json.loads((RESULTS_DIR / f"{run}.json").read_text(encoding="utf-8"))
    folder = config.ANSWER_CACHE_DIR / result["answers"]
    return result, [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Atomicity of a run's claims (ROADMAP 7.1)")
    parser.add_argument("--run", default="split_route", help="a results file, without .json")
    parser.add_argument("--save", action="store_true", help="write results/claim_atomicity.json")
    args = parser.parse_args()
    result, records = load_records(args.run)
    out = {"run": args.run, "configuration": result["configuration"], "answers_set": result["answers"],
           **report(records)}
    print(f"{out['configuration']} ({out['answers_set']}): {out['claims']} claims in {out['answered']} answers, "
          f"{out['claims_per_answer']:.2f} per answer")
    print(f"  compound: {out['compound_claims']} ({out['compound_claim_rate']:.1%}): "
          f"{out['compound_by_figures']} by figures, {out['compound_by_sentences']} by sentences; "
          f"{out['answers_with_a_compound_claim']} answers have one")
    if args.save:
        path = RESULTS_DIR / "claim_atomicity.json"
        history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        history[args.run] = {**out, "date": datetime.now(timezone.utc).date().isoformat()}
        path.write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
