"""Judge calibration (ROADMAP 7.5): the owner's hand labels against the judge's faithfulness grades.

  python -m evaluation.calibration sample      draw the answers to label (once, before any label is written)
  streamlit run evaluation/label_app.py        label them (blind: the page shows no grade and no verdict)
  python -m evaluation.calibration report      kappa with its interval -> results/judge_calibration.json

The answers are the Phase 7 rewrite's full run (row 49), the build that stays. A label says whether the whole
answer is faithful: every statement in it is supported by the passages the answer was given, or by what the
calculator worked out from them. That is what RAGAS faithfulness measures, with the same passages, so the judge's
grade is read the same way: faithful when it is 1.0 (no statement unsupported), not faithful below.

RAGAS calls 83 of these 89 answers faithful. A uniform sample of 50 would hold about 3 the judge doubts, and
kappa would rest on them. So the sample takes every answer the judge or the verdict (7.4) doubts, and fills
the rest with a seeded draw from the others. The report gives kappa on that sample, which is what 7.5 asks for,
and says how it was drawn.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import date

from evaluation import metrics
from evaluation.evaluate import RESULTS_DIR
from evaluation.verification import load_run, worked_of
from utils import config

RUN = "phase7_rewrite"
SIZE = 50
SEED = 7
FAITHFUL, NOT_FAITHFUL, UNSURE = "faithful", "not faithful", "unsure"
LABELS = (FAITHFUL, NOT_FAITHFUL, UNSURE)

SAMPLE = config.PROJECT_ROOT / "evaluation" / "faithfulness_sample.json"
LABELLED = config.PROJECT_ROOT / "evaluation" / "faithfulness_labels.jsonl"
REPORT = RESULTS_DIR / "judge_calibration.json"


def judge_label(score: float | None) -> str | None:
    """The judge's grade as a label: faithful only when no statement was found unsupported."""
    if score is None:
        return None
    return FAITHFUL if score >= 1.0 - 1e-9 else NOT_FAITHFUL


def candidates(result: dict, records: dict[str, dict]) -> list[str]:
    """Answered cases the judge graded, in the golden set's order."""
    return [i for i, c in result["per_case"].items()
            if c.get("faithfulness") is not None and i in records and not records[i].get("declined")]


def doubted(result: dict, records: dict[str, dict], ids: list[str]) -> list[str]:
    """The answers the judge grades below 1.0, or the verdict calls partly unsupported."""
    out = []
    for i in ids:
        judge_doubts = judge_label(result["per_case"][i]["faithfulness"]) == NOT_FAITHFUL
        verdict_doubts = (records[i].get("verdict") or {}).get("verdict") == "partly unsupported"
        if judge_doubts or verdict_doubts:
            out.append(i)
    return out


def draw(result: dict, records: dict[str, dict], size: int = SIZE, seed: int = SEED) -> dict:
    ids = candidates(result, records)
    kept = doubted(result, records, ids)
    rest = [i for i in ids if i not in kept]
    picked = kept + random.Random(seed).sample(rest, max(0, min(size - len(kept), len(rest))))
    random.Random(seed + 1).shuffle(picked)               # the doubted ones are not all at the front
    return {"run": RUN, "answers": result["answers"], "drawn": date.today().isoformat(), "seed": seed,
            "how": f"all {len(kept)} answers the judge or the verdict doubts, then a seeded draw of "
                   f"{len(picked) - len(kept)} of the other {len(rest)}",
            "doubted": sorted(kept), "cases": picked}


def load_sample() -> dict:
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


def labels() -> dict[str, dict]:
    if not LABELLED.exists():
        return {}
    rows = [json.loads(line) for line in LABELLED.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["case_id"]: r for r in rows}


def save_label(case_id: str, label: str, by: str, note: str = "") -> None:
    if label not in LABELS:
        raise ValueError(f"a label is one of {LABELS}")
    rows = labels()
    rows[case_id] = {"case_id": case_id, "label": label, "by": by, "on": date.today().isoformat(),
                     **({"note": note} if note.strip() else {})}
    order = {i: n for n, i in enumerate(load_sample()["cases"])}
    ordered = sorted(rows.values(), key=lambda r: order.get(r["case_id"], len(order)))
    LABELLED.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered),
                        encoding="utf-8", newline="\n")


def view(record: dict) -> dict:
    """What the labeller reads: the question, the claims with what they cite, every passage, the calculator."""
    answer = record["answer"] or {}
    return {"question": record["question"], "claims": answer.get("claims", []),
            "contexts": [c["text"] for c in record["contexts"]], "worked": worked_of(record)}


def current_verdicts() -> set[str] | None:
    """The answers today's verdict calls partly unsupported (`verification verdict`, results/verdict_check.json),
    which can differ from the run's: the verdict was fixed after the run without answering again (NEO)."""
    path = RESULTS_DIR / "verdict_check.json"
    if not path.exists():
        return None
    return {f["case_id"] for f in json.loads(path.read_text(encoding="utf-8"))["flagged"] if f["status"] == "unsupported"}


def report(result: dict, records: dict[str, dict], sample: dict, labelled: dict[str, dict],
           partly: set[str] | None = None) -> dict:
    """Kappa between the owner and the judge on the labelled answers, and the verdict's agreement as well."""
    if partly is None:
        partly = {i for i, r in records.items() if (r.get("verdict") or {}).get("verdict") == "partly unsupported"}
    rows = []
    for i in sample["cases"]:
        mine = labelled.get(i, {}).get("label")
        if mine not in (FAITHFUL, NOT_FAITHFUL):
            continue
        rows.append({"case_id": i, "owner": mine, "judge": judge_label(result["per_case"][i]["faithfulness"]),
                     "judge_score": result["per_case"][i]["faithfulness"],
                     "verdict": NOT_FAITHFUL if i in partly else FAITHFUL})
    owner = [r["owner"] for r in rows]

    def against(key: str) -> dict:
        other = [r[key] for r in rows]
        if len(rows) < 2:
            return {"n": len(rows)}
        kappa, low, high = metrics.kappa_ci(owner, other)
        agree = sum(a == b for a, b in zip(owner, other)) / len(rows)
        both = Counter(f"owner {a} / {key} {b}" for a, b in zip(owner, other))
        return {"n": len(rows), "kappa": {"value": kappa, "ci": [low, high]}, "agreement": agree,
                "table": dict(sorted(both.items())),
                "disagree": [r["case_id"] for r in rows if r["owner"] != r[key]]}

    counts = Counter(labelled.get(i, {}).get("label", "unlabelled") for i in sample["cases"])
    return {"run": sample["run"], "answers": sample["answers"], "sample": sample["how"], "seed": sample["seed"],
            "labelled": len(rows), "labels": dict(counts), "by": sorted({r.get("by", "") for r in labelled.values()}),
            "judge": against("judge"), "verdict": against("verdict"), "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["sample", "report"])
    parser.add_argument("--force", action="store_true", help="draw again even though a sample exists")
    args = parser.parse_args(argv)
    result, records = load_run(RUN)
    if args.step == "sample":
        if SAMPLE.exists() and not args.force:
            print(f"{SAMPLE.name} exists; labels are tied to it (--force to draw again)", file=sys.stderr)
            return 1
        sample = draw(result, records)
        SAMPLE.write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"{len(sample['cases'])} answers to label: {sample['how']}")
        return 0
    sample = load_sample()
    if sample["answers"] != result["answers"]:
        print("the sample was drawn from other answers than the run's", file=sys.stderr)
        return 1
    out = report(result, records, sample, labels(), current_verdicts())
    REPORT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{out['labelled']} labelled ({out['labels']}); {out['sample']}")
    for key in ("judge", "verdict"):
        r = out[key]
        if "kappa" in r:
            k = r["kappa"]
            print(f"  owner vs {key:8} kappa {k['value']:.2f} [{k['ci'][0]:.2f}, {k['ci'][1]:.2f}], "
                  f"agreement {r['agreement']:.0%}; {r['table']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
