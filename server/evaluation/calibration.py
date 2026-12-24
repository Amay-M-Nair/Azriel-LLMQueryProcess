"""Judge calibration (ROADMAP 7.5): the owner's hand labels against the judge's faithfulness grades.

    python -m evaluation.calibration       # kappa with its interval -> results/judge_calibration.json

The 50 answers in `faithfulness_sample.json` were labelled blind: every answer the judge or the verdict doubted, and
a seeded draw of the rest, since the judge doubts too few for a uniform sample to say anything. A label is about the
whole answer, as RAGAS's grade is: faithful only when no statement is unsupported.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from evaluation import metrics
from evaluation.evaluate import RESULTS_DIR
from utils import config

FAITHFUL, NOT_FAITHFUL = "faithful", "not faithful"      # or "unsure", which is left out

SAMPLE = config.PROJECT_ROOT / "evaluation" / "faithfulness_sample.json"
LABELLED = config.PROJECT_ROOT / "evaluation" / "faithfulness_labels.jsonl"
REPORT = RESULTS_DIR / "judge_calibration.json"


def judge_label(score: float | None) -> str | None:
    """The judge's grade as a label: faithful only when no statement was found unsupported."""
    if score is None:
        return None
    return FAITHFUL if score >= 1.0 - 1e-9 else NOT_FAITHFUL


def labels() -> dict[str, dict]:
    rows = [json.loads(line) for line in LABELLED.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["case_id"]: r for r in rows}


def report(result: dict, sample: dict, labelled: dict[str, dict], partly: set[str]) -> dict:
    """Kappa of the owner's labels against the judge, and against the verdict (`partly`: the answers it calls partly
    unsupported)."""
    rows = []
    for i in sample["cases"]:
        mine, score = labelled.get(i, {}).get("label"), result["per_case"][i]["faithfulness"]
        if mine in (FAITHFUL, NOT_FAITHFUL):
            rows.append({"case_id": i, "owner": mine, "judge": judge_label(score), "judge_score": score,
                         "verdict": NOT_FAITHFUL if i in partly else FAITHFUL})
    owner = [r["owner"] for r in rows]

    def against(key: str) -> dict:
        other = [r[key] for r in rows]
        kappa, low, high = metrics.kappa_ci(owner, other)
        both = Counter(f"owner {a} / {key} {b}" for a, b in zip(owner, other))
        return {"n": len(rows), "kappa": {"value": kappa, "ci": [low, high]},
                "agreement": sum(a == b for a, b in zip(owner, other)) / len(rows),
                "table": dict(sorted(both.items())), "disagree": [r["case_id"] for r in rows if r["owner"] != r[key]]}

    return {"run": sample["run"], "answers": sample["answers"], "sample": sample["how"], "seed": sample["seed"],
            "labelled": len(rows),
            "labels": dict(Counter(labelled.get(i, {}).get("label", "unlabelled") for i in sample["cases"])),
            "by": sorted({r.get("by", "") for r in labelled.values()}),
            "judge": against("judge"), "verdict": against("verdict"), "rows": rows}


def main() -> int:
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    result = json.loads((RESULTS_DIR / f"{sample['run']}.json").read_text(encoding="utf-8"))
    checked = json.loads((RESULTS_DIR / "verdict_check.json").read_text(encoding="utf-8"))
    partly = {f["case_id"] for f in checked["flagged"] if f["status"] == "unsupported"}
    out = report(result, sample, labels(), partly)
    REPORT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{out['labelled']} labelled ({out['labels']}); {out['sample']}")
    for key in ("judge", "verdict"):
        r, k = out[key], out[key]["kappa"]
        print(f"  owner vs {key:8} kappa {k['value']:.2f} [{k['ci'][0]:.2f}, {k['ci'][1]:.2f}], "
              f"agreement {r['agreement']:.0%}; {r['table']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
