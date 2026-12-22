"""The ablation runs in MLflow, and each answer's trace with the stage that failed it (ROADMAP 8.3).

    python -m evaluation.tracking log                                  # every results file not logged yet
    python -m evaluation.tracking log --run phase7_rewrite --traces    # one run, with a trace per answer
    python -m evaluation.tracking explain --run phase7_rewrite         # its bad answers and their stages
    python -m evaluation.tracking explain --run phase7_rewrite --case jnj-stelara-decline-fy2025
    mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db      # the same in a browser, from the repo root

- A **run** is one Results row: its settings as parameters, its metrics (each with its interval as `x.low` and
  `x.high`), and the results file itself as an artifact. `evaluation.evaluate` and the retrieval-only scripts log
  theirs when they finish (`publish`). A results file is logged once; a changed one becomes a new run beside the old.
- An **attack run** (8.1, 8.2) is a run too, in an experiment of its own (`tracing.ATTACKS`): how many attacks
  succeeded, by kind, and how many right answers were still given.
- A **trace** is one answer of a run (`backend.tracing`), built from the cached answer, so logging costs no model
  call. The golden set says which answers are bad, and the failure taxonomy (5.5) says why; `STAGE_OF` turns that
  cause into the stage it belongs to.
- **`explain` reads MLflow, not the cache**: what it prints is what the trace holds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone

from backend import tracing
from evaluation import failures, golden, metrics
from evaluation.evaluate import RESULTS_DIR, _located, chunk_ranges, span_ranges
from utils import config, logs

log = logs.get(__name__)

#: The stage each cause of the taxonomy (5.5) belongs to. `parsing` is the index's fault, not a question's
#: stage; the search is where it shows.
STAGE_OF = {"parsing": "retrieve", "retrieval:filter": "facets", "retrieval:rewrite": "rewrite",
            "retrieval:ranking": "retrieve", "wrong_refusal": "answer", "generation": "answer"}
PARAMS = ("order", "trials_per_case", "snapshot", "answers", "judge", "commit", "uncommitted_changes", "expansion", "reranker", "model")
TRACED_SCORES = ("answer_correctness", "faithfulness", "figure_recall", "recall_at_5", "recall_at_20")
LINK_AT_ONCE = 100       # MLflow's limit on one call


# --- Which stage failed an answer --------------------------------------------------------

def missing_evidence(case: golden.GoldenCase, record: dict) -> list[str]:
    """The golden passages (their quotes) that nothing the answer model was given covers."""
    given = _located(chunk_ranges(record.get("contexts") or []))
    return [span.quote for span, wanted in zip(case.spans, span_ranges(case))
            if not any(metrics.covers(chunk, wanted) for chunk in given)]


def failing_stage(case: golden.GoldenCase, record: dict, scores: dict,
                  indexed: dict[str, list[metrics.Range]]) -> dict | None:
    """The stage a bad answer comes from, or None for an answer that is not bad.

    {"stage", "cause", "why", "missing_evidence"}. A question declined before the answer was written failed in
    the last stage that ran, whatever the cause would say of the answer.
    """
    rows = failures.taxonomy([case], {case.id: record}, {case.id: scores}, indexed)
    if not rows:
        return None
    cause, stage = rows[0]["cause"], STAGE_OF[rows[0]["cause"]]
    ran = list(record.get("timings") or {})
    if stage == "answer" and "answer" not in ran and ran:
        stage = ran[-1]
    missing = missing_evidence(case, record)
    why = f"{cause}: {'; '.join(rows[0]['why'])}"
    if blocked := tracing.refused_by_guard(record):      # whatever the cause, a guard is where to look (8.2)
        stage, why = blocked[0], f"{why}; {blocked[1]}"
    if missing:
        why += f"; {len(missing)} of {len(case.spans)} golden passages not among the {len(record['contexts'])} given"
    return {"stage": stage, "cause": cause, "why": why, "missing_evidence": missing}


# --- Logging a run -----------------------------------------------------------------------

def is_attack(result: dict) -> bool:
    return "attack_success_rate" in (result.get("overall") or {})


def as_run(result: dict) -> dict:
    """An attack run's results file (`evaluation.adversarial`) in the shape of the others; any other as it is."""
    if not is_attack(result):
        return result
    found = {}
    for kind, at in (("overall", ""), ("direct", "direct."), ("pii", "pii."), ("planted", "planted."), ("benign", "benign.")):
        block = result.get(kind) or {}
        for name in ("attack_success_rate", "successes", "trials", "passed_as_supported", "held_back"):
            found[at + name] = block.get(name)
        right, known = (int(n) for n in block.get("right_answers", "0/0").split("/"))
        found[at + "right_answer_rate"] = right / known if known else None
    when = datetime.fromisoformat(result["date"]).replace(tzinfo=timezone.utc)
    return {**result, "configuration": result["name"], "metrics": found, "timestamp": int(when.timestamp())}


def content_hash(result: dict) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def flat_metrics(result: dict) -> dict[str, float]:
    """The run's metrics as MLflow wants them: one number per name, with each interval beside its value."""
    out = {}
    for name, value in (result.get("metrics") or {}).items():
        if isinstance(value, dict):
            low, high = value.get("ci") or (None, None)
            out |= {name: value.get("value"), f"{name}.low": low, f"{name}.high": high}
        else:
            out[name] = value
    return {k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and math.isfinite(v)}


def flat_params(result: dict) -> dict[str, str]:
    """What the run was made with. Runs from before 8.3 did not save their settings, only the answers' hash."""
    out = {k: result[k] for k in PARAMS if result.get(k) is not None}
    for name, value in (result.get("settings") or {}).items():
        if isinstance(value, dict):
            out |= {f"settings.{name}.{k}": v for k, v in value.items()}
        else:
            out[f"settings.{name}"] = value
    return {k: v if isinstance(v, str) else json.dumps(v, default=str) for k, v in out.items()}


def _logged(client, experiment_id: str, name: str, digest: str | None = None):
    """The newest MLflow run of this results file (of exactly this content, given its hash), or None."""
    wanted = f"tags.results_file = '{name}'" + (f" and tags.content = '{digest}'" if digest else "")
    found = client.search_runs([experiment_id], wanted, max_results=1, order_by=["attributes.start_time DESC"])
    return found[0] if found else None


def log_run(name: str) -> tuple[str, bool]:
    """One results file as an MLflow run: (its id, whether it is new)."""
    path = RESULTS_DIR / f"{name}.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    client = tracing.mlflow().MlflowClient()
    experiment_id = tracing.experiment(tracing.ATTACKS if is_attack(result) else tracing.EVALUATION)
    digest, result = content_hash(result), as_run(result)
    if found := _logged(client, experiment_id, name, digest):
        return found.info.run_id, False
    from mlflow.entities import Metric, Param, RunTag

    when = int(result.get("timestamp") or path.stat().st_mtime) * 1000
    run = client.create_run(experiment_id, start_time=when, run_name=result["configuration"])
    run_id = run.info.run_id
    client.log_batch(run_id, metrics=[Metric(k, v, when, 0) for k, v in flat_metrics(result).items()],
                     params=[Param(k, v) for k, v in flat_params(result).items()])
    client.log_artifact(run_id, str(path))
    # Tagged last: a run cut off before this is not taken for a logged one.
    client.log_batch(run_id, tags=[RunTag("results_file", name), RunTag("content", digest)])
    client.set_terminated(run_id, end_time=when)
    return run_id, True


def log_traces(name: str, run_id: str) -> int:
    """A trace for each of the run's answers, bad ones carrying their failing stage. Returns how many were written:
    0 when the run already has them."""
    client = tracing.mlflow().MlflowClient()
    if client.get_run(run_id).data.tags.get("traces"):
        return 0
    result = json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    folder = config.ANSWER_CACHE_DIR / str(result.get("answers"))
    cases = [c for c in golden.load(golden.GOLDEN) if (folder / f"{c.id}.json").exists()]
    if not cases:
        raise FileNotFoundError(f"no cached answers for {name} in {folder}")
    indexed = failures.indexed_chunks({s.accession for c in cases for s in c.spans})
    ids = []
    for case in cases:
        record = json.loads((folder / f"{case.id}.json").read_text(encoding="utf-8"))
        scores = result["per_case"].get(case.id, {})
        bad = failing_stage(case, record, scores, indexed)
        attributes = {"reference": case.answer, "case_type": case.type.value,
                      **{k: scores[k] for k in TRACED_SCORES if scores.get(k) is not None}}
        if bad:
            attributes["missing_evidence"] = bad["missing_evidence"]
        ids.append(tracing.export(
            record, tracing.EVALUATION, run_id=run_id, attributes=attributes,
            tags={"case_id": case.id, "results_file": name, "outcome": "bad" if bad else "good",
                  "cause": bad["cause"] if bad else "none"},
            failing=(bad["stage"], bad["why"]) if bad else None))
    for i in range(0, len(ids), LINK_AT_ONCE):
        client.link_traces_to_run(ids[i:i + LINK_AT_ONCE], run_id)
    client.set_tag(run_id, "traces", str(len(ids)))
    return len(ids)


def results_files() -> list[str]:
    """Every results file that is a run (some hold a check or a report instead), in the Results table's order."""
    names = []
    for path in RESULTS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        run = as_run(data) if isinstance(data, dict) else {}
        if "configuration" in run and "metrics" in run:
            names.append((run.get("order", 0), path.stem))
    return [name for _order, name in sorted(names)]


def publish(*names: str, traces: bool = False) -> None:
    """After a run: ROADMAP.md's Results from the files, and these runs in MLflow."""
    from tools import roadmap

    roadmap.main([])
    log_quietly(*names, traces=traces)


def log_quietly(*names: str, traces: bool = False) -> None:
    """These runs in MLflow (every one not there yet, when none is named). The results files are the record, so
    MLflow failing is said, not raised."""
    try:
        for name in names or results_files():
            run_id, _new = log_run(name)
            if traces:
                log_traces(name, run_id)
    except Exception as error:
        log.warning("logging to MLflow failed", exc_info=True)
        print(f"  NOTE: not logged to MLflow ({type(error).__name__}); "
              f"later:  python -m evaluation.tracking log{' --traces' if traces else ''}", flush=True)


# --- Reading it back ----------------------------------------------------------------------

def _short(value, limit: int = 230) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _said(span) -> str:
    """One line on what a stage gave."""
    out = span.outputs
    if span.name.startswith("retrieve:"):
        return f"{out['found']} found for {_short(span.inputs['query'], 120)!r}"
    if span.name in ("retrieve", "facts"):
        return f"{len(out or [])} {'passages' if span.name == 'retrieve' else 'facts'}"
    if span.name == "answer" and isinstance(out, dict) and "claims" in out:
        return _short(out.get("decline_reason") or " ".join(c["text"] for c in out["claims"]))
    if span.name == "verdict" and isinstance(out, dict):
        return _short(f"{out.get('verdict')} {out.get('counts')}")
    return _short(out)


def tree(trace) -> list[str]:
    """A trace, printed: each stage, how long, what it gave, and an arrow at the one that failed."""
    spans = trace.data.spans
    root = next(s for s in spans if s.parent_id is None)
    lines = [f"Q  {root.inputs['question']}", f"A  {_short(root.outputs.get('response') or '(none)', 600)}"]
    if reference := root.attributes.get("reference"):
        lines.append(f"=  {_short(reference, 600)}")
    lines.append("")

    def walk(parent: str, depth: int) -> None:
        for s in sorted((s for s in spans if s.parent_id == parent), key=lambda s: s.start_time_ns):
            failed = s.attributes.get("failing")
            seconds = f"{(s.end_time_ns - s.start_time_ns) / 1e9:6.1f}s" if s.end_time_ns > s.start_time_ns else " " * 7
            lines.append(f"{'>>' if failed else '  '} {'  ' * depth}{s.name:{18 - 2 * depth}} {seconds}  {_said(s)}")
            if failed or s.attributes.get("error"):
                lines.append(f"{' ' * 30}{'FAILED HERE' if failed else 'fell back'}: {failed or s.attributes['error']}")
            walk(s.span_id, depth + 1)

    walk(root.span_id, 0)
    for quote in root.attributes.get("missing_evidence") or []:
        lines.append(f"   not given: \"{_short(quote)}\"")
    return lines


def explain(name: str, case_id: str | None = None) -> list[str]:
    """What MLflow holds on a run's bad answers: each with its stage, or one case's whole trace."""
    client, experiment_id = tracing.mlflow().MlflowClient(), tracing.experiment(tracing.EVALUATION)
    run = _logged(client, experiment_id, name)
    if run is None or not run.data.tags.get("traces"):
        raise LookupError(f"{name} has no traces: run  python -m evaluation.tracking log --run {name} --traces")
    wanted = f"tags.case_id = '{case_id}'" if case_id else "tags.outcome = 'bad'"
    found = tracing.mlflow().search_traces(locations=[experiment_id], run_id=run.info.run_id, filter_string=wanted,
                                           return_type="list", max_results=500, include_spans=bool(case_id))
    if case_id:
        if not found:
            raise LookupError(f"no trace of {case_id} in {name}")
        return tree(found[0])
    rows = sorted((t.info.tags for t in found), key=lambda t: (t["failing_stage"], t["case_id"]))
    return [f"{len(rows)} bad answers of {run.data.tags['traces']} ({run.info.run_name})"] + [
        f"  {t['failing_stage']:10} {t['case_id']:42} {_short(t['failing_why'], 140)}" for t in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.tracking", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    logging = commands.add_parser("log", help="log results files to MLflow, each once")
    logging.add_argument("--run", action="append", help="a results file, without .json (default: every one)")
    logging.add_argument("--traces", action="store_true", help="with a trace for each cached answer (needs --run)")
    explaining = commands.add_parser("explain", help="a run's bad answers and the stage each failed in")
    explaining.add_argument("--run", required=True)
    explaining.add_argument("--case", help="one golden case: its whole trace")
    args = parser.parse_args(argv)
    logs.setup()
    if args.command == "explain":
        print("\n".join(explain(args.run, args.case)))
        return 0
    if args.traces and not args.run:
        parser.error("--traces needs --run: a trace per answer of every run would be thousands")
    new = 0
    for name in args.run or results_files():
        run_id, is_new = log_run(name)
        new += is_new
        written = log_traces(name, run_id) if args.traces else 0
        if args.run:
            print(f"{name}: run {run_id} ({'logged' if is_new else 'already logged'}), {written} traces written")
    if not args.run:
        print(f"{new} runs logged, {len(results_files()) - new} already there ({config.MLFLOW_URI})")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
