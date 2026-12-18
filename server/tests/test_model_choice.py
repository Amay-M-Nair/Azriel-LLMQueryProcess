"""Model choice (ROADMAP 6.2): 20b vs 120b and effort levels, each as its own full run.

The rows are written by `python -m evaluation.evaluate ... --stage / --all-120b / --cheap-host`;
the temperature ablation is R6's (NEO, rows 23-25), on the answer stage.
"""

from __future__ import annotations

import argparse
import json

import pytest

from evaluation import evaluate
from utils import config

pytestmark = pytest.mark.roadmap("6.2")
RESULTS = config.PROJECT_ROOT / "evaluation" / "results"

#: The routed build (6.1's row 37) and each 6.2 comparison against it.
ROWS = ("split_route", "model_all_120b", "model_answer_20b", "effort_low", "effort_high")


def test_a_stage_setting_reads_model_and_effort():
    assert evaluate.stage_setting("answer=20b:medium") == ("answer", config.GROQ_CHEAP_MODEL, "medium")
    assert evaluate.stage_setting("decompose=120b:low") == ("decompose", config.GROQ_MODEL, "low")
    for bad in ("answer", "answer=20b", "answer=70b:low", "answer=20b:max", "nowhere=20b:low"):
        with pytest.raises(argparse.ArgumentTypeError):
            evaluate.stage_setting(bad)


def test_the_stage_table_for_a_run():
    stages = {"facets": (config.GROQ_CHEAP_MODEL, "low"), "answer": (config.GROQ_MODEL, "medium")}
    assert evaluate.staged(stages, []) == stages
    assert evaluate.staged(stages, [], all_120b=True) == {"facets": (config.GROQ_MODEL, "low"),
                                                          "answer": (config.GROQ_MODEL, "medium")}
    swapped = evaluate.staged(stages, [("answer", config.GROQ_CHEAP_MODEL, "high")])
    assert swapped["answer"] == (config.GROQ_CHEAP_MODEL, "high") and swapped["facets"] == stages["facets"]
    assert stages["answer"] == (config.GROQ_MODEL, "medium"), "the table passed in is not changed"


def test_the_options_reach_config(monkeypatch):
    seen = {}
    monkeypatch.setattr(evaluate.answers, "open_store", lambda *a, **k: _Nothing())
    monkeypatch.setattr(evaluate.snap, "load", lambda: {"version": 1})
    monkeypatch.setattr(evaluate, "run", lambda args, snapshot, store: seen.update(
        stages=dict(config.GROQ_STAGES), cheap=config.CHEAP_HOST) or 0)
    monkeypatch.setattr(config, "GROQ_STAGES", dict(config.GROQ_STAGES))
    monkeypatch.setattr(config, "CHEAP_HOST", None)
    monkeypatch.setattr(config, "ANSWER_HOST", None)
    evaluate.main(["--stage", "answer=20b:low", "--cheap-host", "bedrock"])
    assert seen["stages"]["answer"] == (config.GROQ_CHEAP_MODEL, "low") and seen["cheap"] == "bedrock"


def test_a_raised_token_cap_reaches_new_providers(monkeypatch):
    from backend.providers.groq_provider import GroqProvider

    seen = {}
    monkeypatch.setattr(evaluate.answers, "open_store", lambda *a, **k: _Nothing())
    monkeypatch.setattr(evaluate.snap, "load", lambda: {"version": 1})
    monkeypatch.setattr(evaluate, "run", lambda args, snapshot, store: seen.update(
        cap=GroqProvider().max_tokens) or 0)
    monkeypatch.setattr(config, "GROQ_STAGES", dict(config.GROQ_STAGES))
    monkeypatch.setattr(config, "GROQ_MAX_TOKENS", config.GROQ_MAX_TOKENS)
    monkeypatch.setattr(config, "CHEAP_HOST", None)
    monkeypatch.setattr(config, "ANSWER_HOST", None)
    evaluate.main(["--max-tokens", "16384"])
    assert seen["cap"] == 16384


class _Nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


# --- Done when: the rows show $/query, p95 and quality ------------------------------------------

def test_the_rows_show_cost_latency_and_quality():
    missing = [row for row in ROWS if not (RESULTS / f"{row}.json").exists()]
    if missing:
        pytest.skip(f"not run yet: {', '.join(missing)}")
    for row in ROWS:
        metrics = json.loads((RESULTS / f"{row}.json").read_text(encoding="utf-8"))["metrics"]
        for name in ("cost_per_query", "p95_seconds", "answer_correctness", "faithfulness", "multi_hop_pass"):
            value = metrics.get(name)
            if isinstance(value, dict):  # quality metrics carry a CI; cost and p95 are plain numbers
                value = value.get("value")
            assert value is not None, f"{row} has no {name}"
