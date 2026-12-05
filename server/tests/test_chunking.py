"""Recursive vs section-aware vs parent-child chunking (ROADMAP 4.4).

Done when: three rows exist and a winner is chosen. The rows are
`evaluation/results/chunking_*.json` (`python -m evaluation.chunking`); the
winner, recursive, is recorded in NEO.md's 4.4 notes. The last check skips
until the rows exist.
"""

import json

import pytest

from evaluation.chunking import ROWS, parents_of
from ingestion import chunker
from ingestion.sections import Section
from utils import config

pytestmark = pytest.mark.roadmap("4.4")


def test_section_chunks_never_cross_a_section():
    text = "Cover page words. " * 30 + "Item 1A. Risk Factors " + "Risks abound here. " * 200
    cut = text.index("Item 1A.")
    found = [Section("Cover", 0, cut), Section("Risk Factors", cut, len(text))]
    chunks = chunker.chunk_sections(text, found, "f.htm", chunk_words=40, overlap_words=10)
    assert {c.section for c in chunks} == {"Cover", "Risk Factors"}
    for c in chunks:
        section = next(s for s in found if s.name == c.section)
        assert section.start <= c.start_char < c.end_char <= section.end
        assert text[c.start_char:c.end_char] == c.text
        assert c.start_word == len(text[:c.start_char].split())
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_children_hand_over_distinct_parents():
    assert parents_of([4, 5, 6, 7], [0, 1, 2, 3, 0, 0, 1, 2], 2) == [0, 1]
    assert parents_of([], [0], 5) == []


def test_three_rows_exist():
    paths = [config.PROJECT_ROOT / "evaluation" / "results" / f"chunking_{name}.json" for name in ROWS]
    if not all(p.exists() for p in paths):
        pytest.skip("run  python -m evaluation.chunking --answers 61a247df783e")
    for p in paths:
        result = json.loads(p.read_text(encoding="utf-8"))
        assert result["metrics"]["recall_at_5"]["n"] == 89
        assert set(result["paired_vs_recursive"]) == {"recall_at_5", "recall_at_10", "mrr", "ndcg_at_10"}
    assert config.CHUNK_WORDS == 160 and config.CHUNK_OVERLAP_WORDS == 40, "the winner, recursive, stays in use"
