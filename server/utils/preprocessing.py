"""Tidy a question without changing what it asks: only whitespace and look-alike characters, never case or punctuation
("What is NOT covered?" is not "what is covered")."""

import re
import unicodedata
from dataclasses import dataclass


@dataclass
class Query:
    """The question as typed, which the answer is written from, and as cleaned, which classification and search see."""

    original: str
    cleaned: str

    @property
    def is_empty(self) -> bool:
        return not self.cleaned

    @property
    def word_count(self) -> int:
        return len(self.cleaned.split())


def preprocess(text: str) -> Query:
    """Normalise whitespace and unicode form, and nothing else."""
    original = text if text is not None else ""

    # NFKC folds what a paste drags in (non-breaking spaces, full-width digits) onto plain characters.
    cleaned = unicodedata.normalize("NFKC", original)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return Query(original=original, cleaned=cleaned)
