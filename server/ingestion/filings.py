"""The pinned snapshot's filings as text (ROADMAP 1.3).

What 1.3 built, minus the FAISS index it filled: the snapshot is now stored in
Neon by `python -m db.ingest --snapshot` (2.4), through the same loader and
chunker, and the FAISS store was retired after the parity check (2.6; NEO, P5).

Kept here because everything that reads a pinned filing goes through it:
- `source_name`: how a filing is named in the index and in citations;
- `load_filing_text`: a pinned filing's visible text (the minimal HTML loader),
  refusing a file whose hash is not the pinned one.
"""

from __future__ import annotations

from pathlib import Path

from ingestion.document_loader import html_text
from ingestion.edgar import _sha256


def source_name(pinned: dict) -> str:
    """How a filing is named in the index and in citations: "AAPL 10-K FY2026"."""
    return f"{pinned['ticker']} {pinned['form']} {pinned['fiscal_period']}{pinned['fiscal_year']}"


def load_filing_text(path: Path, sha256: str) -> str:
    """A pinned filing's visible text, refusing a file that is not the pinned one."""
    content = path.read_bytes()
    if _sha256(content) != sha256:
        raise ValueError(f"{path} does not match its pinned hash: run  python -m evaluation.snapshot")
    return html_text(content.decode("utf-8", errors="replace"))
