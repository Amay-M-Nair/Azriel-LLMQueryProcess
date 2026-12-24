"""Split a filing's text into overlapping passages small enough to embed.

Cuts prefer a paragraph break, then a sentence, then a word. Sizes are in words, because the limit that matters is
what the embedding model reads.
"""

from dataclasses import dataclass

from utils import config


@dataclass
class Chunk:
    """One retrievable passage, and everything needed to cite it. `text[start_char:end_char]` of its filing is the
    passage; -1 when it was not located."""

    text: str
    source: str              # "AAPL 10-K FY2026"
    page: int                # a filing is one page
    chunk_id: str = ""
    start_word: int = 0
    end_word: int = 0
    start_char: int = -1
    end_char: int = -1
    ticker: str = ""
    accession: str = ""
    form: str = ""           # "10-K" | "10-Q"
    fiscal_year: int = 0
    fiscal_period: str = ""  # "FY" | "Q1" | "Q2" | "Q3"
    section: str = ""        # "MD&A", "Risk Factors", ... (ingestion/sections.py)
    kind: str = "text"       # "text" | "table" | "fact"

    @property
    def label(self) -> str:
        if self.kind == "fact":
            return self.source
        return f"{self.source} p.{self.page}"


def slug(source: str) -> str:
    """A filing's name as it appears in its chunks' ids."""
    return "".join(c if c.isalnum() else "_" for c in source).strip("_").lower()


def chunk_text(text: str, source: str) -> list[Chunk]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_WORDS,
        chunk_overlap=config.CHUNK_OVERLAP_WORDS,
        length_function=lambda t: len(t.split()),
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        keep_separator=True,
    )
    chunks: list[Chunk] = []
    cursor = 0
    for piece in splitter.split_text(text):
        piece = piece.strip()
        if not piece:
            continue
        # From the cursor, so overlapping pieces stay in order rather than all matching the first occurrence.
        position = text.find(piece, cursor)
        if position == -1:
            position = text.find(piece)
        start_word = 0
        if position != -1:
            cursor = position + 1
            start_word = len(text[:position].split())
        chunks.append(Chunk(
            text=piece, source=source, page=1, chunk_id=f"{slug(source)}_page1_chunk{len(chunks)}",
            start_word=start_word, end_word=start_word + len(piece.split()),
            start_char=position, end_char=position + len(piece) if position != -1 else -1,
        ))
    return chunks
