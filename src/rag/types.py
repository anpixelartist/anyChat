"""Data passed between components. The evaluation harness depends only on `Answer`.

Every model forbids unknown fields, so a typo in a key fails at once instead of
silently becoming a missing value (and a wrong score) later.
"""

from datetime import date
from pathlib import Path
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    model_validator,
)

# Versioned arXiv id, e.g. 2610.01234v1. The version pins the exact PDF we cite.
PaperId = Annotated[str, StringConstraints(pattern=r"^\d{4}\.\d{4,5}v\d+$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
ChunkId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paper(_Model):
    """One corpus paper. Every field except pdf_path comes from a lock-file line."""

    id: PaperId
    title: str
    authors: list[str]
    submitted: date
    categories: list[str]
    abstract: str
    sha256: Sha256
    pdf_path: Path | None = None


class Page(_Model):
    number: PositiveInt  # 1-based PDF page index, as cited: [2610.01234v1, p. 3]
    text: str
    section: str | None = None


class Document(_Model):
    paper: Paper
    pages: list[Page]
    parser_version: str


class Chunk(_Model):
    """A slice of a document's text. id = first 16 hex of SHA-256 over
    (paper_id, char_start, chunk-config hash); built in Phase 1."""

    id: ChunkId
    paper_id: PaperId
    text: str
    char_start: NonNegativeInt
    char_end: NonNegativeInt
    page_start: PositiveInt
    page_end: PositiveInt
    section: str | None = None
    n_tokens: PositiveInt

    @model_validator(mode="after")
    def _ranges_are_ordered(self) -> "Chunk":
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        if self.page_end < self.page_start:
            raise ValueError("page_end must not be before page_start")
        return self


class ScoredChunk(_Model):
    chunk: Chunk
    score: float
    retriever: str  # which retriever produced the score, e.g. "dense" or "bm25"


class Citation(_Model):
    """Frozen, so citations are hashable and can be compared as sets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paper_id: PaperId
    page: PositiveInt


class ChatResult(_Model):
    text: str  # reasoning already stripped
    prompt_tokens: NonNegativeInt
    completion_tokens: NonNegativeInt
    latency_ms: NonNegativeFloat


class Answer(_Model):
    question: str
    text: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool
    retrieved: list[ScoredChunk] = Field(default_factory=list)  # top k, for retrieval metrics
    context_ids: list[str] = Field(default_factory=list)  # top_n chunk ids shown to the model
    latency_ms: NonNegativeFloat
    prompt_tokens: NonNegativeInt
    completion_tokens: NonNegativeInt
    config_hash: str
