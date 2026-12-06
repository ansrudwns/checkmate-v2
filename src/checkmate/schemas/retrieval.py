"""Retrieval chunk and search result schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LegalChunk(BaseModel):
    """Single indexed unit of a Korean statute or form document."""

    chunk_id: str
    domain: Literal["lease", "labor"]
    doc_type: Literal["statute", "form"] = "statute"
    law_name: str
    chapter: str = ""
    article_id: str = ""
    article_title: str = ""
    text: str
    source_file: str
    page_start: int = 1
    page_end: int = 1


class SearchHit(BaseModel):
    """Ranked retrieval result with per-stage scores."""

    chunk: LegalChunk
    score: float
    stage_scores: dict[str, float] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Search API payload with stage latency breakdown."""

    query: str
    mode: Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
    hits: list[SearchHit]
    latency_ms: dict[str, float] = Field(default_factory=dict)
