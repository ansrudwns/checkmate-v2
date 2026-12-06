"""Sparse BM25 retriever with metadata filtering."""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from checkmate.retrieval.tokenizer import LegalTokenizer
from checkmate.schemas.retrieval import LegalChunk


class BM25Retriever:
    """In-memory BM25Okapi index over LegalChunk corpus."""

    def __init__(self, chunks: list[LegalChunk], tokenizer: LegalTokenizer) -> None:
        self.chunks = chunks
        self.tokenizer = tokenizer
        self._tokenized_corpus = [tokenizer.tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if chunks else None

    def search(
        self,
        query: str,
        top_k: int = 10,
        domain: str | None = None,
        law_name: str | None = None,
    ) -> list[tuple[int, float]]:
        """Return list of (chunk_index, raw_bm25_score) sorted descending."""
        if not self._bm25 or not query.strip():
            return []

        q_tokens = self.tokenizer.tokenize(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        scored: list[tuple[int, float]] = []
        for idx, score in enumerate(scores):
            if score <= 0.0:
                continue
            chunk = self.chunks[idx]
            if domain and chunk.domain != domain:
                continue
            if law_name and chunk.law_name != law_name:
                continue
            scored.append((idx, float(score)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
