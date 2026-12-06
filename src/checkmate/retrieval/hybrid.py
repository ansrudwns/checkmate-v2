"""Hybrid retrieval combining BM25, Dense, Reciprocal Rank Fusion, and Cross-Encoder Rerank."""

from __future__ import annotations

import time
from typing import Literal

from checkmate.retrieval.bm25 import BM25Retriever
from checkmate.retrieval.dense import DenseRetriever
from checkmate.retrieval.reranker import CrossEncoderReranker
from checkmate.schemas.retrieval import LegalChunk, SearchHit, SearchResponse

SearchMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class HybridRetriever:
    """Configurable multi-stage legal retriever with latency instrumentation."""

    def __init__(
        self,
        chunks: list[LegalChunk],
        bm25: BM25Retriever,
        dense: DenseRetriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        rerank_candidates: int = 20,
    ) -> None:
        self.chunks = chunks
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.rerank_candidates = rerank_candidates

    def search(
        self,
        query: str,
        mode: SearchMode = "hybrid_rerank",
        top_k: int = 5,
        domain: str | None = None,
        law_name: str | None = None,
    ) -> SearchResponse:
        t0 = time.perf_counter()
        latency: dict[str, float] = {}

        if mode == "bm25":
            tb = time.perf_counter()
            bm25_hits = self.bm25.search(query, top_k=top_k, domain=domain, law_name=law_name)
            latency["bm25_ms"] = round((time.perf_counter() - tb) * 1000, 2)
            hits = [
                SearchHit(
                    chunk=self.chunks[idx],
                    score=score,
                    stage_scores={"bm25": round(score, 4)},
                )
                for idx, score in bm25_hits
            ]
            latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return SearchResponse(query=query, mode=mode, hits=hits, latency_ms=latency)

        if mode == "dense":
            if self.dense is None:
                raise RuntimeError("DenseRetriever is not configured")
            td = time.perf_counter()
            dense_hits = self.dense.search(query, top_k=top_k, domain=domain, law_name=law_name)
            latency["dense_ms"] = round((time.perf_counter() - td) * 1000, 2)
            hits = [
                SearchHit(
                    chunk=self.chunks[idx],
                    score=score,
                    stage_scores={"dense": round(score, 4)},
                )
                for idx, score in dense_hits
            ]
            latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return SearchResponse(query=query, mode=mode, hits=hits, latency_ms=latency)

        # Hybrid / Hybrid + Rerank via Weighted RRF
        if self.dense is None:
            raise RuntimeError("DenseRetriever is required for hybrid modes")

        candidate_pool = max(top_k, self.rerank_candidates) if mode == "hybrid_rerank" else max(top_k * 3, 25)

        tb = time.perf_counter()
        bm25_hits = self.bm25.search(query, top_k=candidate_pool, domain=domain, law_name=law_name)
        latency["bm25_ms"] = round((time.perf_counter() - tb) * 1000, 2)

        td = time.perf_counter()
        dense_hits = self.dense.search(query, top_k=candidate_pool, domain=domain, law_name=law_name)
        latency["dense_ms"] = round((time.perf_counter() - td) * 1000, 2)

        tr = time.perf_counter()
        bm25_raw = dict(bm25_hits)
        dense_raw = dict(dense_hits)
        rrf_scores: dict[int, float] = {}

        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + self.bm25_weight / (self.rrf_k + rank)
        for rank, (idx, _) in enumerate(dense_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + self.dense_weight / (self.rrf_k + rank)

        fused = sorted(rrf_scores.items(), key=lambda pair: pair[1], reverse=True)
        latency["rrf_ms"] = round((time.perf_counter() - tr) * 1000, 2)

        if mode == "hybrid" or self.reranker is None:
            hits = [
                SearchHit(
                    chunk=self.chunks[idx],
                    score=round(score, 6),
                    stage_scores={
                        "rrf": round(score, 6),
                        "bm25": round(bm25_raw.get(idx, 0.0), 4),
                        "dense": round(dense_raw.get(idx, 0.0), 4),
                    },
                )
                for idx, score in fused[:top_k]
            ]
            latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return SearchResponse(query=query, mode="hybrid", hits=hits, latency_ms=latency)

        # Cross-Encoder reranking on top RRF candidates
        trr = time.perf_counter()
        top_candidates = [(idx, self.chunks[idx]) for idx, _ in fused[:candidate_pool]]
        reranked = self.reranker.rerank(query, top_candidates, top_k=top_k)
        latency["rerank_ms"] = round((time.perf_counter() - trr) * 1000, 2)

        rrf_map = dict(fused)
        hits = [
            SearchHit(
                chunk=self.chunks[idx],
                score=round(ce_score, 6),
                stage_scores={
                    "rerank": round(ce_score, 4),
                    "rrf": round(rrf_map.get(idx, 0.0), 6),
                    "bm25": round(bm25_raw.get(idx, 0.0), 4),
                    "dense": round(dense_raw.get(idx, 0.0), 4),
                },
            )
            for idx, ce_score in reranked
        ]
        latency["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return SearchResponse(query=query, mode="hybrid_rerank", hits=hits, latency_ms=latency)
