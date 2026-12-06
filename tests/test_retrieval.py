"""Unit tests for BM25, Dense, Hybrid RRF, and Reranker retrieval logic."""

import numpy as np

from checkmate.retrieval.bm25 import BM25Retriever
from checkmate.retrieval.dense import DenseRetriever
from checkmate.retrieval.hybrid import HybridRetriever
from checkmate.retrieval.tokenizer import KiwiLegalTokenizer, WhitespaceTokenizer
from checkmate.schemas.retrieval import LegalChunk


class _FakeDenseRetriever(DenseRetriever):
    def encode_query(self, query: str) -> np.ndarray:
        if "근저당" in query or "보증금" in query:
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)


class _FakeReranker:
    def rerank(self, query: str, candidates: list[tuple[int, LegalChunk]], top_k: int = 5):
        scored = []
        for idx, chunk in candidates:
            score = 5.0 if "우선변제권" in chunk.text else 1.0
            scored.append((idx, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


def _sample_chunks() -> list[LegalChunk]:
    return [
        LegalChunk(
            chunk_id="c1",
            domain="lease",
            law_name="주택임대차보호법",
            article_id="제3조",
            article_title="대항력 등",
            text="[주택임대차보호법 | 제3조(대항력 등)] 주택의 인도와 주민등록을 마친 때에는 제삼자에 대하여 효력이 생긴다.",
            source_file="test.pdf",
        ),
        LegalChunk(
            chunk_id="c2",
            domain="lease",
            law_name="주택임대차보호법",
            article_id="제3조의2",
            article_title="보증금의 회수",
            text="[주택임대차보호법 | 제3조의2(보증금의 회수)] 확정일자를 갖춘 임차인은 후순위권리자보다 우선변제권을 가진다.",
            source_file="test.pdf",
        ),
        LegalChunk(
            chunk_id="c3",
            domain="labor",
            law_name="근로기준법",
            article_id="제50조",
            article_title="근로시간",
            text="[근로기준법 | 제50조(근로시간)] 1주 간의 근로시간은 휴게시간을 제외하고 40시간을 초과할 수 없다.",
            source_file="test2.pdf",
        ),
    ]


def test_kiwi_tokenizer_handles_korean_particles_and_articles() -> None:
    kiwi = KiwiLegalTokenizer()
    ws = WhitespaceTokenizer()

    text = "임차인이 보증금을 우선변제권으로 제3조의2에 따라 보호받는다."
    kiwi_tokens = kiwi.tokenize(text)
    ws_tokens = ws.tokenize(text)

    assert "보증금" in kiwi_tokens
    assert "제3조의2" in kiwi_tokens
    assert "보증금" not in ws_tokens  # ws keeps attached particle "보증금을"


def test_hybrid_retriever_modes_and_domain_filter() -> None:
    chunks = _sample_chunks()
    bm25 = BM25Retriever(chunks, tokenizer=KiwiLegalTokenizer())
    embeddings = np.array([[0.8, 0.2], [0.95, 0.05], [0.0, 1.0]], dtype=np.float32)
    dense = _FakeDenseRetriever(chunks, embeddings=embeddings, model_name="fake-e5")
    retriever = HybridRetriever(
        chunks=chunks,
        bm25=bm25,
        dense=dense,
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    bm25_resp = retriever.search("보증금 우선변제권", mode="bm25", domain="lease", top_k=2)
    assert bm25_resp.hits[0].chunk.chunk_id == "c2"
    assert all(h.chunk.domain == "lease" for h in bm25_resp.hits)

    hybrid_resp = retriever.search("보증금 확정일자", mode="hybrid", domain="lease", top_k=2)
    assert hybrid_resp.hits[0].chunk.chunk_id == "c2"

    rerank_resp = retriever.search("보증금 확정일자", mode="hybrid_rerank", domain="lease", top_k=2)
    assert rerank_resp.hits[0].chunk.chunk_id == "c2"
    assert "rerank" in rerank_resp.hits[0].stage_scores
