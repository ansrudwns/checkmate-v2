"""FastAPI endpoint tests using TestClient and lightweight in-memory retriever."""

import numpy as np
import pymupdf
from fastapi.testclient import TestClient

from checkmate.api.main import create_app
from checkmate.retrieval.bm25 import BM25Retriever
from checkmate.retrieval.dense import DenseRetriever
from checkmate.retrieval.hybrid import HybridRetriever
from checkmate.retrieval.tokenizer import KiwiLegalTokenizer
from checkmate.schemas.retrieval import LegalChunk


class _StubDense(DenseRetriever):
    def encode_query(self, query: str) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


def _build_test_client() -> TestClient:
    chunks = [
        LegalChunk(
            chunk_id="lease-1",
            domain="lease",
            law_name="주택임대차보호법",
            article_id="제3조",
            article_title="대항력 등",
            text="주택의 인도와 주민등록을 마친 때에는 제삼자에 대하여 효력이 생긴다.",
            source_file="lease.pdf",
        ),
        LegalChunk(
            chunk_id="labor-1",
            domain="labor",
            law_name="근로기준법",
            article_id="제20조",
            article_title="위약 예정의 금지",
            text="사용자는 근로계약 불이행에 대한 위약금 또는 손해배상액을 예정하는 계약을 체결하지 못한다.",
            source_file="labor.pdf",
        ),
    ]
    bm25 = BM25Retriever(chunks, tokenizer=KiwiLegalTokenizer())
    dense = _StubDense(
        chunks,
        embeddings=np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 0.0]], dtype=np.float32),
        model_name="stub-e5",
    )
    retriever = HybridRetriever(chunks=chunks, bm25=bm25, dense=dense, reranker=None)
    app = create_app(retriever=retriever)
    return TestClient(app)


def test_api_health_search_analyze_and_redact() -> None:
    client = _build_test_client()

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["chunk_count"] == 2

    r_search = client.post(
        "/api/v2/search",
        json={"query": "대항력 주민등록", "mode": "hybrid", "domain": "lease", "top_k": 1},
    )
    assert r_search.status_code == 200
    assert r_search.json()["hits"][0]["chunk"]["article_id"] == "제3조"

    r_lease = client.post(
        "/api/v2/analyze/lease",
        json={
            "contract": {
                "address": "서울시 강남구 역삼동 100-1",
                "lessor_name": "홍길동",
                "deposit_amount": 250000000,
                "special_terms": ["전입신고는 1개월 뒤 진행"],
            },
            "registry": {
                "property_address": "서울특별시 강남구 역삼동 100-1",
                "owner_name": "홍길동",
                "issue_date": "2026-12-01",
                "rights": [{"type": "근저당권", "rank": 1, "amount": 100000000}],
            },
            "market_price": {"price": "4억원"},
            "search_mode": "hybrid",
        },
    )
    assert r_lease.status_code == 200
    body = r_lease.json()
    assert body["domain"] == "lease"
    assert body["summary"]["risk_count"] >= 2

    r_labor = client.post(
        "/api/v2/analyze/labor",
        json={
            "contract": {
                "employer_name": "테스트주식회사",
                "start_date": "2026-01-01",
                "salary": 1800000,
                "work_hours": "주 56시간",
                "special_terms": ["중도 퇴사 시 위약금 100만원"],
            },
            "search_mode": "hybrid",
        },
    )
    assert r_labor.status_code == 200
    assert r_labor.json()["summary"]["risk_count"] >= 3

    # Build a synthetic PDF and test /api/v2/redact/pdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Property: Seoul 123-45\nRRN: 900101-1234567\nPhone: 010-1234-5678")
    pdf_bytes = doc.tobytes()
    doc.close()

    r_redact = client.post(
        "/api/v2/redact/pdf",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        data={"target_address": "Seoul 123-45"},
    )
    assert r_redact.status_code == 200
    redact_data = r_redact.json()
    assert redact_data["leaked_items_count"] == 0
    assert redact_data["redacted_boxes"] >= 2
