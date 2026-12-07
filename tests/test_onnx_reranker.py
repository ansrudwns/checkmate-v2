"""Tests for ONNX FP32/INT8 Cross-Encoder reranker parity and fallback safety."""

from pathlib import Path

import pytest

from checkmate.config import Settings
from checkmate.ingestion.build_index import load_hybrid_retriever
from checkmate.retrieval.onnx_reranker import OnnxCrossEncoderReranker
from checkmate.retrieval.reranker import CrossEncoderReranker
from checkmate.schemas.retrieval import LegalChunk


def _sample_candidates() -> list[tuple[int, LegalChunk]]:
    return [
        (
            0,
            LegalChunk(
                chunk_id="c0",
                domain="lease",
                law_name="주택임대차보호법",
                article_id="제3조",
                article_title="대항력 등",
                text="[주택임대차보호법 | 제3조(대항력 등)] 임차인이 주택의 인도와 주민등록을 마친 때에는 그 다음 날부터 제삼자에 대하여 효력이 생긴다.",
                source_file="lease.pdf",
            ),
        ),
        (
            1,
            LegalChunk(
                chunk_id="c1",
                domain="lease",
                law_name="건축법",
                article_id="제1조",
                article_title="목적",
                text="[건축법 | 제1조(목적)] 이 법은 건축물의 대지ㆍ구조ㆍ설비 기준 및 용도 등을 정하여 공공복리 증진에 이바지하는 것을 목적으로 한다.",
                source_file="arch.pdf",
            ),
        ),
    ]


def test_build_index_falls_back_to_torch_when_onnx_missing(tmp_path: Path) -> None:
    cfg = Settings(index_dir=Path("data/index"), reranker_backend="onnx_int8")
    # Point to a non-existent onnx path via custom subdir copy test or verify _build_reranker fallback
    from checkmate.ingestion.build_index import _build_reranker

    missing_cfg = Settings(index_dir=tmp_path, reranker_backend="onnx_int8")
    reranker = _build_reranker(missing_cfg)
    assert isinstance(reranker, CrossEncoderReranker)
    assert cfg.rerank_candidates == 10


def test_onnx_int8_reranker_matches_top1_ranking() -> None:
    onnx_dir = Path("data/index/onnx")
    int8_path = onnx_dir / "reranker_int8.onnx"
    if not int8_path.exists():
        pytest.skip("ONNX INT8 model not exported yet")

    reranker = OnnxCrossEncoderReranker(onnx_path=int8_path, tokenizer_name_or_path=onnx_dir)
    ranked = reranker.rerank(
        "집주인이 바뀌어도 세입자가 대항력을 유지하려면?",
        _sample_candidates(),
        top_k=2,
    )
    assert len(ranked) == 2
    assert ranked[0][0] == 0
    assert ranked[0][1] > ranked[1][1]

    retriever = load_hybrid_retriever(enable_reranker=True, reranker_backend="onnx_int8")
    assert isinstance(retriever.reranker, OnnxCrossEncoderReranker)
