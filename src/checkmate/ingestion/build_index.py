"""CLI and loader helpers to ingest statute PDFs and cache chunks + dense embeddings."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from checkmate.config import Settings, get_settings
from checkmate.ingestion.legal_chunker import LegalArticleChunker, NaiveChunker
from checkmate.ingestion.pdf_loader import load_statute_directory
from checkmate.retrieval.bm25 import BM25Retriever
from checkmate.retrieval.dense import DenseRetriever
from checkmate.retrieval.hybrid import HybridRetriever
from checkmate.retrieval.onnx_reranker import OnnxCrossEncoderReranker
from checkmate.retrieval.reranker import CrossEncoderReranker
from checkmate.retrieval.tokenizer import KiwiLegalTokenizer
from checkmate.schemas.retrieval import LegalChunk


def _save_chunks(chunks: list[LegalChunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")


def load_chunks(path: Path) -> list[LegalChunk]:
    chunks: list[LegalChunk] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(LegalChunk.model_validate_json(line))
    return chunks


def build_all_indexes(settings: Settings | None = None) -> dict[str, int]:
    """Parse raw PDFs, generate legal & naive chunks, compute embeddings, and save to disk."""
    cfg = settings or get_settings()
    t0 = time.perf_counter()

    statutes = load_statute_directory(cfg.raw_dir)
    if not statutes:
        raise RuntimeError(f"No statute PDFs found under {cfg.raw_dir}")

    legal_chunks = LegalArticleChunker().chunk_statutes(statutes)
    naive_chunks = NaiveChunker().chunk_statutes(statutes)

    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    _save_chunks(legal_chunks, cfg.index_dir / "legal_chunks.jsonl")
    _save_chunks(naive_chunks, cfg.index_dir / "naive_chunks.jsonl")

    encoder = SentenceTransformer(cfg.embedding_model, device="cpu")
    dense_legal = DenseRetriever.encode_passages(
        legal_chunks, model_name=cfg.embedding_model, batch_size=32, encoder=encoder
    )
    dense_legal.save_embeddings(cfg.index_dir / "legal_embeddings.npy")

    meta = {
        "statute_count": len(statutes),
        "legal_chunks": len(legal_chunks),
        "naive_chunks": len(naive_chunks),
        "embedding_model": cfg.embedding_model,
        "embedding_dim": int(dense_legal.embeddings.shape[1]),
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    (cfg.index_dir / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def _build_reranker(cfg: Settings, backend: str | None = None):
    choice = backend or cfg.reranker_backend
    onnx_dir = cfg.index_dir / "onnx"
    fp32_path = onnx_dir / "reranker_fp32.onnx"
    int8_path = onnx_dir / "reranker_int8.onnx"
    tok_src = onnx_dir if (onnx_dir / "tokenizer_config.json").exists() else cfg.reranker_model

    if choice in ("onnx_int8", "auto") and int8_path.exists():
        return OnnxCrossEncoderReranker(onnx_path=int8_path, tokenizer_name_or_path=tok_src)
    if choice == "onnx_fp32" and fp32_path.exists():
        return OnnxCrossEncoderReranker(onnx_path=fp32_path, tokenizer_name_or_path=tok_src)
    return CrossEncoderReranker(model_name=cfg.reranker_model)


def load_hybrid_retriever(
    settings: Settings | None = None,
    enable_reranker: bool = True,
    reranker_backend: str | None = None,
) -> HybridRetriever:
    """Load prebuilt legal chunks + embeddings (building if absent) and return HybridRetriever."""
    cfg = settings or get_settings()
    chunks_path = cfg.index_dir / "legal_chunks.jsonl"
    emb_path = cfg.index_dir / "legal_embeddings.npy"
    if not chunks_path.exists() or not emb_path.exists():
        build_all_indexes(cfg)

    chunks = load_chunks(chunks_path)
    embeddings = np.load(emb_path)

    bm25 = BM25Retriever(chunks, tokenizer=KiwiLegalTokenizer())
    dense = DenseRetriever(chunks, embeddings=embeddings, model_name=cfg.embedding_model)
    reranker = _build_reranker(cfg, backend=reranker_backend) if enable_reranker else None
    return HybridRetriever(
        chunks=chunks,
        bm25=bm25,
        dense=dense,
        reranker=reranker,
        rrf_k=cfg.rrf_k,
        bm25_weight=cfg.bm25_weight,
        dense_weight=cfg.dense_weight,
        rerank_candidates=cfg.rerank_candidates,
    )


def main() -> None:
    meta = build_all_indexes()
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
