"""6-way controlled retrieval ablation benchmark over 50 Korean legal queries."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from checkmate.config import get_settings
from checkmate.ingestion.build_index import build_all_indexes, load_chunks
from checkmate.retrieval.bm25 import BM25Retriever
from checkmate.retrieval.dense import DenseRetriever
from checkmate.retrieval.hybrid import HybridRetriever
from checkmate.retrieval.reranker import CrossEncoderReranker
from checkmate.retrieval.tokenizer import KiwiLegalTokenizer, WhitespaceTokenizer
from checkmate.schemas.retrieval import LegalChunk


def _load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _is_relevant_chunk(chunk: LegalChunk, relevant_articles: list[dict[str, str]], is_naive: bool) -> bool:
    for ref in relevant_articles:
        if chunk.law_name != ref["law_name"]:
            continue
        art = ref["article_id"]
        if not is_naive:
            if chunk.article_id == art:
                return True
        else:
            # Fair matching for naive chunking: law_name matches + article header boundary inside chunk text
            pattern = rf"(?:^|\s){re.escape(art)}(?=\s*\(|\s|의?\b)"
            if re.search(pattern, chunk.text):
                return True
    return False


def _dcg(rels: list[int], k: int) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(rels[:k]) if rel > 0)


def _evaluate_system(
    name: str,
    retriever: HybridRetriever,
    mode: str,
    queries: list[dict[str, Any]],
    is_naive: bool = False,
) -> dict[str, Any]:
    latencies: list[float] = []
    r1_list: list[float] = []
    r3_list: list[float] = []
    r5_list: list[float] = []
    r10_list: list[float] = []
    mrr10_list: list[float] = []
    ndcg5_list: list[float] = []

    for q in queries:
        t0 = time.perf_counter()
        resp = retriever.search(
            query=q["query"],
            mode=mode,  # type: ignore[arg-type]
            top_k=10,
            domain=q["domain"],
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        rel_refs = q["relevant_articles"]
        # Deduplicate ranked hits at article level for fair Recall/MRR against multi-subchunk articles
        rels: list[int] = []
        seen_hit_keys: set[tuple[str, str]] = set()
        for hit in resp.hits:
            c = hit.chunk
            is_rel = _is_relevant_chunk(c, rel_refs, is_naive=is_naive)
            key = (c.law_name, c.article_id) if not is_naive and c.article_id else (c.chunk_id, "")
            if key in seen_hit_keys:
                continue
            seen_hit_keys.add(key)
            rels.append(1 if is_rel else 0)

        r1_list.append(1.0 if any(rels[:1]) else 0.0)
        r3_list.append(1.0 if any(rels[:3]) else 0.0)
        r5_list.append(1.0 if any(rels[:5]) else 0.0)
        r10_list.append(1.0 if any(rels[:10]) else 0.0)

        rr = 0.0
        for rank_idx, rel in enumerate(rels[:10], start=1):
            if rel > 0:
                rr = 1.0 / rank_idx
                break
        mrr10_list.append(rr)

        ideal_count = min(len(rel_refs), 5)
        idcg = _dcg([1] * ideal_count, 5)
        ndcg5_list.append((_dcg(rels, 5) / idcg) if idcg > 0 else 0.0)

    return {
        "system": name,
        "num_queries": len(queries),
        "recall_at_1": round(float(np.mean(r1_list)), 4),
        "recall_at_3": round(float(np.mean(r3_list)), 4),
        "recall_at_5": round(float(np.mean(r5_list)), 4),
        "recall_at_10": round(float(np.mean(r10_list)), 4),
        "mrr_at_10": round(float(np.mean(mrr10_list)), 4),
        "ndcg_at_5": round(float(np.mean(ndcg5_list)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def _verify_ground_truth(queries: list[dict[str, Any]], legal_chunks: list[LegalChunk]) -> None:
    index_keys = {(c.law_name, c.article_id) for c in legal_chunks}
    missing: list[str] = []
    for q in queries:
        for ref in q["relevant_articles"]:
            key = (ref["law_name"], ref["article_id"])
            if key not in index_keys:
                missing.append(f"{q['query_id']}: {key}")
    if missing:
        raise AssertionError(f"Ground truth references missing from corpus: {missing}")


def main() -> None:
    cfg = get_settings()
    legal_path = cfg.index_dir / "legal_chunks.jsonl"
    naive_path = cfg.index_dir / "naive_chunks.jsonl"
    emb_path = cfg.index_dir / "legal_embeddings.npy"
    if not (legal_path.exists() and naive_path.exists() and emb_path.exists()):
        build_all_indexes(cfg)

    legal_chunks = load_chunks(legal_path)
    naive_chunks = load_chunks(naive_path)
    legal_emb = np.load(emb_path)

    eval_dir = cfg.project_root / "eval"
    queries = _load_dataset(eval_dir / "dataset.jsonl")
    _verify_ground_truth(queries, legal_chunks)

    ws_tok = WhitespaceTokenizer()
    kiwi_tok = KiwiLegalTokenizer()
    encoder = SentenceTransformer(cfg.embedding_model, device="cpu")
    dense_legal = DenseRetriever(
        legal_chunks, embeddings=legal_emb, model_name=cfg.embedding_model, encoder=encoder
    )
    reranker = CrossEncoderReranker(model_name=cfg.reranker_model)

    systems: list[tuple[str, HybridRetriever, str, bool]] = [
        (
            "1_naive_bm25_ws",
            HybridRetriever(naive_chunks, BM25Retriever(naive_chunks, ws_tok)),
            "bm25",
            True,
        ),
        (
            "2_legal_bm25_ws",
            HybridRetriever(legal_chunks, BM25Retriever(legal_chunks, ws_tok)),
            "bm25",
            False,
        ),
        (
            "3_legal_bm25_kiwi",
            HybridRetriever(legal_chunks, BM25Retriever(legal_chunks, kiwi_tok)),
            "bm25",
            False,
        ),
        (
            "4_legal_dense_e5",
            HybridRetriever(
                legal_chunks, BM25Retriever(legal_chunks, kiwi_tok), dense=dense_legal
            ),
            "dense",
            False,
        ),
        (
            "5_legal_hybrid_rrf",
            HybridRetriever(
                legal_chunks,
                BM25Retriever(legal_chunks, kiwi_tok),
                dense=dense_legal,
                rrf_k=cfg.rrf_k,
            ),
            "hybrid",
            False,
        ),
        (
            "6_legal_hybrid_rerank",
            HybridRetriever(
                legal_chunks,
                BM25Retriever(legal_chunks, kiwi_tok),
                dense=dense_legal,
                reranker=reranker,
                rrf_k=cfg.rrf_k,
                rerank_candidates=cfg.rerank_candidates,
            ),
            "hybrid_rerank",
            False,
        ),
    ]

    results = []
    for name, ret, mode, is_naive in systems:
        res = _evaluate_system(name, ret, mode, queries, is_naive=is_naive)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))

    out_dir = eval_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retrieval_benchmark.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Retrieval 6-Way Ablation Benchmark (50 Queries)",
        "",
        "| System | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | NDCG@5 | Avg Latency (ms) | P95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['system']}` | {r['recall_at_1']:.4f} | {r['recall_at_3']:.4f} | "
            f"{r['recall_at_5']:.4f} | {r['recall_at_10']:.4f} | {r['mrr_at_10']:.4f} | "
            f"{r['ndcg_at_5']:.4f} | {r['avg_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} |"
        )
    (out_dir / "retrieval_benchmark.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
