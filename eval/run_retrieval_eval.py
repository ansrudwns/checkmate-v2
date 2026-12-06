"""Warm-latency 8-way retrieval ablation + query-type breakdown across 50 Korean legal queries."""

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


def _is_relevant_chunk(
    chunk: LegalChunk, relevant_articles: list[dict[str, str]], is_naive: bool
) -> bool:
    for ref in relevant_articles:
        if chunk.law_name != ref["law_name"]:
            continue
        art = ref["article_id"]
        if not is_naive:
            if chunk.article_id == art:
                return True
        else:
            pattern = rf"(?:^|\s){re.escape(art)}(?=\s*\(|\s|의?\b)"
            if re.search(pattern, chunk.text):
                return True
    return False


def _dcg(rels: list[int], k: int) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(rels[:k]) if rel > 0)


def _aggregate_rows(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "num_queries": len(per_query),
        "recall_at_1": round(float(np.mean([r["r1"] for r in per_query])), 4),
        "recall_at_3": round(float(np.mean([r["r3"] for r in per_query])), 4),
        "recall_at_5": round(float(np.mean([r["r5"] for r in per_query])), 4),
        "recall_at_10": round(float(np.mean([r["r10"] for r in per_query])), 4),
        "mrr_at_10": round(float(np.mean([r["rr"] for r in per_query])), 4),
        "ndcg_at_5": round(float(np.mean([r["ndcg5"] for r in per_query])), 4),
        "avg_latency_ms": round(float(np.mean([r["latency_ms"] for r in per_query])), 2),
        "p95_latency_ms": round(float(np.percentile([r["latency_ms"] for r in per_query], 95)), 2),
    }


def _evaluate_system(
    name: str,
    retriever: HybridRetriever,
    mode: str,
    queries: list[dict[str, Any]],
    is_naive: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # Warmup once so lazy model initialization does not skew P95 / Avg latency
    if queries:
        retriever.search(
            query=queries[0]["query"],
            mode=mode,  # type: ignore[arg-type]
            top_k=10,
            domain=queries[0]["domain"],
        )

    per_query: list[dict[str, Any]] = []
    for q in queries:
        t0 = time.perf_counter()
        resp = retriever.search(
            query=q["query"],
            mode=mode,  # type: ignore[arg-type]
            top_k=10,
            domain=q["domain"],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        rel_refs = q["relevant_articles"]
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

        rr = 0.0
        for rank_idx, rel in enumerate(rels[:10], start=1):
            if rel > 0:
                rr = 1.0 / rank_idx
                break

        ideal_count = min(len(rel_refs), 5)
        idcg = _dcg([1] * ideal_count, 5)
        ndcg5 = (_dcg(rels, 5) / idcg) if idcg > 0 else 0.0

        per_query.append(
            {
                "query_id": q["query_id"],
                "domain": q["domain"],
                "query_type": q["query_type"],
                "r1": 1.0 if any(rels[:1]) else 0.0,
                "r3": 1.0 if any(rels[:3]) else 0.0,
                "r5": 1.0 if any(rels[:5]) else 0.0,
                "r10": 1.0 if any(rels[:10]) else 0.0,
                "rr": rr,
                "ndcg5": ndcg5,
                "latency_ms": elapsed_ms,
            }
        )

    summary = {"system": name, **_aggregate_rows(per_query)}
    return summary, per_query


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
    bm25_kiwi = BM25Retriever(legal_chunks, kiwi_tok)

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
            HybridRetriever(legal_chunks, bm25_kiwi),
            "bm25",
            False,
        ),
        (
            "4_legal_dense_e5",
            HybridRetriever(legal_chunks, bm25_kiwi, dense=dense_legal),
            "dense",
            False,
        ),
        (
            "5_legal_hybrid_rrf",
            HybridRetriever(legal_chunks, bm25_kiwi, dense=dense_legal, rrf_k=cfg.rrf_k),
            "hybrid",
            False,
        ),
        (
            "6a_hybrid_rerank_k5",
            HybridRetriever(
                legal_chunks,
                bm25_kiwi,
                dense=dense_legal,
                reranker=reranker,
                rrf_k=cfg.rrf_k,
                rerank_candidates=5,
            ),
            "hybrid_rerank",
            False,
        ),
        (
            "6b_hybrid_rerank_k10",
            HybridRetriever(
                legal_chunks,
                bm25_kiwi,
                dense=dense_legal,
                reranker=reranker,
                rrf_k=cfg.rrf_k,
                rerank_candidates=10,
            ),
            "hybrid_rerank",
            False,
        ),
        (
            "6c_hybrid_rerank_k20",
            HybridRetriever(
                legal_chunks,
                bm25_kiwi,
                dense=dense_legal,
                reranker=reranker,
                rrf_k=cfg.rrf_k,
                rerank_candidates=20,
            ),
            "hybrid_rerank",
            False,
        ),
    ]

    results = []
    per_system_rows: dict[str, list[dict[str, Any]]] = {}
    for name, ret, mode, is_naive in systems:
        res, rows = _evaluate_system(name, ret, mode, queries, is_naive=is_naive)
        results.append(res)
        per_system_rows[name] = rows
        print(json.dumps(res, ensure_ascii=False))

    # Query-type breakdown across core systems
    breakdown_systems = [
        "3_legal_bm25_kiwi",
        "4_legal_dense_e5",
        "5_legal_hybrid_rrf",
        "6b_hybrid_rerank_k10",
    ]
    query_types = sorted({q["query_type"] for q in queries})
    breakdown: list[dict[str, Any]] = []
    for qt in query_types:
        for sys_name in breakdown_systems:
            sub = [r for r in per_system_rows[sys_name] if r["query_type"] == qt]
            agg = _aggregate_rows(sub)
            breakdown.append({"query_type": qt, "system": sys_name, **agg})

    out_dir = eval_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"overall": results, "by_query_type": breakdown}
    (out_dir / "retrieval_benchmark.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Retrieval 8-Way Warm Benchmark & Query-Type Breakdown (50 Queries)",
        "",
        "## 1. Overall Ablation (Warm Latency)",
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

    md_lines.extend(
        [
            "",
            "## 2. Query-Type Breakdown (`Recall@1` / `MRR@10`)",
            "",
            "| Query Type | N | `3_legal_bm25_kiwi` | `4_legal_dense_e5` | `5_legal_hybrid_rrf` | `6b_hybrid_rerank_k10` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    by_qt_sys = {(b["query_type"], b["system"]): b for b in breakdown}
    for qt in query_types:
        n = by_qt_sys[(qt, breakdown_systems[0])]["num_queries"]
        cells = [
            f"{by_qt_sys[(qt, s)]['recall_at_1']:.2f} / {by_qt_sys[(qt, s)]['mrr_at_10']:.3f}"
            for s in breakdown_systems
        ]
        md_lines.append(f"| `{qt}` | {n} | " + " | ".join(cells) + " |")

    (out_dir / "retrieval_benchmark.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
