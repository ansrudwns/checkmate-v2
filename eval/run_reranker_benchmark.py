"""4-way CPU reranker benchmark: PyTorch FP32 vs ONNX FP32 (Full/Sorted) vs ONNX INT8 (Sorted)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from checkmate.config import get_settings
from checkmate.ingestion.build_index import load_chunks
from checkmate.retrieval.bm25 import BM25Retriever
from checkmate.retrieval.dense import DenseRetriever
from checkmate.retrieval.hybrid import HybridRetriever
from checkmate.retrieval.onnx_reranker import OnnxCrossEncoderReranker, export_onnx_reranker
from checkmate.retrieval.reranker import CrossEncoderReranker
from checkmate.retrieval.tokenizer import KiwiLegalTokenizer
from checkmate.schemas.retrieval import LegalChunk


def _load_queries(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _dcg(rels: list[int], k: int) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(rels[:k]) if rel > 0)


def _article_relevance(
    candidates: list[tuple[int, LegalChunk]],
    ranked_indices: list[int],
    rel_refs: list[dict[str, str]],
) -> tuple[float, float, float, float, float]:
    chunk_by_idx = dict(candidates)
    ref_set = {(r["law_name"], r["article_id"]) for r in rel_refs}

    rels: list[int] = []
    seen: set[tuple[str, str]] = set()
    for idx in ranked_indices:
        c = chunk_by_idx[idx]
        key = (c.law_name, c.article_id)
        if key in seen:
            continue
        seen.add(key)
        rels.append(1 if key in ref_set else 0)

    r1 = 1.0 if any(rels[:1]) else 0.0
    r3 = 1.0 if any(rels[:3]) else 0.0
    r5 = 1.0 if any(rels[:5]) else 0.0

    rr = 0.0
    for rank_idx, rel in enumerate(rels[:10], start=1):
        if rel > 0:
            rr = 1.0 / rank_idx
            break

    idcg = _dcg([1] * min(len(ref_set), 5), 5)
    ndcg5 = (_dcg(rels, 5) / idcg) if idcg > 0 else 0.0
    return r1, r3, r5, rr, ndcg5


def main() -> None:
    cfg = get_settings()
    eval_dir = cfg.project_root / "eval"
    queries = _load_queries(eval_dir / "dataset.jsonl")
    chunks = load_chunks(cfg.index_dir / "legal_chunks.jsonl")
    emb = np.load(cfg.index_dir / "legal_embeddings.npy")

    onnx_dir = cfg.index_dir / "onnx"
    fp32_path = onnx_dir / "reranker_fp32.onnx"
    int8_path = onnx_dir / "reranker_int8.onnx"
    if not (fp32_path.exists() and int8_path.exists()):
        fp32_path, int8_path = export_onnx_reranker(
            model_name=cfg.reranker_model, output_dir=onnx_dir, quantize_int8=True
        )

    encoder = SentenceTransformer(cfg.embedding_model, device="cpu")
    hybrid = HybridRetriever(
        chunks=chunks,
        bm25=BM25Retriever(chunks, tokenizer=KiwiLegalTokenizer()),
        dense=DenseRetriever(chunks, embeddings=emb, model_name=cfg.embedding_model, encoder=encoder),
        rrf_k=cfg.rrf_k,
        rerank_candidates=10,
    )

    idx_to_pos = {c.chunk_id: i for i, c in enumerate(chunks)}
    pools: list[tuple[dict[str, Any], list[tuple[int, LegalChunk]]]] = []
    for q in queries:
        rrf_resp = hybrid.search(q["query"], mode="hybrid", top_k=10, domain=q["domain"])
        cand = [(idx_to_pos[hit.chunk.chunk_id], hit.chunk) for hit in rrf_resp.hits]
        pools.append((q, cand))

    fp32_size_mb = round(fp32_path.stat().st_size / (1024 * 1024), 1)
    int8_size_mb = round(int8_path.stat().st_size / (1024 * 1024), 1)

    backends: list[tuple[str, Any, float | None]] = [
        ("1_torch_fp32", CrossEncoderReranker(model_name=cfg.reranker_model, max_length=512), None),
        (
            "2_onnx_fp32_full",
            OnnxCrossEncoderReranker(
                onnx_path=fp32_path,
                tokenizer_name_or_path=onnx_dir,
                max_length=512,
                batch_size=10,
                sort_by_length=False,
            ),
            fp32_size_mb,
        ),
        (
            "3_onnx_fp32_sorted_bs4",
            OnnxCrossEncoderReranker(
                onnx_path=fp32_path,
                tokenizer_name_or_path=onnx_dir,
                max_length=512,
                batch_size=4,
                sort_by_length=True,
            ),
            fp32_size_mb,
        ),
        (
            "4_onnx_int8_sorted_bs4",
            OnnxCrossEncoderReranker(
                onnx_path=int8_path,
                tokenizer_name_or_path=onnx_dir,
                max_length=512,
                batch_size=4,
                sort_by_length=True,
            ),
            int8_size_mb,
        ),
    ]

    all_runs: dict[str, dict[str, Any]] = {}
    torch_scores_by_q: list[np.ndarray] = []
    torch_top1_ids: list[int] = []

    out_dir = eval_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_rows: list[dict[str, Any]] = []

    for b_name, reranker, size_mb in backends:
        print(f"[Benchmark] Running {b_name}...", flush=True)
        if pools:
            reranker.rerank(pools[0][0]["query"], pools[0][1], top_k=10)

        latencies: list[float] = []
        r1s, r3s, r5s, mrrs, ndcgs = [], [], [], [], []
        top1_matches = 0
        corrs: list[float] = []

        for qi, (q, cand) in enumerate(pools):
            t0 = time.perf_counter()
            ranked = reranker.rerank(q["query"], cand, top_k=len(cand))
            latencies.append((time.perf_counter() - t0) * 1000.0)

            score_by_idx = dict(ranked)
            ordered_scores = np.array([score_by_idx[idx] for idx, _ in cand], dtype=np.float32)

            if b_name == "1_torch_fp32":
                torch_scores_by_q.append(ordered_scores)
                torch_top1_ids.append(ranked[0][0])
            else:
                if ranked[0][0] == torch_top1_ids[qi]:
                    top1_matches += 1
                ref_scores = torch_scores_by_q[qi]
                if np.std(ref_scores) > 1e-6 and np.std(ordered_scores) > 1e-6:
                    corrs.append(float(np.corrcoef(ref_scores, ordered_scores)[0, 1]))

            r1, r3, r5, rr, ndcg5 = _article_relevance(
                cand, [idx for idx, _ in ranked], q["relevant_articles"]
            )
            r1s.append(r1)
            r3s.append(r3)
            r5s.append(r5)
            mrrs.append(rr)
            ndcgs.append(ndcg5)

        avg_ms = float(np.mean(latencies))
        row = {
            "backend": b_name,
            "num_queries": len(pools),
            "recall_at_1": round(float(np.mean(r1s)), 4),
            "recall_at_3": round(float(np.mean(r3s)), 4),
            "recall_at_5": round(float(np.mean(r5s)), 4),
            "mrr_at_10": round(float(np.mean(mrrs)), 4),
            "ndcg_at_5": round(float(np.mean(ndcgs)), 4),
            "avg_rerank_ms": round(avg_ms, 2),
            "p95_rerank_ms": round(float(np.percentile(latencies, 95)), 2),
            "model_size_mb": size_mb,
            "top1_agreement_pct": 100.0 if b_name == "1_torch_fp32" else round(100.0 * top1_matches / len(pools), 1),
            "mean_score_corr": 1.0 if b_name == "1_torch_fp32" else round(float(np.mean(corrs)), 4),
        }
        all_runs[b_name] = row
        partial_rows.append(row)
        (out_dir / "reranker_onnx_benchmark.json").write_text(
            json.dumps(partial_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(row, ensure_ascii=False), flush=True)

    baseline_ms = all_runs["1_torch_fp32"]["avg_rerank_ms"]
    results = []
    for key in (
        "1_torch_fp32",
        "2_onnx_fp32_full",
        "3_onnx_fp32_sorted_bs4",
        "4_onnx_int8_sorted_bs4",
    ):
        row = all_runs[key]
        row["speedup_vs_torch"] = round(baseline_ms / row["avg_rerank_ms"], 2)
        results.append(row)

    (out_dir / "reranker_onnx_benchmark.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# Cross-Encoder Reranker CPU Optimization Benchmark (Top-10 RRF Pool, 50 Queries)",
        "",
        "| Backend | Recall@1 | Recall@3 | MRR@10 | NDCG@5 | Avg Latency (ms) | P95 Latency (ms) | Speedup | Size (MB) | Top-1 Agreement | Score Corr |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        size_s = f"{r['model_size_mb']:.1f}" if r["model_size_mb"] is not None else "-"
        md.append(
            f"| `{r['backend']}` | {r['recall_at_1']:.4f} | {r['recall_at_3']:.4f} | "
            f"{r['mrr_at_10']:.4f} | {r['ndcg_at_5']:.4f} | {r['avg_rerank_ms']:.2f} | "
            f"{r['p95_rerank_ms']:.2f} | **{r['speedup_vs_torch']:.2f}x** | {size_s} | "
            f"{r['top1_agreement_pct']:.1f}% | {r['mean_score_corr']:.4f} |"
        )
    (out_dir / "reranker_onnx_benchmark.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
